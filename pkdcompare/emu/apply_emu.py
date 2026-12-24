#!/usr/bin/env python3
"""Apply a trained correction (train_emu.py checkpoint) to a whole Lagrangian grid (prep_emu.py arrays), tile by tile
with the model margin cut periodically, and time it (notes sec:emu). CPU (pawna, the in-run case) or GPU.

    apply_emu.py --grid PREFIX --ckpt last.pt --out PREFIX_cor [--tile 128] [--threads 32] [--bf16] [--device cpu]
    apply_emu.py --grid PREFIX --ckpt none --out none --from-cor COR.npy --write-pkc ... (the .pkc of a given correction)
                 [--max-tiles 0] [--write-pkc TEMPLATE_DIR --step 2126 --pkc-out DIR --pp POSTPROCESS]

writes PREFIX_cor.npy (6, N, N, N) float32 (d_psi in lattice units, d_v in 100 km/s), PREFIX_cor.json (timing,
extrapolation to 2048^3 per output, and if the grid has targets: the rms of the residual before and after). With
--max-tiles only that many tiles are run (timing only, no output). With --write-pkc the corrected particles are
written as .pkc, one file per file of the template snapshot (same particles per file).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emu_lib as E  # noqa: E402
from train_emu import Scaled  # noqa: E402


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def load(ckpt, dev):
    if ckpt in E.ARCH:  # an untrained model of that size: timing only
        st = dict(chans=E.ARCH[ckpt], s_in=[1.0] * E.N_IN, s_out=[1.0] * E.N_OUT)
        net = E.UNet(tuple(st['chans']))
        return Scaled(net, st['s_in'], st['s_out']).to(dev).eval(), st
    st = torch.load(ckpt, map_location='cpu', weights_only=False)
    net = E.UNet(tuple(st['chans']))
    model = Scaled(net, st['s_in'], st['s_out'])
    model.load_state_dict(st['model'])
    return model.to(dev).eval(), st


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--grid', required=True)
    ap.add_argument('--ckpt', required=True, help='checkpoint, or XS/S/M/L for an untrained model (timing only)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tile', type=int, default=128)
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--bf16', action='store_true')
    ap.add_argument('--no-channels-last', action='store_true', help='keep NCDHW (channels-last is faster with oneDNN)')
    ap.add_argument('--compile', action='store_true', help='torch.compile the model')
    ap.add_argument('--max-tiles', type=int, default=0)
    ap.add_argument('--from-cor', default='', help='skip the model: write the .pkc of this correction (.npy)')
    ap.add_argument('--write-pkc', default='')
    ap.add_argument('--step', type=int, default=0)
    ap.add_argument('--pkc-out', default='')
    ap.add_argument('--pp', default='')
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.from_cor:
        arr = np.load(a.grid + '.npy', mmap_mode='r')
        write_pkc(a, arr, np.load(a.from_cor, mmap_mode='r'), arr.shape[1])
        return
    dev = torch.device(a.device)
    model, st = load(a.ckpt, dev)
    net = model.net
    cl = not a.no_channels_last
    if cl:
        model = model.to(memory_format=torch.channels_last_3d)
    run = torch.compile(model) if a.compile else model
    arr = np.load(a.grid + '.npy', mmap_mode='r')
    N = arr.shape[1]
    n_in, T = net.in_size(a.tile)
    m = (n_in - T) // 2
    starts = list(range(0, N, T))
    tiles = [(i, j, k) for i in starts for j in starts for k in starts]
    if a.max_tiles:
        tiles = tiles[:a.max_tiles]
    log('model %s (%.2fM parameters, %.0f flop/voxel), tile %d -> %d (margin %d), %d tiles, device %s, %d threads, '
        'bf16 %s, channels-last %s, compile %s' % (st['chans'], sum(p.numel() for p in model.parameters()) / 1e6,
                                                   net.flops_per_voxel(), n_in, T, m, len(tiles), dev,
                                                   torch.get_num_threads(), a.bf16, cl, a.compile))
    out = None if a.max_tiles else np.zeros((6, N, N, N), np.float32)
    t_cut = t_net = t_first = 0.0
    with torch.no_grad():
        for n_t, (i, j, k) in enumerate(tiles):
            t0 = time.time()
            x = torch.from_numpy(np.ascontiguousarray(E.cut(arr[:E.N_IN], (i - m, j - m, k - m), n_in)).astype(np.float32))
            t1 = time.time()
            xin = x[None].to(dev)
            if cl:
                xin = xin.contiguous(memory_format=torch.channels_last_3d)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.bf16):
                y = run(xin).float()
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            t2 = time.time()
            t_cut += t1 - t0
            if n_t == 0 and len(tiles) > 1:
                t_first = t2 - t1  # first call sets up the kernels: left out of the rate
            else:
                t_net += t2 - t1
            if out is not None:
                y = y[0].cpu().numpy()
                n0 = min(T, N - i), min(T, N - j), min(T, N - k)
                out[:, i:i + n0[0], j:j + n0[1], k:k + n0[2]] = y[:, :n0[0], :n0[1], :n0[2]]
            if n_t % max(1, len(tiles) // 10) == 0:
                log('tile %d/%d: net %.2f s' % (n_t + 1, len(tiles), t2 - t1))
    vox = (len(tiles) - (len(tiles) > 1)) * T ** 3
    res = dict(ckpt=a.ckpt, grid=a.grid, tile=T, n_in=n_in, margin=m, tiles=len(tiles), threads=torch.get_num_threads(),
               device=str(dev), bf16=a.bf16, channels_last=cl, compile=a.compile, t_net_s=t_net, t_first_s=t_first,
               t_cut_s=t_cut, voxels_timed=vox,
               s_per_voxel=t_net / vox, flop_per_voxel=net.flops_per_voxel(),
               tflops_effective=net.flops_per_voxel() * (n_in / T) ** 3 * vox / t_net / 1e12,
               s_2048_per_output=t_net / vox * 2048 ** 3)
    log('first tile %.1f s; net %.1f s, cut %.1f s for %d voxels: %.3g s/voxel; at 2048^3: %.0f s per output (%.2f h for 101), '
        '%.2f effective TFLOP/s (with margins)' % (t_first, t_net, t_cut, vox, res['s_per_voxel'], res['s_2048_per_output'],
                                                     101 * res['s_2048_per_output'] / 3600, res['tflops_effective']))
    if out is not None:
        np.save(a.out + '.npy', out)
        if arr.shape[0] >= 15:
            for nm, sl, u in (('dpsi', slice(0, 3), 'lattice'), ('dv', slice(3, 6), '100 km/s')):
                t = np.asarray(arr[9 + sl.start:9 + sl.stop], np.float32)
                before = float(np.sqrt((t.astype(np.float64) ** 2).sum(0).mean()))
                after = float(np.sqrt(((t - out[sl]).astype(np.float64) ** 2).sum(0).mean()))
                res['rms_%s_before' % nm], res['rms_%s_after' % nm] = before, after
                log('%s: rms residual %.4f -> %.4f %s (%.1f%% removed)' % (nm, before, after, u,
                                                                            100 * (1 - after / before)))
        if a.write_pkc:
            write_pkc(a, arr, out, N)
    json.dump(res, open(a.out + '.json', 'w'), indent=1)


def write_pkc(a, arr, out, N):
    """corrected particles as .pkc, file by file like the template snapshot"""
    import pkcwrite
    sys.path.insert(0, a.pp)
    from pkcreader import PKCFile
    meta = json.load(open(a.grid + '.json'))
    u = meta['length_unit_mpch']
    os.makedirs(a.pkc_out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.write_pkc, 'snap.%05d.s*.pkc' % a.step)))
    q = np.arange(N) + 0.5
    pos_g = np.empty((3, N ** 3))
    vel_g = np.empty((3, N ** 3), np.float32)
    for d in range(3):
        qd = np.broadcast_to(q.reshape([N if e == d else 1 for e in range(3)]), (N, N, N))
        pos_g[d] = ((qd + np.asarray(arr[d], np.float64) + out[d]) * u).reshape(-1)
        vel_g[d] = ((np.asarray(arr[3 + d], np.float32) + out[3 + d]) * 100.0).reshape(-1)
    tot = 0
    for fn in files:
        _, _, ids = PKCFile(fn).read()
        i64 = ids.astype(np.int64)
        g = ((i64 % N) * N + (i64 // N) % N) * N + i64 // (N * N)
        pkcwrite.write_like(fn, os.path.join(a.pkc_out, os.path.basename(fn)), pos_g[:, g].T, vel_g[:, g].T, ids, a.pp)
        tot += len(ids)
    open(os.path.join(a.pkc_out, 'snapnames.txt'), 'w').write('%05d\n' % a.step)
    log('wrote %d particles in %d files to %s' % (tot, len(files), a.pkc_out))


if __name__ == '__main__':
    main()
