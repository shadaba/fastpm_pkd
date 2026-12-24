#!/usr/bin/env python3
"""Train the neural correction of FastPM particles (notes sec:emu) on one matched output (prep_emu.py arrays).

Random periodic crops (output S^3 plus the model margin) whose output part lies in qx < --val-from; the slab
qx >= --val-from is held out for validation. Every crop gets one of the 48 cube symmetries and a random uniform
offset of the two displacement inputs (the correction does not depend on where the region sits). Mixed precision
(bf16) on the GPU; checkpoints and a log in --out.

    train_emu.py --data PREFIX (PREFIX.npy, PREFIX.json) --arch M --out DIR [--size 48] [--batch 4] [--iters 20000]
                 [--lr 3e-4] [--val-from 448] [--workers 6] [--hours 11] [--bench]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emu_lib as E  # noqa: E402


def log(f, *a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
    print(s, flush=True)
    if f:
        f.write(s + '\n')
        f.flush()


class Crops(torch.utils.data.IterableDataset):
    def __init__(self, path, n_in, S, val_from, seed, offset_sigma):
        self.path, self.n_in, self.S, self.val_from, self.seed = path, n_in, S, val_from, seed
        self.offset_sigma = offset_sigma

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (w.id if w else 0) + 1000 * int(time.time() % 1000))
        arr = np.load(self.path, mmap_mode='r')
        N = arr.shape[1]
        m = (self.n_in - self.S) // 2
        while True:
            c = [int(rng.integers(0, self.val_from - self.S + 1)), int(rng.integers(0, N)), int(rng.integers(0, N))]
            x = E.cut(arr, [ci - m for ci in c], self.n_in)          # float16; to float32 on the device
            p, f = E.SYMMETRIES[rng.integers(len(E.SYMMETRIES))]
            x = E.symmetry(x, p, f)
            off = rng.normal(0, self.offset_sigma, 3).astype(np.float32)
            yield torch.from_numpy(x), torch.from_numpy(off)


def val_set(arr, n_in, S, val_from, count, seed=7):
    rng = np.random.default_rng(seed)
    N = arr.shape[1]
    m = (n_in - S) // 2
    out = []
    for _ in range(count):
        c = [int(rng.integers(val_from, N - S + 1)), int(rng.integers(0, N)), int(rng.integers(0, N))]
        out.append(torch.from_numpy(np.ascontiguousarray(E.cut(arr, [ci - m for ci in c], n_in))))
    return out


class Scaled(torch.nn.Module):
    """the U-Net in normalised units: inputs divided by their rms, outputs times the target rms"""

    def __init__(self, net, s_in, s_out):
        super().__init__()
        self.net = net
        self.register_buffer('s_in', torch.tensor(s_in, dtype=torch.float32).view(1, -1, 1, 1, 1))
        self.register_buffer('s_out', torch.tensor(s_out, dtype=torch.float32).view(1, -1, 1, 1, 1))

    def forward(self, x):
        return self.net(x / self.s_in) * self.s_out


def scales(meta):
    r = meta['rms']
    v = lambda name: math.sqrt(sum(r[name + '_' + k] ** 2 for k in 'xyz') / 3)
    s_in = [v('psiF')] * 3 + [v('vF')] * 3 + [v('psiL')] * 3
    s_out = [v('dpsi')] * 3 + [v('dv')] * 3
    return s_in, s_out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--arch', default='M')
    ap.add_argument('--out', required=True)
    ap.add_argument('--size', type=int, default=48, help='output crop S')
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--iters', type=int, default=20000)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--val-from', type=int, default=448)
    ap.add_argument('--nval', type=int, default=24)
    ap.add_argument('--val-every', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--res', type=int, default=2)
    ap.add_argument('--pad', type=int, default=24)
    ap.add_argument('--w-eul', type=float, default=1.0)
    ap.add_argument('--offset', type=float, default=30.0, help='rms of the random displacement offset (lattice)')
    ap.add_argument('--hours', type=float, default=11.0)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--init', default='', help='start from the weights of this checkpoint (new optimizer and schedule)')
    ap.add_argument('--bench', action='store_true', help='time 20 training steps and exit')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    flog = open(os.path.join(a.out, 'train.log'), 'a')
    meta = json.load(open(a.data + '.json'))
    s_in, s_out = scales(meta)
    net = E.make_model(a.arch)
    n_in, S = net.in_size(a.size)
    model = Scaled(net, s_in, s_out).to(dev)
    npar = sum(p.numel() for p in model.parameters())
    log(flog, 'device %s %s; arch %s chans %s, %.2fM parameters, %.0f flop per voxel; crop %d -> %d (margin %d); '
        'data %s z=%.3f' % (dev, torch.cuda.get_device_name(0) if dev.type == 'cuda' else '', a.arch, net.chans,
                            npar / 1e6, net.flops_per_voxel(), n_in, S, (n_in - S) // 2, a.data, meta['z']))
    loss_fn = E.Loss(s_out[0], s_out[3], a.res, a.pad, a.w_eul)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    lr_at = lambda it: a.lr * min(1.0, (it + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(it, a.iters) / a.iters))
    it0 = 0
    ck = os.path.join(a.out, 'last.pt')
    if a.resume and os.path.exists(ck):
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        it0 = st['it']
        log(flog, 'resumed at iteration', it0)
    elif a.init:
        st = torch.load(a.init, map_location=dev, weights_only=False)
        model.load_state_dict(st['model'])
        log(flog, 'weights from %s (iteration %d there)' % (a.init, st['it']))

    ds = Crops(a.data + '.npy', n_in, S, a.val_from, a.seed + it0, a.offset)
    dl = iter(torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers, pin_memory=True,
                                          persistent_workers=a.workers > 0))
    arr = np.load(a.data + '.npy', mmap_mode='r')
    vals = [] if a.bench else val_set(arr, n_in, S, a.val_from, a.nval)
    m = (n_in - S) // 2

    def step_parts(x, off, train=True):
        x = x.to(dev, non_blocking=True).float()
        inp = x[:, :E.N_IN].clone()
        if off is not None:
            off = off.to(dev).view(-1, 3, 1, 1, 1)
            inp[:, 0:3] += off
            inp[:, 6:9] += off
        tgt = x[:, E.N_IN:, m:m + S, m:m + S, m:m + S]
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            pred = model(inp)
        return loss_fn(pred, x[:, :3, m:m + S, m:m + S, m:m + S], tgt), tgt

    def validate():
        model.eval()
        acc = np.zeros((2, 3))
        with torch.no_grad():
            for x in vals:
                (_, parts), tgt = step_parts(x[None], None, False)
                base = loss_fn.parts(torch.zeros_like(tgt), x[None, :3, m:m + S, m:m + S, m:m + S].to(dev), tgt)
                acc[0] += [float(p) for p in parts]
                acc[1] += [float(p) for p in base]
        model.train()
        acc /= len(vals)
        return acc

    if not a.bench and it0 == 0:
        v = validate()
        log(flog, 'validation at start (zero correction): lag %.4f vel %.4f eul %.5f' % tuple(v[1]))
    t_start = time.time()
    t_last, n_last = time.time(), 0
    run = np.zeros(4)
    model.train()
    for it in range(it0, a.iters):
        for g in opt.param_groups:
            g['lr'] = lr_at(it)
        x, off = next(dl)
        (loss, parts), _ = step_parts(x, off)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run += [float(loss)] + [float(p) for p in parts]
        n_last += 1
        if a.bench and it - it0 == 4:
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            t_b = time.time()
        if a.bench and it - it0 == 24:
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            dt = (time.time() - t_b) / 20
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == 'cuda' else 0
            log(flog, 'bench: %.3f s per step of %d crops (%d^3 -> %d^3), %.2f GB peak GPU memory; %.2e output voxels/s'
                % (dt, a.batch, n_in, S, mem, a.batch * S ** 3 / dt))
            return
        if (it + 1) % 50 == 0:
            r = run / n_last
            log(flog, 'it %d lr %.2e loss %.4f lag %.4f vel %.4f eul %.5f  %.2f s/it' % (
                it + 1, lr_at(it), r[0], r[1], r[2], r[3], (time.time() - t_last) / n_last))
            run[:] = 0
            t_last, n_last = time.time(), 0
        if (it + 1) % a.val_every == 0 or it + 1 == a.iters:
            v = validate()
            log(flog, 'validation it %d: lag %.4f vel %.4f eul %.5f  (ratio to zero correction: %.3f %.3f %.3f)' % (
                it + 1, v[0, 0], v[0, 1], v[0, 2], v[0, 0] / v[1, 0], v[0, 1] / v[1, 1], v[0, 2] / v[1, 2]))
            st = dict(model=model.state_dict(), opt=opt.state_dict(), it=it + 1, arch=a.arch, chans=net.chans,
                      s_in=s_in, s_out=s_out, n_in=n_in, S=S, margin=m, data=a.data, z=meta['z'], val=v.tolist(),
                      args=vars(a))
            torch.save(st, ck + '.tmp')
            os.replace(ck + '.tmp', ck)
            if (time.time() - t_start) / 3600 > a.hours:
                log(flog, 'time limit reached at iteration', it + 1)
                break
    log(flog, 'done')


if __name__ == '__main__':
    main()
