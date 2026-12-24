#!/usr/bin/env python3
"""Where a correction is right and where it is noise (notes sec:emu). On the Lagrangian grid, per shell of the
Lagrangian wavenumber k_q: the power of the true correction (pkdgrav3 - FastPM), of the predicted one, their
correlation r(k_q), and the power of the residual, for the displacement and the velocity. Then writes variants
of the predicted correction for halo tests:
    pos   displacement only (velocity correction set to zero)
    vel   velocity only
    lp<s> both low-pass filtered with a Gaussian of s lattice units (s from --smooth)
with the rms of the residual for each.

    emu_diag.py --grid PREFIX --cor PREFIX_cor --out OUT [--variants DIR] [--smooth 1,2,4] [--workers 16]
writes OUT.txt and OUT.json; with --variants, DIR/<name>_<variant>.npy (6, N, N, N) float32 like apply_emu.py.
"""
import argparse
import json
import os
import time

import numpy as np
import scipy.fft as sfft
from numpy.lib.format import open_memmap


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--grid', required=True)
    ap.add_argument('--cor', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--variants', default='')
    ap.add_argument('--smooth', default='1,2,4')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    meta = json.load(open(a.grid + '.json'))
    N, L = meta['N'], meta['L']
    u = L / N
    arr = np.load(a.grid + '.npy', mmap_mode='r')
    cor = np.load(a.cor + '.npy', mmap_mode='r')
    sig = [float(s) for s in a.smooth.split(',') if s]
    f = np.fft.fftfreq(N)
    fz = np.fft.rfftfreq(N)
    kq = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + fz[None, None, :] ** 2)  # cycles per lattice unit
    nb = 32
    edges = np.concatenate([[0], np.geomspace(1.0 / N, np.sqrt(3) / 2 + 1e-6, nb)])
    ib = np.clip(np.digitize(kq, edges) - 1, 0, nb - 1).astype(np.int32).ravel()
    w = np.full(kq.shape, 2.0, np.float32)  # rfft: count the conjugate half
    w[..., 0] = 1.0
    if N % 2 == 0:
        w[..., -1] = 1.0
    w = w.ravel()
    cnt = np.bincount(ib, weights=w, minlength=nb)
    names = ['pos', 'vel'] + ['lp%g' % s for s in sig]
    spec = {q: dict(Pt=np.zeros(nb), Pp=np.zeros(nb), Px=np.zeros(nb)) for q in ('dpsi', 'dv')}
    resid = {v: {'dpsi': 0.0, 'dv': 0.0} for v in ['raw', 'none'] + names}
    outs = {}
    if a.variants:
        os.makedirs(a.variants, exist_ok=True)
        base = os.path.basename(a.cor)
        for v in names:
            outs[v] = open_memmap(os.path.join(a.variants, '%s_%s.npy' % (base, v)), mode='w+', dtype=np.float32,
                                  shape=(6, N, N, N))
    norm = float(N) ** 3
    for c in range(6):
        q = 'dpsi' if c < 3 else 'dv'
        t = np.asarray(arr[9 + c], np.float32)
        p = np.asarray(cor[c], np.float32)
        resid['none'][q] += float((t.astype(np.float64) ** 2).sum())
        resid['raw'][q] += float(((t - p).astype(np.float64) ** 2).sum())
        T = sfft.rfftn(t, workers=a.workers)
        P = sfft.rfftn(p, workers=a.workers)
        del t
        spec[q]['Pt'] += np.bincount(ib, weights=w * (np.abs(T) ** 2).ravel(), minlength=nb)
        spec[q]['Pp'] += np.bincount(ib, weights=w * (np.abs(P) ** 2).ravel(), minlength=nb)
        spec[q]['Px'] += np.bincount(ib, weights=w * (T * np.conj(P)).real.ravel(), minlength=nb)
        # residual of each variant from Parseval (sum over the full spectrum = N^3 * sum over the grid)
        full = (np.abs(T) ** 2 * w.reshape(T.shape)).sum() / norm
        for v in names:
            if v == 'pos':
                r2 = float(((np.abs(T - P) ** 2) * w.reshape(T.shape)).sum() / norm) if c < 3 else float(full)
                if v in outs:
                    outs[v][c] = p if c < 3 else 0.0
            elif v == 'vel':
                r2 = float(((np.abs(T - P) ** 2) * w.reshape(T.shape)).sum() / norm) if c >= 3 else float(full)
                if v in outs:
                    outs[v][c] = p if c >= 3 else 0.0
            else:
                s = float(v[2:])
                Ps = P * np.exp(-0.5 * (2 * np.pi * kq * s) ** 2).astype(np.float32)
                r2 = float(((np.abs(T - Ps) ** 2) * w.reshape(T.shape)).sum() / norm)
                if v in outs:
                    outs[v][c] = sfft.irfftn(Ps, s=(N, N, N), workers=a.workers).astype(np.float32)
                del Ps
            resid[v][q] += r2
        del T, P, p
        log('channel %d done' % c)
    for o in outs.values():
        o.flush()
    n3 = float(N) ** 3
    lines = ['# %s against %s; k_q in h/Mpc (Lagrangian), lattice unit %.4f Mpc/h' % (a.cor, a.grid, u),
             '# rms residual (displacement in kpc/h, velocity in km/s): no correction, raw and variants']
    res = dict(cor=a.cor, grid=a.grid, N=N, L=L, smooth=sig, rms={}, spectra={})
    for v in ['none', 'raw'] + names:
        r = {q: float(np.sqrt(resid[v][q] / n3)) * (1e3 * u if q == 'dpsi' else 100.0) for q in ('dpsi', 'dv')}
        res['rms'][v] = r
        lines.append('%-6s dpsi %6.1f   dv %6.1f' % (v, r['dpsi'], r['dv']))
    kc = 2 * np.pi / u * np.sqrt(edges[:-1] * edges[1:])
    for q in ('dpsi', 'dv'):
        S = spec[q]
        with np.errstate(invalid='ignore', divide='ignore'):
            r = S['Px'] / np.sqrt(S['Pt'] * S['Pp'])
            fr = S['Pp'] / S['Pt']
            fres = (S['Pt'] + S['Pp'] - 2 * S['Px']) / S['Pt']
        ok = cnt > 0
        res['spectra'][q] = dict(k=kc[ok].tolist(), r=r[ok].tolist(), Ppred_over_Ptrue=fr[ok].tolist(),
                                 Presid_over_Ptrue=fres[ok].tolist(),
                                 Ptrue=(S['Pt'][ok] / cnt[ok]).tolist())
        lines.append('# %s: k_q | r(pred, true) | P_pred/P_true | P_resid/P_true | share of the true variance' % q)
        tot = S['Pt'].sum()
        for i in np.where(ok)[0]:
            lines.append('%8.3f %7.3f %8.3f %8.3f %8.4f' % (kc[i], r[i], fr[i], fres[i], S['Pt'][i] / tot))
    json.dump(res, open(a.out + '.json', 'w'), indent=1)
    open(a.out + '.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
