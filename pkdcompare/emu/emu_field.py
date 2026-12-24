#!/usr/bin/env python3
"""Matter field of corrected FastPM particles against pkdgrav3 (notes sec:emu): P_F/P_P, r(k) and the field error
E = 1 + P_F/P_P - 2 r sqrt(P_F/P_P), for FastPM as it is and corrected, with the machinery of pgd_fit.py (CIC on
ng^3, window deconvolved, Poisson noise removed, j0 term for the shared particles).

    emu_field.py --grid PREFIX (prep_emu.py arrays with targets) --cor PREFIX_cor[,PREFIX2_cor] [--ng 512] --out OUT
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'tools'), '/storage/shadab/fastpm_dev/tools']
import meshpk  # noqa: E402
import pgd_fit as G  # noqa: E402

KQ = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--grid', required=True)
    ap.add_argument('--cor', required=True, help='comma separated apply_emu.py outputs (without .npy)')
    ap.add_argument('--ng', type=int, default=512)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    meta = json.load(open(a.grid + '.json'))
    N, u, L = meta['N'], meta['length_unit_mpch'], meta['L']
    arr = np.load(a.grid + '.npy', mmap_mode='r')
    q = np.arange(N) + 0.5
    xF = np.empty((N ** 3, 3))
    for d in range(3):
        qd = np.broadcast_to(q.reshape([N if e == d else 1 for e in range(3)]), (N, N, N))
        xF[:, d] = ((qd + np.asarray(arr[d], np.float64)) * u).reshape(-1)
    dtrue = np.stack([np.asarray(arr[9 + d], np.float64).reshape(-1) for d in range(3)], 1) * u
    xP = xF + dtrue
    dPk = meshpk.delta_k(G.paint(np.mod(xP, L), L, a.ng), workers=a.workers).astype(np.complex64)
    B = meshpk.Binner(L, a.ng, meshpk.edges_lin_log(L, 0.3, 0.5 * np.pi * a.ng / L, 24))
    res = dict(grid=a.grid, z=meta['z'], k=KQ, runs={})
    sets = [('fastpm', None)] + [(os.path.basename(c), c) for c in a.cor.split(',') if c]
    lines = ['# z=%.3f: P_F/P_P | r | E at k = %s h/Mpc' % (meta['z'], ', '.join('%g' % k for k in KQ))]
    for name, c in sets:
        if c is None:
            x, dres = xF, dtrue
        else:
            corr = np.load(c + '.npy', mmap_mode='r')
            dc = np.stack([np.asarray(corr[d], np.float64).reshape(-1) for d in range(3)], 1) * u
            x, dres = xF + dc, dtrue - dc
            del dc
        d_abs = np.sqrt((dres ** 2).sum(1))
        k, rat, r = G.spectra(x, dPk, N ** 3, L, a.ng, B, d_abs, a.workers)
        E = 1 + rat - 2 * r * np.sqrt(rat)
        row = dict(ratio=[G.at(k, rat, k0) for k0 in KQ], r=[G.at(k, r, k0) for k0 in KQ],
                   E=[G.at(k, E, k0) for k0 in KQ], rms_resid_kpch=1e3 * float(np.sqrt((d_abs ** 2).mean())))
        res['runs'][name] = row
        lines.append('%-24s ' % name + ' '.join('%.3f' % v for v in row['ratio']) + ' | ' +
                     ' '.join('%.3f' % v for v in row['r']) + ' | ' + ' '.join('%.3f' % v for v in row['E']) +
                     '   rms residual %.1f kpc/h' % row['rms_resid_kpch'])
        if c is not None:
            del x
    json.dump(res, open(a.out + '.json', 'w'), indent=1)
    open(a.out + '.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
