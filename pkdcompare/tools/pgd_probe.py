#!/usr/bin/env python3
"""The PGD displacement (pgd_fit.py) at given points: does it move small hosts toward their bigger neighbour?
(notes sec:pgd). Reads FastPM's full snapshot of one step, computes S1 = grad psi (alpha = 1) on Npgd^3 for each
(k_l, k_s) and reads it out at the points x and big_x of an npz (hosts and their nearest bigger halo, as saved by
rock_core_diag.py; rows with finite big_x only). Writes PREFIX.npz: x, big_x, and S1_x / S1_big (n, 3) per pair.
With --alpha (one per pair, e.g. the matched-ID fit of pgd_fit.py), PREFIX.txt: by mass and distance to the bigger
halo (q, in its Rvir), how far alpha (S1_x - S1_big) moves the pair together along the line joining them (> 0: closer),
in kpc/h, in units of the separation and of the small host's Rvir, and the fraction of pairs that move closer.
--summary: only this table, from an existing PREFIX.npz.

  pgd_probe.py --pp POSTPROCESS --fpm DIR --step 2126 --hosts hosts.npz --pairs 1:40,2:20,4:20 [--npgd 1024]
               [--alpha a1,a2,a3] [--summary] [--workers 16] --out PREFIX
"""
import argparse
import os
import sys
import time

import numpy as np
import scipy.fft as sfft

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pgd_fit as P  # noqa: E402


def summary(H, Q, pairs, alphas, L=50.0):
    rows = Q['rows']
    d = (Q['big_x'] - Q['x'] + L / 2) % L - L / 2
    sep = np.sqrt((d ** 2).sum(1))
    u = d / sep[:, None]
    lm, q, rv = H['lm'][rows], H['big_q'][rows], H['rvir'][rows]     # rvir in Mpc/h
    out = ['pairs %d (host and its nearest bigger Rockstar halo, FastPM z = 0); q = d / Rvir_big quartiles %s'
           % (len(rows), np.percentile(q, [25, 50, 75]).round(2))]
    for (kl, ks), al in zip(pairs, alphas):
        rel = al * ((Q['S1_x_%g_%g' % (kl, ks)] - Q['S1_big_%g_%g' % (kl, ks)]) * u).sum(1)
        for lo, hi in ((10, 10.5), (10.5, 11), (11, 12)):
            for q0, q1 in ((0, 1.5), (1.5, 3)):
                s = (lm >= lo) & (lm < hi) & (q >= q0) & (q < q1)
                if s.sum() < 20:
                    continue
                out.append('k_l %g k_s %g alpha %.4g  log M %.1f-%.1f  q %.1f-%.1f  n %5d: closer by %5.1f kpc/h '
                           '[%5.1f-%5.1f], %.3f of the separation, %.2f Rvir; moving closer %.2f' % (
                               kl, ks, al, lo, hi, q0, q1, s.sum(), 1e3 * np.median(rel[s]),
                               *(1e3 * np.percentile(rel[s], [25, 75])), np.median(rel[s] / sep[s]),
                               np.median(rel[s] / rv[s]), (rel[s] > 0).mean()))
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pp', required=True)
    ap.add_argument('--fpm', required=True)
    ap.add_argument('--step', type=int, required=True)
    ap.add_argument('--hosts', required=True)
    ap.add_argument('--pairs', default='1:40,2:20,4:20')
    ap.add_argument('--npgd', type=int, default=1024)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--alpha', default='')
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.pp)
    t0 = time.time()
    H = dict(np.load(a.hosts))
    pairs = [tuple(float(v) for v in pr.split(':')) for pr in a.pairs.split(',')]
    alphas = [float(v) for v in a.alpha.split(',')] if a.alpha else []
    if a.summary:
        txt = summary(H, dict(np.load(a.out + '.npz')), pairs, alphas)
        print(txt)
        open(a.out + '.txt', 'w').write(txt + '\n')
        return
    sel = np.isfinite(H['big_x']).all(1)
    x, bx = H['x'][sel] % 50.0, H['big_x'][sel] % 50.0
    xF, idF, hF = P.read_snap(a.fpm, a.step)
    L = float(hF['box_size'])
    del idF
    rho = P.paint(np.mod(xF, L), L, a.npgd)
    del xF
    rho /= rho.mean()
    rho -= 1
    dk = sfft.rfftn(rho.astype(np.float32), workers=a.workers)
    del rho
    P.log('step %d: %d pairs, field ready in %.0f s' % (a.step, len(x), time.time() - t0))
    out = dict(x=x, big_x=bx, rows=np.where(sel)[0])
    pts = np.vstack([x, bx])
    for pr in a.pairs.split(','):
        kl, ks = (float(v) for v in pr.split(':'))
        S = P.displacement(dk, L, kl, ks, pts, a.workers)
        out['S1_x_%g_%g' % (kl, ks)] = S[:len(x)]
        out['S1_big_%g_%g' % (kl, ks)] = S[len(x):]
        P.log('k_l %g k_s %g done' % (kl, ks))
    np.savez(a.out + '.npz', **out)
    if alphas:
        txt = summary(H, out, pairs, alphas)
        print(txt)
        open(a.out + '.txt', 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
