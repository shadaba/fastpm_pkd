#!/usr/bin/env python3
"""Does the PGD displacement (pgd_fit.py) put the particles of pkdgrav3's small hosts back together in FastPM?
(notes sec:pgd). Same sample and classes as rock_cross_particles.py (pkdgrav3 Rockstar hosts of 10 <= log M < 11 at
z = 0: all within 2 Rvir of a bigger host, 'near', and a random 2000 others, 'far'; FastPM counterpart host / sub /
none). Each host's particles within Rvir (pkdgrav3 positions) are followed by ID into FastPM, with and without PGD
(S = alpha grad psi from FastPM's full density on Npgd^3, for each k_l:k_s:alpha of --pgd), and for each version:
  r50    median distance of the particles from their centre (shrinking sphere, as rock_cross_particles.py), in Rvir;
         its ratio to pkdgrav3's own: 1 when the clump is as compact as in pkdgrav3;
  keep   of the particles within 0.5 Rvir in pkdgrav3, the fraction within 0.5 Rvir of the centre;
  sep    near only: distance from the bigger host's centre (its particles within 0.3 Rvir), over pkdgrav3's.

  pgd_clumps.py --pp POSTPROCESS --tools TOOLS --fpm DIR --pkd DIR --rock-fpm DIR --rock-pkd DIR
                --pgd 1:40:0.00126,... [--npgd 1024] [--workers 8] [--step 2126] [--snap 100] --out PREFIX
"""
import argparse
import sys
import time

import numpy as np
import scipy.fft as sfft
from scipy.spatial import cKDTree

L = 50.0


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('--pp', '--tools', '--fpm', '--pkd', '--rock-fpm', '--rock-pkd', '--pgd', '--out'):
        ap.add_argument(k, required=True)
    ap.add_argument('--npgd', type=int, default=1024)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--step', type=int, default=2126)
    ap.add_argument('--snap', type=int, default=100)
    a = ap.parse_args()
    sys.path[:0] = [a.pp, a.tools]
    import cpaint
    import pgd_fit
    from rock_cross_particles import rock, centre, per
    names = cpaint.rockstar_names(a.pp)
    F, P = rock(a.rock_fpm, a.snap, names), rock(a.rock_pkd, a.snap, names)
    o = np.argsort(-F['lm'])
    sp = np.sort(P['lm'])[::-1]
    F['lm_am'] = np.full(len(F['lm']), -np.inf)
    n = min(len(o), len(sp))
    F['lm_am'][o[:n]] = sp[:n]
    tF, tP = cKDTree(F['x'], boxsize=L), cKDTree(P['x'], boxsize=L)

    def bigger(j):
        best, bj = np.inf, -1
        for i in tP.query_ball_point(P['x'][j], 3.0):
            if P['lm'][i] <= P['lm'][j] or P['pid'][i] != -1:
                continue
            q = np.linalg.norm(per(P['x'][i] - P['x'][j])) / P['rv'][i]
            if q < best:
                best, bj = q, i
        return best, bj

    def counterpart(c, j, rad):
        idx = [i for i in tF.query_ball_point(c, rad) if abs(F['lm_am'][i] - P['lm'][j]) < 0.5]
        if not idx:
            return 'none'
        i = min(idx, key=lambda i: abs(F['lm_am'][i] - P['lm'][j]))
        return 'host' if F['pid'][i] == -1 else 'sub'

    sel = np.where((P['pid'] == -1) & (P['lm'] >= 10) & (P['lm'] < 11))[0]
    qP = np.empty(len(sel))
    bP = np.empty(len(sel), np.int64)
    for t, j in enumerate(sel):
        qP[t], bP[t] = bigger(j)
    rng = np.random.default_rng(7)
    far = np.where(qP >= 2)[0]
    take = np.sort(np.concatenate([np.where(qP < 2)[0], rng.choice(far, min(2000, len(far)), replace=False)]))
    sel, qP, bP = sel[take], qP[take], bP[take]
    cls = np.array([counterpart(P['x'][j], j, 1.5 * P['rv'][j]) for j in sel])
    log('%d pkdgrav3 hosts (near %d)' % (len(sel), (qP < 2).sum()))

    xP, idP, _ = pgd_fit.read_snap(a.pkd, a.step)
    tree = cKDTree(xP % L, boxsize=L)
    mem = []   # per host: indices into xP of its particles within Rvir, and which are within 0.5 Rvir
    for t, j in enumerate(sel):
        idx = np.asarray(tree.query_ball_point(P['x'][j], P['rv'][j]), np.int64)
        d = np.sqrt((per(xP[idx] - P['x'][j]) ** 2).sum(1))
        mem.append((idx, d < 0.5 * P['rv'][j]))
    big = {}
    for b in set(bP[qP < 2].tolist()):
        if b >= 0:
            big[b] = np.asarray(tree.query_ball_point(P['x'][b], 0.3 * P['rv'][b]), np.int64)
    del tree
    allidx = np.unique(np.concatenate([m[0] for m in mem] + list(big.values())))
    U = idP[allidx]                      # IDs of every followed particle
    xPU = xP[allidx]
    del xP
    mem = [(np.searchsorted(allidx, idx), inner) for idx, inner in mem]    # rows of the followed set
    big = {b: np.searchsorted(allidx, idx) for b, idx in big.items()}
    log('%d followed particles' % len(U))

    xF, idF, _ = pgd_fit.read_snap(a.fpm, a.step)
    rowF = np.empty(len(idP), np.int64)
    rowF[idF] = np.arange(len(idF))
    del idF, idP
    xFU = xF[rowF[U]]
    del rowF
    rho = pgd_fit.paint(np.mod(xF, L), L, a.npgd)
    del xF
    rho /= rho.mean()
    rho -= 1
    dk = sfft.rfftn(rho.astype(np.float32), workers=a.workers)
    del rho
    vers = {'fpm': xFU}
    S1 = {}
    for spec in a.pgd.split(','):
        kl, ks, al = (float(v) for v in spec.split(':'))
        if (kl, ks) not in S1:
            S1[(kl, ks)] = pgd_fit.displacement(dk, L, kl, ks, xFU, a.workers)
        vers['pgd %g:%g:%g' % (kl, ks, al)] = xFU + al * S1[(kl, ks)]
    del dk, S1
    log('PGD at the followed particles done')

    vers['pkd'] = xPU
    res = {}
    cbig = {v: {} for v in vers}
    for v, X in vers.items():
        r50, keep, sep = (np.full(len(sel), np.nan) for _ in range(3))
        for t, j in enumerate(sel):
            idx, inner = mem[t]
            if inner.sum() < 10:
                continue
            y = X[idx]
            c = centre(y)
            dd = np.sqrt((per(y - c) ** 2).sum(1))
            r50[t] = np.median(dd) / P['rv'][j]
            keep[t] = (dd[inner] < 0.5 * P['rv'][j]).mean()
            b = bP[t]
            if qP[t] < 2 and b >= 0:
                if b not in cbig[v]:
                    cbig[v][b] = centre(X[big[b]])
                sep[t] = np.linalg.norm(per(c - cbig[v][b]))
        res[v] = dict(r50=r50, keep=keep, sep=sep)
        log('version %s done' % v)
    lm = P['lm'][sel]
    lines = ['%-24s %-4s %-4s %-9s %5s  %-28s %-24s %s' % ('version', 'env', 'cls', 'log M', 'n', 'r50/r50_pkd [25-75%]',
                                                          'keep [25-75%]', 'sep/sep_pkd [25-75%]')]
    for nm, m in (('near', qP < 2), ('far', qP >= 2)):
        for c in ('host', 'sub', 'none'):
            for lo, hi in ((10.0, 10.5), (10.5, 11.0)):
                s = m & (cls == c) & np.isfinite(res['pkd']['r50']) & (lm >= lo) & (lm < hi)
                if s.sum() < 5:
                    continue
                for v in vers:
                    R = res[v]
                    q = R['r50'][s] / res['pkd']['r50'][s]
                    line = '%-24s %-4s %-4s %.1f-%.1f %5d  %.2f [%.2f-%.2f]%13s %.2f [%.2f-%.2f]' % (
                        v, nm, c, lo, hi, s.sum(), np.median(q), *np.percentile(q, [25, 75]), '',
                        np.median(R['keep'][s]), *np.percentile(R['keep'][s], [25, 75]))
                    if nm == 'near':
                        ok = s & np.isfinite(R['sep']) & np.isfinite(res['pkd']['sep'])
                        w = R['sep'][ok] / res['pkd']['sep'][ok]
                        line += '   %.2f [%.2f-%.2f]' % (np.median(w), *np.percentile(w, [25, 75]))
                    lines.append(line)
                lines.append('')
    txt = '\n'.join(lines)
    print(txt)
    with open(a.out + '.txt', 'w') as fh:
        fh.write(__doc__.split('\n\n')[0] + '\n\n' + txt + '\n')
    np.savez(a.out + '.npz', rows=sel, lm=lm, qP=qP, cls=cls,
             **{'%s_%s' % (v.replace(' ', '_'), k): res[v][k] for v in res for k in res[v]})


if __name__ == '__main__':
    main()
