#!/usr/bin/env python3
"""Where are the particles of pkdgrav3's small hosts in FastPM? (notes sec:pgd). Same ICs and IDs: for pkdgrav3
Rockstar hosts of 10 <= log Mvir < 11 at z = 0, the particles within 0.5 Rvir of the centre (pkdgrav3 positions) are
followed by ID into FastPM, where a shrinking sphere (from their median, down to 20% of them) gives their centre.
Hosts within 2 Rvir of a bigger pkdgrav3 host are 'near' (all of them), the others 'far' (a random 2000). Per class
of FastPM Rockstar counterpart at the pkdgrav3 position (host / sub / none: a FastPM halo within 1.5 Rvir with
abundance-matched mass within 0.5 dex):
  keep   fraction of the particles within 0.5 Rvir (pkdgrav3's) of their FastPM centre: matched hosts show what the
         codes' differences alone do; a clump that held together keeps as many, one that dissolved has fewer;
  off    distance of the FastPM centre from the pkdgrav3 centre / Rvir;
  sep    near only: distance to the bigger host's centre (its particles within 0.3 Rvir, followed in the same way),
         FastPM / pkdgrav3, for the same particles;
  at     the FastPM Rockstar halo within 0.5 Rvir of the FastPM centre with abundance-matched mass closest to the
         pkdgrav3 mass, if within 0.5 dex: host, sub; else none;
  any    for at = none: the most massive FastPM Rockstar halo of any mass within 0.5 Rvir of the FastPM centre, its
         abundance-matched mass - pkdgrav3's (dex): a stripped remnant (lighter), or nothing there.

  rock_cross_particles.py --pp POSTPROCESS --tools TOOLS --fpm DIR --pkd DIR --rock-fpm DIR --rock-pkd DIR
                          [--step 2126] [--snap 100] --out PREFIX           (PREFIX.txt, PREFIX.npz)
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

L = 50.0


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def per(dx):
    return (dx + L / 2) % L - L / 2


def rock(d, snap, names):
    k = pd.read_csv(os.path.join(d, 'out_%d.trees' % snap), sep=r'\s+', comment='#', header=None, names=names,
                    usecols=['ID', 'pid', 'mvir', 'rvir', 'x', 'y', 'z'], engine='c')
    return dict(id=k['ID'].values, pid=k['pid'].values, lm=np.log10(k['mvir'].values), rv=k['rvir'].values / 1e3,
                x=np.stack([k[c].values for c in 'xyz'], 1) % L)


def centre(x, frac=0.2):
    """shrinking sphere (periodic) from the median of points x (n, 3): radius x 0.9 per pass until frac of them"""
    c = np.median(x, 0)
    c = (c + np.median(per(x - c), 0)) % L
    r = np.sqrt((per(x - c) ** 2).sum(1))
    rl = r.max() * 1.001
    for _ in range(200):
        m = r < rl
        if m.sum() <= max(5, frac * len(x)):
            break
        c = (c + per(x[m] - c).mean(0)) % L
        r = np.sqrt((per(x - c) ** 2).sum(1))
        rl *= 0.9
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('--pp', '--tools', '--fpm', '--pkd', '--rock-fpm', '--rock-pkd', '--out'):
        ap.add_argument(k, required=True)
    ap.add_argument('--step', type=int, default=2126)
    ap.add_argument('--snap', type=int, default=100)
    a = ap.parse_args()
    sys.path[:0] = [a.pp, a.tools]
    import cpaint
    import pgd_fit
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
    xF, idF, _ = pgd_fit.read_snap(a.fpm, a.step)
    xFid = np.empty((len(idP), 3))
    xFid[idF] = xF
    del xF, idF
    tree = cKDTree(xP % L, boxsize=L)
    log('snapshots read, tree built')
    keep, off, sep, dany = (np.full(len(sel), np.nan) for _ in range(4))
    cF = np.full((len(sel), 3), np.nan)
    at = np.full(len(sel), '-', 'U4')
    cbig = {}
    for t, j in enumerate(sel):
        ids = idP[tree.query_ball_point(P['x'][j], 0.5 * P['rv'][j])]
        if len(ids) < 10:
            continue
        y = xFid[ids]
        c = centre(y)
        keep[t] = (np.sqrt((per(y - c) ** 2).sum(1)) < 0.5 * P['rv'][j]).mean()
        off[t] = np.linalg.norm(per(c - P['x'][j])) / P['rv'][j]
        at[t] = counterpart(c, j, 0.5 * P['rv'][j])
        cF[t] = c
        near_c = tF.query_ball_point(c, 0.5 * P['rv'][j])
        if near_c:
            dany[t] = F['lm_am'][near_c].max() - P['lm'][j]
        b = bP[t]
        if qP[t] < 2 and b >= 0:
            if b not in cbig:
                cbig[b] = centre(xFid[idP[tree.query_ball_point(P['x'][b], 0.3 * P['rv'][b])]])
            sep[t] = np.linalg.norm(per(c - cbig[b])) / np.linalg.norm(per(P['x'][j] - P['x'][b]))
    lm = P['lm'][sel]
    lines = []
    for nm, m in (('near', qP < 2), ('far', qP >= 2)):
        for c in ('host', 'sub', 'none'):
            for lo, hi in ((10.0, 10.5), (10.5, 11.0)):
                s = m & (cls == c) & np.isfinite(keep) & (lm >= lo) & (lm < hi)
                if s.sum() < 5:
                    continue
                line = '%-4s %-4s %.1f-%.1f %5d: keep %.2f [%.2f-%.2f]  off %.2f [%.2f-%.2f]' % (
                    nm, c, lo, hi, s.sum(), np.median(keep[s]), *np.percentile(keep[s], [25, 75]),
                    np.median(off[s]), *np.percentile(off[s], [25, 75]))
                if nm == 'near':
                    ok = s & np.isfinite(sep)
                    line += '  sep F/P %.2f [%.2f-%.2f]' % (np.median(sep[ok]), *np.percentile(sep[ok], [25, 75]))
                line += '  at: host %.2f sub %.2f none %.2f' % tuple((at[s] == v).mean() for v in ('host', 'sub', 'none'))
                lines.append(line)
                z = s & (at == 'none')
                if z.sum() >= 5:
                    w = z & np.isfinite(dany)
                    lines.append('      at = none (%d): a FastPM halo of any mass there %.2f; its mass - pkdgrav3 mass %s dex; '
                                 'lighter by > 0.5 dex %.2f, heavier by > 0.5 dex %.2f, nothing %.2f' % (
                                     z.sum(), w.sum() / z.sum(),
                                     ('%.2f [%.2f-%.2f]' % (np.median(dany[w]), *np.percentile(dany[w], [25, 75])))
                                     if w.sum() else '-', (dany[w] < -0.5).sum() / z.sum(), (dany[w] > 0.5).sum() / z.sum(),
                                     1 - w.sum() / z.sum()))
    txt = '\n'.join(lines)
    print(txt)
    with open(a.out + '.txt', 'w') as fh:
        fh.write(__doc__.split('\n\n')[0] + '\n' + txt + '\n')
    np.savez(a.out + '.npz', rows=sel, lm=lm, qP=qP, cls=cls, keep=keep, off=off, sep=sep, at=at, dany=dany, cF=cF)


if __name__ == '__main__':
    main()
