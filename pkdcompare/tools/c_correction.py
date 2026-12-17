#!/usr/bin/env python3
"""How well can pkdgrav3 halo concentrations be predicted from FastPM halo properties?

  c_correction.py --pp <post-process dir> --fpm <Rockstar+ctrees on FastPM> --pkd <Rockstar+ctrees on pkdgrav3>
                  --aout <outputs_a.txt> [--box 50] [--snaps 100,70,52] [--out ccorr]

Hosts of the two catalogues are matched (position within 0.5 Rvir, Mvir ratio within 2). Target: log10 c of the
pkdgrav3 host (c_NFW = Rvir/rs, c_K = Rvir/rs_klypin). Predictors from the FastPM host: log Mvir, log(Vmax/Vvir),
log c_K, log c_NFW, the half-mass scale of its consistent-trees main branch (halfmassscale), Mpeak/Mvir, and the
same half-mass scale of the pkdgrav3 host (as the upper bound of what an exact history gives). Linear least squares
in the predictors (plus squares of log M), two-fold cross-validated rms of log10 c, per snapshot and mass bin;
the coefficients of the model fit on all pairs are written to <out>_coef.txt.
"""
import argparse
import os
import re
import sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--pp', required=True)
ap.add_argument('--fpm', required=True)
ap.add_argument('--pkd', required=True)
ap.add_argument('--aout', required=True)
ap.add_argument('--box', type=float, default=50.0)
ap.add_argument('--snaps', default='100,70,52')
ap.add_argument('--out', default='ccorr')
a = ap.parse_args()
sys.path.insert(0, a.pp)
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

L = a.box
aout = np.sort(np.loadtxt(a.aout))
src = open(os.path.join(a.pp, 'readers.py')).read()
names = list(eval(re.search(r'self\.halodatatype = (\{.*?\})\n', src, re.S).group(1),
                   {'int': int, 'float': float}).keys())
USE = ['pid', 'rvir', 'rs', 'rs_klypin', 'vmax', 'x', 'y', 'z', 'mvir', 'halfmassscale', 'mpeak']
G = 4.30091e-6  # kpc (km/s)^2 / Msun
log = open(a.out + '.txt', 'w')
coef = open(a.out + '_coef.txt', 'w')


def say(*x):
    s = ' '.join(str(v) for v in x)
    print(s, flush=True)
    log.write(s + '\n')


def hosts(d, s):
    t = pd.read_csv(os.path.join(d, 'out_%d.trees' % s), sep=r'\s+', comment='#', header=None, names=names,
                    usecols=USE, engine='c')
    t = t[(t['pid'] == -1) & (t['rs'] > 0) & (t['rs_klypin'] > 0)].reset_index(drop=True)
    return t


def pos(t):
    return np.stack([t['x'].values, t['y'].values, t['z'].values], 1) % L


def cv_rms(X, y, k=2, seed=1):
    rng = np.random.default_rng(seed)
    f = rng.integers(0, k, y.size)
    res = np.empty_like(y)
    for i in range(k):
        tr, te = f != i, f == i
        w = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        res[te] = y[te] - X[te] @ w
    return res


for s in [int(v) for v in a.snaps.split(',')]:
    sc = aout[s]
    f = hosts(a.fpm, s)
    k = hosts(a.pkd, s)
    dd, j = cKDTree(pos(k), boxsize=L).query(pos(f))
    r = k['mvir'].values[j] / f['mvir'].values
    ok = (dd < 0.5 * f['rvir'].values / 1000) & (r > 0.5) & (r < 2) & (f['mvir'].values > 1e10)
    f, kk = f[ok].reset_index(drop=True), k.iloc[j[ok]].reset_index(drop=True)
    vv = np.sqrt(G * f['mvir'].values / (f['rvir'].values * sc))    # Rockstar: Vvir from the physical radius
    lM = np.log10(f['mvir'].values)
    P = {
        'logM': lM - 11, 'logM2': (lM - 11)**2,
        'vrat': np.log10(f['vmax'].values / vv),
        'cK': np.log10(f['rvir'].values / f['rs_klypin'].values),
        'cN': np.log10(f['rvir'].values / f['rs'].values),
        'ah': f['halfmassscale'].values / sc,
        'mp': np.log10(np.maximum(f['mpeak'].values / f['mvir'].values, 1)),
        'ah_pkd': kk['halfmassscale'].values / sc,
    }
    say('\n=== snap %d z = %.3f: %d matched hosts (Mvir_fpm > 1e10)' % (s, 1 / sc - 1, ok.sum()))
    say('  corr with log c_NFW(pkd):  ' + '  '.join('%s %.3f' % (n, np.corrcoef(v, np.log10(kk['rvir'] / kk['rs']))[0, 1])
                                               for n, v in P.items() if n != 'logM2'))
    sets = [
        ('M', ['logM', 'logM2']),
        ('M+cK', ['logM', 'logM2', 'cK']),
        ('M+vrat+cK+cN', ['logM', 'logM2', 'vrat', 'cK', 'cN']),
        ('M+ah(fpm)', ['logM', 'logM2', 'ah']),
        ('M+vrat+cK+cN+ah+mp (fpm)', ['logM', 'logM2', 'vrat', 'cK', 'cN', 'ah', 'mp']),
        ('M+ah(pkd) [bound]', ['logM', 'logM2', 'ah_pkd']),
    ]
    for tgt, yv in (('c_NFW', np.log10(kk['rvir'].values / kk['rs'].values)),
                    ('c_K', np.log10(kk['rvir'].values / kk['rs_klypin'].values))):
        say('  target log10 %s(pkd): rms (dex), cross-validated; columns: all, Mvir bins 1e10-1e11, 1e11-1e12, >1e12' % tgt)
        g = np.isfinite(yv)
        for nm, cols in sets:
            X = np.column_stack([np.ones(g.sum())] + [P[c][g] for c in cols])
            res = cv_rms(X, yv[g])
            row = ['%.3f' % np.sqrt(np.mean(res**2))]
            for lo, hi in ((1e10, 1e11), (1e11, 1e12), (1e12, 1e17)):
                m = (f['mvir'].values[g] >= lo) & (f['mvir'].values[g] < hi)
                row.append('%.3f(%d)' % (np.sqrt(np.mean(res[m]**2)), m.sum()) if m.sum() > 5 else '-')
            say('    %-28s %s' % (nm, '  '.join(row)))
            w = np.linalg.lstsq(X, yv[g], rcond=None)[0]
            coef.write('snap %d %s %s: %s\n' % (s, tgt, nm, ' '.join('%s=%.5g' % (c, v) for c, v in zip(['1'] + cols, w))))
        say('    scatter of log10 %s(pkd) itself: %.3f' % (tgt, np.std(yv[g])))
log.close()
coef.close()
