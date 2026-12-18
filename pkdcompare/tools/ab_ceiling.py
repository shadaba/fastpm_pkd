#!/usr/bin/env python
"""Ceiling of any concentration correction, measured on pkdgrav3 alone.

For pkdgrav3 Rockstar hosts (pid = -1) at the given outputs: fit log c_NFW (Rockstar rvir/rs) on predictors that
FastPM resolves (mass, tidal anisotropy / overdensity at 2, 4, 8 R200b, per-halo bias b1 from vahc, distance to the
nearest more massive host, mass history), 2-fold cross-validated (random halves). Then split each Mvir bin into
quartiles of the painted c (prediction + Gaussian residual of the fit rms, as ab_tidal.corrected; and prediction
alone) and report b1(top) - b1(bottom), next to the true c. If the painted c of a predictor set does not reach the
true signal here, no correction of FastPM built on that set can reach it either, whatever FastPM does.
Also: the true signal split by distance to a more massive neighbour (is it a neighbour effect?).

usage: ab_ceiling.py --pp POSTPROCESS --pkd DIR --aout outputs_a.txt [--box 50] [--snaps 100,52] [--out ab_ceiling]
"""
import argparse
import os
import re
import sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--pp', required=True)
ap.add_argument('--pkd', required=True)
ap.add_argument('--aout', required=True)
ap.add_argument('--box', type=float, default=50.0)
ap.add_argument('--snaps', default='100,52')
ap.add_argument('--out', default='ab_ceiling')
a = ap.parse_args()
sys.path.insert(0, a.pp)
import halo_table_io as hti  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

L = a.box
aout = np.sort(np.loadtxt(a.aout))
src = open(os.path.join(a.pp, 'readers.py')).read()
names = list(eval(re.search(r'self\.halodatatype = (\{.*?\})\n', src, re.S).group(1),
                   {'int': int, 'float': float}).keys())
ABBINS = ((10**10.5, 1e11), (1e11, 10**11.5), (10**11.5, 1e12), (1e12, 1e13))
rng = np.random.default_rng(3)
log = open(a.out + '.txt', 'w')


def say(*x):
    s = ' '.join(str(v) for v in x)
    print(s, flush=True)
    log.write(s + '\n')


def L10(x):
    return np.log10(np.maximum(np.asarray(x, float), 1e-30))


def tidal(v, n):
    l1, l2, l3 = (np.asarray(v['lam%d_R%dR200b' % (i, n)], float) for i in (1, 2, 3))
    d = l1 + l2 + l3
    q = np.sqrt(0.5 * ((l1 - l2)**2 + (l2 - l3)**2 + (l3 - l1)**2))
    return np.where(1 + d > 0, q / np.maximum(1 + d, 1e-30), np.nan), d


def qbias(M, c, b, msk, nboot=200):
    rows = []
    for lo, hi in ABBINS:
        m = msk & (M >= lo) & (M < hi)
        if m.sum() < 80:
            rows.append('%28s' % '-')
            continue
        cc, bb = c[m], b[m]
        q = np.quantile(cc, [0.25, 0.75])
        x, y = bb[cc <= q[0]], bb[cc >= q[1]]
        bs = [rng.choice(y, y.size).mean() - rng.choice(x, x.size).mean() for _ in range(nboot)]
        rows.append('%5d %+.2f+-%.2f' % (m.sum(), y.mean() - x.mean(), np.std(bs)))
    return ' | '.join(rows)


SETS = [
    ('M only', ['lm', 'lm2']),
    ('M + alpha,delta (2,4,8)', ['lm', 'lm2', 'a2', 'a4', 'a8', 'd2', 'd4', 'd8']),
    ('M + alpha,delta + b1', ['lm', 'lm2', 'a2', 'a4', 'a8', 'd2', 'd4', 'd8', 'b1']),
    ('M + env + b1 + d to bigger nb', ['lm', 'lm2', 'a2', 'a4', 'a8', 'd2', 'd4', 'd8', 'b1', 'dpar']),
    ('... + history (a_half, Mpeak/M, acc)', ['lm', 'lm2', 'a2', 'a4', 'a8', 'd2', 'd4', 'd8', 'b1', 'dpar',
                                             'ah', 'mp', 'acc']),
    ('history only (+M)', ['lm', 'lm2', 'ah', 'mp', 'acc']),
]

for s in [int(v) for v in a.snaps.split(',')]:
    k = pd.read_csv(os.path.join(a.pkd, 'out_%d.trees' % s), sep=r'\s+', comment='#', header=None, names=names,
                    usecols=['ID', 'pid', 'x', 'y', 'z', 'mvir', 'rvir', 'rs', 'mpeak', 'halfmassscale',
                             'accrate_1tdyn'], engine='c')
    k = k[(k['pid'] == -1) & (k['rs'] > 0) & (k['mvir'] > 1e10)].reset_index(drop=True)
    kv = pd.DataFrame(hti.read_records(os.path.join(a.pkd, 'out_%d.vahc' % s))).set_index('haloID').reindex(k['ID'].values)
    sc = aout[s]
    d = pd.DataFrame({'M': k['mvir'].values, 'lm': L10(k['mvir']) - 11, 'b1': kv['b1'].values,
                      'c': L10(k['rvir'] / k['rs'])})
    d['lm2'] = d['lm']**2
    for n in (2, 4, 8):
        al, dl = tidal(kv, n)
        d['a%d' % n] = L10(al)
        d['d%d' % n] = np.log10(np.maximum(1 + dl, 1e-3))
    d['ah'] = k['halfmassscale'].values / sc
    d['mp'] = L10(np.maximum(k['mpeak'].values / k['mvir'].values, 1))
    d['acc'] = np.arcsinh(k['accrate_1tdyn'].values / k['mvir'].values * 1e9)   # per Gyr-ish, signed, compressed
    pos = np.stack([k['x'], k['y'], k['z']], 1) % L
    mo, rv = k['mvir'].values, k['rvir'].values / 1000
    dn, jn = cKDTree(pos, boxsize=L).query(pos, k=33)
    q = np.where(mo[jn] > mo[:, None], dn / np.maximum(rv[jn], 1e-6), np.inf)
    d['dpar'] = np.log10(np.clip(q.min(1), 0.05, 10.0))
    d = d[np.all(np.isfinite(d.values), axis=1)].reset_index(drop=True)
    M, b = d['M'].values, d['b1'].values
    allm = np.ones(len(d), bool)
    say('\n== snap %d (z = %.3f): %d pkdgrav3 hosts > 1e10 with all predictors' % (s, 1 / sc - 1, len(d)))
    say('   bins %s; columns: n, b1(top c quartile) - b1(bottom) +- bootstrap' %
        ', '.join('[%.1f,%.1f)' % (np.log10(lo), np.log10(hi)) for lo, hi in ABBINS))
    say('  %-44s %s' % ('true c_NFW', qbias(M, d['c'].values, b, allm)))
    for nm, cols in SETS:
        X = np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])
        half = rng.random(len(d)) < 0.5
        pred, res = np.empty(len(d)), np.empty(len(d))
        for tr in (half, ~half):
            w = np.linalg.lstsq(X[tr], d['c'].values[tr], rcond=None)[0]
            pred[~tr] = X[~tr] @ w
        res = d['c'].values - pred
        sig = res.std()
        paint = pred + rng.normal(0, sig, len(d))
        say('  %-44s %s   (cv rms %.3f dex, r = %.2f)' % ('painted: ' + nm, qbias(M, paint, b, allm), sig,
                                                        np.corrcoef(pred, d['c'].values)[0, 1]))
        say('  %-44s %s' % ('  prediction only (no scatter)', qbias(M, pred, b, allm)))
    for lab, m in (('true c, within 2 Rvir of a bigger host', d['dpar'].values < np.log10(2)),
                   ('true c, 2-5 Rvir', (d['dpar'].values >= np.log10(2)) & (d['dpar'].values < np.log10(5))),
                   ('true c, beyond 5 Rvir', d['dpar'].values >= np.log10(5))):
        say('  %-44s %s   (%.1f%% of hosts)' % (lab, qbias(M, d['c'].values, b, m), 100 * m.mean()))
    for lab, m in (('true c, excluding hosts within 2 Rvir', d['dpar'].values >= np.log10(2)),
                   ('true c, excluding hosts within 5 Rvir', d['dpar'].values >= np.log10(5))):
        say('  %-44s %s' % (lab, qbias(M, d['c'].values, b, m)))
