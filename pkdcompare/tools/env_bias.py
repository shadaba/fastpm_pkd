#!/usr/bin/env python
"""Environment variables of matched halos: FastPM on-the-fly (in-run vahc) against pkdgrav3 (Rockstar + vahc).

Match: each pkdgrav3 host (pid = -1, Mvir > 1e10) to the nearest FastPM host within 0.5 Rvir with Mvir ratio in
[0.5, 2]. For every tidal scale in the vahc (n R200b and fixed Mpc/h; R_G as in addvalue) and both codes:
  delta = trace, q = shear magnitude sqrt(((l1-l2)^2 + (l2-l3)^2 + (l3-l1)^2) / 2), alpha = q / (1 + delta),
plus b1 and Mvir, R200b. Per Mvir bin (pkdgrav3 mass): mean difference FastPM - pkdgrav3 of log10 alpha, log10 q,
log10(1 + delta), the rms of the difference, the correlation, and the slope of FastPM on pkdgrav3.
The n R200b scales use each code's own R200b, so a radius bias shows up there and not at the fixed scales.

usage: env_bias.py --pp POSTPROCESS --otf HALODIR --pkd DIR --box 50 [--snaps 100,52]
"""
import argparse
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpaint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--pp', required=True)
ap.add_argument('--otf', required=True)
ap.add_argument('--pkd', required=True)
ap.add_argument('--box', type=float, required=True)
ap.add_argument('--snaps', default='100,52')
a = ap.parse_args()
sys.path.insert(0, a.pp)
import halo_table_io as hti  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

L = a.box
names = cpaint.rockstar_names(a.pp)
BINS = ((1e10, 10**10.5), (10**10.5, 1e11), (1e11, 1e12), (1e12, 1e15))
SCALES = ['R2R200b', 'R4R200b', 'R6R200b', 'R8R200b', 'R2Mpch', 'R3Mpch', 'R5Mpch']


def env(v, sc):
    l1, l2, l3 = (np.asarray(v['lam%d_%s' % (i, sc)], float) for i in (1, 2, 3))
    d = l1 + l2 + l3
    q = np.sqrt(0.5 * ((l1 - l2)**2 + (l2 - l3)**2 + (l3 - l1)**2))
    with np.errstate(all='ignore'):
        return {'alpha': np.where(1 + d > 0, np.log10(q / (1 + d)), np.nan), 'q': np.log10(q),
                'delta': np.where(1 + d > 0, np.log10(1 + d), np.nan)}


def stats(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 30:
        return '%24s' % '-'
    x, y = x[ok], y[ok]
    d = y - x
    sl = np.cov(x, y)[0, 1] / np.var(x)
    return '%+.3f %.3f %.3f %.2f' % (d.mean(), d.std(), np.corrcoef(x, y)[0, 1], sl)


for s in [int(v) for v in a.snaps.split(',')]:
    o = hti.read_records(os.path.join(a.otf, 'out_%d.fofso' % s))
    o = o[cpaint.hosts(o, L)]
    vo = pd.DataFrame(hti.read_records(os.path.join(a.otf, 'out_%d.vahc' % s))).set_index('haloID')
    vo = vo.reindex(o['haloID'].astype(np.int64))
    k = pd.read_csv(os.path.join(a.pkd, 'out_%d.trees' % s), sep=r'\s+', comment='#', header=None, names=names,
                    usecols=['ID', 'pid', 'x', 'y', 'z', 'mvir', 'rvir', 'm200b'], engine='c')
    k = k[(k['pid'] == -1) & (k['mvir'] > 1e10)].reset_index(drop=True)
    vk = pd.DataFrame(hti.read_records(os.path.join(a.pkd, 'out_%d.vahc' % s))).set_index('haloID').reindex(k['ID'].values)
    pos = np.stack([o['x'], o['y'], o['z']], 1).astype(float) % L
    dd, j = cKDTree(pos, boxsize=L).query(np.stack([k['x'], k['y'], k['z']], 1) % L)
    r = o['Mvir'].astype(float)[j] / k['mvir'].values
    m = (dd < 0.5 * k['rvir'].values / 1000) & (r > 0.5) & (r < 2)
    jm = j[m]
    km = k['mvir'].values[m]
    print('\n== snap %d: %d pkdgrav3 hosts > 1e10, %d matched; columns per Mvir bin (pkdgrav3 mass): '
          'mean(FastPM - pkd)  rms(diff)  corr  slope' % (s, len(k), m.sum()))
    print('   bins %s' % ', '.join('[%.1f,%.1f)' % (np.log10(lo), np.log10(hi)) for lo, hi in BINS))
    mo = np.log10(o['Mvir'].astype(float)[jm]); mk = np.log10(km)
    ro = np.log10(o['R200b'].astype(float)[jm]); rk = np.log10(np.cbrt(k['m200b'].values[m]))  # R200b ~ M200b^1/3
    sel = [(km >= lo) & (km < hi) for lo, hi in BINS]
    print('  %-26s %s' % ('log Mvir', ' | '.join(stats(mk[b], mo[b]) for b in sel)))
    print('  %-26s %s' % ('b1', ' | '.join(stats(vk['b1'].values[m][b], vo['b1'].values[jm][b]) for b in sel)))
    for sc in SCALES:
        eo, ek = env(vo.iloc[jm], sc), env(vk[m], sc)
        for q in ('alpha', 'q', 'delta'):
            print('  %-26s %s' % ('log %s %s' % (q if q != 'delta' else '(1+delta)', sc),
                                  ' | '.join(stats(ek[q][b], eo[q][b]) for b in sel)))
