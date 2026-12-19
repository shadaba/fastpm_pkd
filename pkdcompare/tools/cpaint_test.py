#!/usr/bin/env python
"""Test painted concentrations (out_<snap>.cpaint) of FastPM hosts against pkdgrav3 Rockstar hosts of the same IC.
Hosts: pid = -1 (in-run host rule) or, for catalogues without pid, centre outside Rvir of every more massive halo.
Per output and Mvir bin: n, median and rms of log10 c (pkdgrav3 true / FastPM painted), and the b1 split
b1(top c quartile) - b1(bottom quartile) +- bootstrap (pkdgrav3 true / painted).

usage: cpaint_test.py --pp POSTPROCESS --otf HALODIR --pkd DIR --aout outputs_a.txt --box 50 [--snaps 100,52]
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
ap.add_argument('--aout', required=True)
ap.add_argument('--box', type=float, required=True)
ap.add_argument('--snaps', default='100,90,80,70,60,52,45,40,30,20')
a = ap.parse_args()
sys.path.insert(0, a.pp)
import halo_table_io as hti  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

L = a.box
names = cpaint.rockstar_names(a.pp)
aout = np.sort(np.loadtxt(a.aout))
BINS = ((10**10.5, 1e11), (1e11, 10**11.5), (10**11.5, 1e12), (1e12, 1e13), (1e13, 1e15))
rng = np.random.default_rng(7)


def split(c, b):
    if len(c) < 80:
        return None
    q = np.quantile(c, [0.25, 0.75])
    x, y = b[c <= q[0]], b[c >= q[1]]
    bs = [rng.choice(y, y.size).mean() - rng.choice(x, x.size).mean() for _ in range(200)]
    return y.mean() - x.mean(), np.std(bs)


tot = {'n': 0, 'chi2': 0.0}
for s in [int(v) for v in a.snaps.split(',')]:
    o = hti.read_records(os.path.join(a.otf, 'out_%d.fofso' % s))
    cp = pd.DataFrame(hti.read_records(os.path.join(a.otf, 'out_%d.cpaint' % s))).set_index('haloID')
    cp = cp.reindex(o['haloID'].astype(np.int64))
    v = pd.DataFrame(hti.read_records(os.path.join(a.otf, 'out_%d.vahc' % s))).set_index('haloID')
    v = v.reindex(o['haloID'].astype(np.int64))
    mo = o['Mvir'].astype(float)
    host = cpaint.hosts(o, L)
    how = 'pid = -1' if 'pid' in o.dtype.names else 'outside bigger Rvir (python)'
    k = pd.read_csv(os.path.join(a.pkd, 'out_%d.trees' % s), sep=r'\s+', comment='#', header=None, names=names,
                    usecols=['ID', 'pid', 'mvir', 'rvir', 'rs'], engine='c')
    k = k[(k['pid'] == -1) & (k['rs'] > 0)].reset_index(drop=True)
    kv = pd.DataFrame(hti.read_records(os.path.join(a.pkd, 'out_%d.vahc' % s))).set_index('haloID').reindex(k['ID'].values)
    kc, kb, km = np.log10(k['rvir'].values / k['rs'].values), kv['b1'].values, k['mvir'].values
    oc, ob = np.log10(cp['c_paint'].values), v['b1'].values
    print('\n== snap %d (z = %.3f), FastPM hosts: %s; per Mvir bin: n pkd/OTF | median log c | rms log c | b1 split'
          % (s, 1 / aout[s] - 1, how))
    for lo, hi in BINS:
        mk = (km >= lo) & (km < hi) & np.isfinite(kc) & np.isfinite(kb)
        mf = host & (mo >= lo) & (mo < hi) & np.isfinite(oc) & np.isfinite(ob)
        if mk.sum() < 20 or mf.sum() < 20:
            continue
        sk, sf = split(kc[mk], kb[mk]), split(oc[mf], ob[mf])
        tot.setdefault('off', []).append(np.median(oc[mf]) - np.median(kc[mk]))
        row = '  [%.1f,%.1f) %6d/%6d | %.3f/%.3f | %.3f/%.3f' % (
            np.log10(lo), np.log10(hi), mk.sum(), mf.sum(), np.median(kc[mk]), np.median(oc[mf]),
            np.std(kc[mk]), np.std(oc[mf]))
        if sk and sf:
            row += ' | %+.2f+-%.2f / %+.2f+-%.2f  (%+.1f sigma)' % (sk[0], sk[1], sf[0], sf[1],
                                                                 (sf[0] - sk[0]) / np.hypot(sk[1], sf[1]))
            tot['n'] += 1
            tot['chi2'] += ((sf[0] - sk[0]) / np.hypot(sk[1], sf[1]))**2
        print(row)
print('\nb1 split, all outputs and bins: chi2 %.1f for %d values (painted against pkdgrav3, bootstrap errors '
      'of both added in quadrature)' % (tot['chi2'], tot['n']))
print('median log c, painted - pkdgrav3, all outputs and bins: mean %+.3f, rms %.3f, max |.| %.3f' % (
    np.mean(tot['off']), np.sqrt(np.mean(np.square(tot['off']))), np.max(np.abs(tot['off']))))
