#!/usr/bin/env python3
"""Concentrations of FastPM on-the-fly halos against Rockstar hosts of the pkdgrav3 reference.

  conc_otf.py --pp <post-process dir> --pkd <Rockstar dir on pkdgrav3> --snap 100 --box 50 NAME=<halo_otf dir> ...

OTF groups matched to pkdgrav3 hosts (pid = -1; nearest centre within 0.5 Rvir, Mvir ratio within 2). Per Mvir bin
(of the pkdgrav3 host): median of c_K = Rvir/rs (Klypin rs from Vmax/Vvir; OTF writes this rs), Vmax and Mvir
ratios OTF/pkdgrav3, for each run given.
"""
import argparse
import os
import re
import sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--pp', required=True)
ap.add_argument('--pkd', required=True)
ap.add_argument('--snap', type=int, default=100)
ap.add_argument('--box', type=float, default=50.0)
ap.add_argument('runs', nargs='+')
a = ap.parse_args()
sys.path.insert(0, a.pp)
import halo_table_io as hti  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

L = a.box
src = open(os.path.join(a.pp, 'readers.py')).read()
names = list(eval(re.search(r'self\.halodatatype = (\{.*?\})\n', src, re.S).group(1),
                   {'int': int, 'float': float}).keys())
k = pd.read_csv(os.path.join(a.pkd, 'out_%d.trees' % a.snap), sep=r'\s+', comment='#', header=None, names=names,
                usecols=['pid', 'x', 'y', 'z', 'mvir', 'rvir', 'rs_klypin', 'vmax'], engine='c')
k = k[(k['pid'] == -1) & (k['rs_klypin'] > 0)].reset_index(drop=True)
kp = np.stack([k['x'], k['y'], k['z']], 1) % L
cK_k = k['rvir'].values / k['rs_klypin'].values
tree = cKDTree(kp, boxsize=L)
bins = ((1e10, 1e11), (1e11, 1e12), (1e12, 1e13), (1e13, 1e16))
print('snap %d: median over matched hosts of c_K(OTF)/c_K(pkd), Vmax ratio, Mvir ratio; median c_K(pkd) per bin' % a.snap)
for nm, d in (r.split('=', 1) for r in a.runs):
    f = os.path.join(d, 'out_%d.fofso' % a.snap)
    if not os.path.exists(f):   # a run with fewer outputs numbers them from 0: take its last output
        import glob
        f = max(glob.glob(os.path.join(d, 'out_*.fofso')), key=lambda x: int(re.search(r'out_(\d+)', x).group(1)))
    o = hti.read_records(f)
    op = np.stack([o['x'], o['y'], o['z']], 1).astype(float) % L
    dd, j = tree.query(op)
    mo = o['Mvir'].astype(float)
    r = k['mvir'].values[j] / np.maximum(mo, 1)
    ok = (mo > 0) & (o['rs'] > 0) & (dd < 0.5 * o['Rvir'] / 1000) & (r > 0.5) & (r < 2)
    cK_o = o['Rvir'].astype(float) / np.where(o['rs'] > 0, o['rs'], np.nan)
    row = []
    for lo, hi in bins:
        m = ok & (k['mvir'].values[j] >= lo) & (k['mvir'].values[j] < hi)
        if m.sum() < 5:
            continue
        row.append('[%.0e,%.0e) n=%d c %.3f Vmax %.3f M %.3f (c_pkd %.1f)' % (
            lo, hi, m.sum(), np.median(cK_o[m] / cK_k[j[m]]), np.median(o['Vmax'][m] / k['vmax'].values[j[m]]),
            np.median(mo[m] / k['mvir'].values[j[m]]), np.median(cK_k[j[m]])))
    print('  %-10s %s' % (nm, ' | '.join(row)))
