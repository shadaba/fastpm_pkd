#!/usr/bin/env python3
"""Column-by-column comparison of two directories of FastPM Parquet halo tables (out_<snap>_<table>.parquet):
converter 1.2 (--new) against 1.1 (--old). Expected: every column of 1.1 either identical in 1.2, or one of the 1.2
changes (the SO masses painted; RAW columns NaN with their values in <name>_fastpm; R_Delta, Rvmax renamed), in which
case the moved column is checked to equal the old one. Also summary numbers of the painted SO masses."""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument('--old', required=True)
ap.add_argument('--new', required=True)
ap.add_argument('--tools', required=True)
a = ap.parse_args()
sys.path.insert(0, a.tools)
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location('otf12', os.path.join(a.tools, 'otf_to_parquet.py'))
O = importlib.util.module_from_spec(spec)
spec.loader.exec_module(O)
MOVED = {c: c + '_fastpm' for c in O.RAW_BASIC + O.RAW_EXT + O.MDP + O.RAW_EXTRA}
files = sorted(glob.glob(os.path.join(a.old, 'out_*_*.parquet')))
bad, nsame, nmoved, nfile = [], 0, 0, 0
stats = []
for f in files:
    fn = os.path.basename(f)
    g = os.path.join(a.new, fn)
    if not os.path.exists(g):
        bad.append('%s: missing in new' % fn)
        continue
    nfile += 1
    t0, t1 = pq.read_table(f), pq.read_table(g)
    if t0.num_rows != t1.num_rows:
        bad.append('%s: rows %d vs %d' % (fn, t0.num_rows, t1.num_rows))
        continue
    c1 = set(t1.column_names)
    for c in t0.column_names:
        x = t0.column(c).to_numpy()
        if c in MOVED:
            m = MOVED[c]
            if m not in c1:
                bad.append('%s: %s moved, but no %s' % (fn, c, m))
                continue
            y = t1.column(m).to_numpy()
            if not (np.array_equal(x, y, equal_nan=True) and x.dtype == y.dtype):
                bad.append('%s: %s != %s of 1.1' % (fn, m, c))
            nmoved += 1
            if c in O.MDP:
                continue
            if c in c1 and not np.all(np.isnan(t1.column(c).to_numpy())):
                bad.append('%s: %s is not NaN in 1.2' % (fn, c))
            continue
        if c not in c1:
            bad.append('%s: %s dropped' % (fn, c))
            continue
        y = t1.column(c).to_numpy()
        if not (np.array_equal(x, y, equal_nan=True) and x.dtype == y.dtype):
            bad.append('%s: %s differs' % (fn, c))
        else:
            nsame += 1
    if fn.endswith('_basic.parquet'):
        s = int(re.search(r'out_(\d+)_', fn).group(1))
        b = {c: t1.column(c).to_numpy().astype(float) for c in ['pid', 'Mvir'] + O.MDP + [m + '_fastpm' for m in O.MDP]}
        h = (b['pid'] == -1) & (b['Mvir'] > 0)
        row = [s, int(h.sum())]
        for m in O.MDP:
            r, rf = b[m][h] / b['Mvir'][h], b[m + '_fastpm'][h] / b['Mvir'][h]
            row += [np.median(r), np.median(rf), np.mean(b[m][h] == 0)]
        order = np.all(b['M200c'][h] <= b['M200b'][h] * (1 + 1e-6)) and np.all(b['M2500c'][h] <= b['M500c'][h] * (1 + 1e-6))
        stats.append(row + [bool(order)])
print('%d files; %d columns identical, %d moved (checked), %d problems' % (nfile, nsame, nmoved, len(bad)))
for b_ in bad[:40]:
    print('  ' + b_)
print('output hosts | median M/Mvir painted, own, zero fraction painted: 200b | 200c | 500c | 2500c | ordered')
for r in stats:
    if r[0] in (100, 90, 80, 70, 52, 40, 30, 20, 10) or r is stats[-1]:
        print('%3d %8d | ' % (r[0], r[1]) + ' | '.join('%.3f %.3f %.4f' % tuple(r[2 + 3 * i:5 + 3 * i]) for i in range(4))
              + ' | %s' % r[-1])
