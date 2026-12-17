#!/usr/bin/env python3
"""Where are the pkdgrav3 Rockstar hosts that have no FastPM on-the-fly counterpart?

  miss_class.py --pp <post-process dir> --pkd <Rockstar dir> --otf <halo_otf dir> [--snap 100] [--box 50]

A pkdgrav3 host (pid = -1, Mvir > 10^10.5) is matched if an OTF halo lies within 0.5 Rvir with Mvir ratio in
(0.5, 2) (as ab_tidal.py). Each unmatched host is classed by its surroundings in the OTF catalogue:
  inside    within 1 Rvir_OTF of an OTF halo more than 2x its mass (absorbed by a larger neighbour's FOF / SO)
  near      within 3 Rvir_OTF of such a halo (FOF bridge, or a backsplash halo merged early)
  mismatch  an OTF halo within 1 Rvir (of the pkd host) of another mass (ratio outside (0.5, 2)): finder or
            mass difference, not a missing object
  absent    none of these
Per Mvir bin: fraction of hosts in each class, mean b1 and the c split (high - low quartile of b1) of the class.
"""
import argparse
import os
import re
import sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--pp', required=True)
ap.add_argument('--pkd', required=True)
ap.add_argument('--otf', required=True)
ap.add_argument('--snap', type=int, default=100)
ap.add_argument('--otf-snap', type=int, default=None, help='OTF output number if not --snap (single-output runs number it 0)')
ap.add_argument('--box', type=float, default=50.0)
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
                usecols=['ID', 'pid', 'x', 'y', 'z', 'mvir', 'rvir', 'rs'], engine='c')
k = k[(k['pid'] == -1) & (k['rs'] > 0) & (k['mvir'] > 10**10.5)].reset_index(drop=True)
kv = pd.DataFrame(hti.read_records(os.path.join(a.pkd, 'out_%d.vahc' % a.snap))).set_index('haloID').reindex(k['ID'].values)
b1 = kv['b1'].values
c = np.log10(k['rvir'] / k['rs']).values
o = hti.read_records(os.path.join(a.otf, 'out_%d.fofso' % (a.snap if a.otf_snap is None else a.otf_snap)))
o = o[o['Mvir'] > 0]
op = np.stack([o['x'], o['y'], o['z']], 1).astype(float) % L
kp = np.stack([k['x'], k['y'], k['z']], 1) % L
mo, ro = o['Mvir'].astype(float), o['Rvir'].astype(float) / 1000
mk, rk = k['mvir'].values, k['rvir'].values / 1000
tree = cKDTree(op, boxsize=L)
cls = np.full(len(k), 'absent', dtype=object)
for i in range(len(k)):
    js = tree.query_ball_point(kp[i], max(3 * ro.max(), 0.1))
    if not js:
        continue
    js = np.array(js)
    d = np.sqrt((((op[js] - kp[i] + L / 2) % L - L / 2)**2).sum(1))
    r = mk[i] / mo[js]
    if np.any((d < 0.5 * ro[js]) & (r > 0.5) & (r < 2)):
        cls[i] = 'matched'
        continue
    big = mo[js] > 2 * mk[i]
    if np.any(big & (d < ro[js])):
        cls[i] = 'inside'
    elif np.any(big & (d < 3 * ro[js])):
        cls[i] = 'near'
    elif np.any(d < rk[i]):
        cls[i] = 'mismatch'
print('snap %d: pkdgrav3 hosts with Mvir > 10^10.5: %d; OTF halos %d (split hosts %d)' % (a.snap, len(k), o.size, ((o['flags'] >> 9) & 1).sum()))
print('per class: fraction, mean b1, c split (b1 of top - bottom quartile of c_NFW within the class)')
for lo, hi in ((10.5, 11), (11, 11.5), (11.5, 12), (12, 13)):
    m = (np.log10(mk) >= lo) & (np.log10(mk) < hi) & np.isfinite(b1)
    row = []
    for nm in ('matched', 'inside', 'near', 'mismatch', 'absent'):
        q = m & (cls == nm)
        if q.sum() >= 20:
            qq = np.quantile(c[q], [0.25, 0.75])
            sp = b1[q & (c >= qq[1])].mean() - b1[q & (c <= qq[0])].mean()
            row.append('%s %.3f b1 %.2f split %+.2f' % (nm, q.sum() / m.sum(), b1[q].mean(), sp))
        else:
            row.append('%s %.3f' % (nm, q.sum() / max(m.sum(), 1)))
    print('  [%.1f,%.1f) n=%d: %s' % (lo, hi, m.sum(), ' | '.join(row)))
