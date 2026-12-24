#!/usr/bin/env python3
"""Rejected cores of a core dump (halo_otf_dump_cores) by their distance to their group's main core in units of the
main's Rockstar Rvir (main core matched to the nearest Rockstar halo on the same particles within 0.3 Rvir), and what
Rockstar has within 0.5 Rvir of each: a host, a subhalo or nothing (notes sec:psplit). Shows which cores an
acceptance test at Rockstar's radius would add, and how many of them Rockstar does not call hosts.
  rock_rejected_dist.py CORESDIR ROCKDIR PP TOOLS SLOT SNAP"""
import glob
import os
import sys
import numpy as np
from scipy.spatial import cKDTree
cdir, rock, pp, tools, slot, snap = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
sys.path.insert(0, tools); sys.path.insert(0, pp)
import cpaint, otf_rock_diag  # noqa
L = 50.0
C = np.concatenate([np.loadtxt(f, ndmin=2) for f in sorted(glob.glob(os.path.join(cdir, 'cores_%d.*.txt' % slot))) if os.path.getsize(f) > 0])
x, n, par, st = C[:, 0:3] % L, C[:, 7], C[:, 9].astype(np.int64), C[:, 10].astype(int)
R = otf_rock_diag.read_rock_all(rock, snap, cpaint.rockstar_names(pp))
ok = R['m'] > 0
Rx, Rm, Rr, Rpid = R['x'][ok], R['m'][ok], R['rv'][ok] / 1000.0, R['pid'][ok]
tr = cKDTree(Rx, boxsize=L)
main = {p: i for i, (p, s) in enumerate(zip(par, st)) if s == 0}
dm, jm = tr.query(x, k=1)
okm = dm < 0.3 * Rr[jm]
rej = np.where(st == 2)[0]
mi = np.array([main.get(p, -1) for p in par[rej]])
good = (mi >= 0) & okm[np.maximum(mi, 0)]
rej, mi = rej[good], mi[good]
d = x[rej] - x[mi]; d -= L * np.round(d / L)
q = np.sqrt((d ** 2).sum(1)) / Rr[jm[mi]]
# what Rockstar has at the rejected core
dc, jc = tr.query(x[rej], k=1)
hit = dc < 0.5 * Rr[jc]
kind = np.where(~hit, 'none', np.where(Rpid[jc] == -1, 'host', 'sub'))
lmc = np.log10(Rm[jc])
print('slot %d (output %d): rejected cores with a matched main: %d' % (slot, snap, len(rej)))
for lo, hi in ((0, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.0), (1.0, 1.1), (1.1, 1.3), (1.3, 9)):
    s = (q >= lo) & (q < hi)
    h = s & (kind == 'host')
    print('  d/Rvir_rock(main) %.1f-%.1f: %5d cores; Rockstar host %4d (10-10.5: %4d), sub %4d, none %5d; median n %d' % (
        lo, hi, s.sum(), h.sum(), (h & (lmc >= 10) & (lmc < 10.5)).sum(), (s & (kind == 'sub')).sum(),
        (s & (kind == 'none')).sum(), np.median(n[rej][s]) if s.any() else 0))
