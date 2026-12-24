#!/usr/bin/env python3
"""Replay the split's acceptance test on a core dump (halo_otf_dump_cores) without a run (notes sec:psplit), for
several values of halo_otf_split_racc (main's radius at most racc x Rvir of its core's particles) and of a factor
facc on the usual radius (facc x Rvir of the group's particles outside the other cores). With racc 0, facc 1 it
must give the dump's split hosts exactly. For each: the split hosts it adds, and whether a Rockstar halo on the same
particles (fpm512) lies within 0.5 of its Rvir of each new one's centre of mass, a host or a subhalo.
  racc_replay.py CORESDIR ROCKDIR PKDDIR OTFDIR PP TOOLS [SLOT]   (PKDDIR: unused; OTFDIR/outputs.txt maps SLOT
  to the sahyadri output, default slot 9 = z = 0)"""
import glob
import os
import sys
import numpy as np
from scipy.spatial import cKDTree
cdir, rock, pkd, otf, pp, tools = sys.argv[1:7]
slot = int(sys.argv[7]) if len(sys.argv) > 7 else 9
snap = int(open(os.path.join(otf, 'outputs.txt')).read().split()[slot]) if os.path.exists(os.path.join(otf, 'outputs.txt')) else 100
sys.path.insert(0, tools); sys.path.insert(0, pp)
import cpaint, cam_twin, cam_mass, otf_rock_diag  # noqa
L = 50.0; Om = 0.3137721; RHO_CRIT = 2.77519737e11; mp = Om * RHO_CRIT * L ** 3 / 512 ** 3
files = sorted(glob.glob(os.path.join(cdir, 'cores_%d.*.txt' % slot)))
a_out = float(open(files[0]).readline().split()[2].rstrip(';'))
C = np.concatenate([np.loadtxt(f, ndmin=2) for f in files if os.path.getsize(f) > 0])
x, n, par, st, nm = C[:, 0:3] % L, C[:, 7], C[:, 9].astype(np.int64), C[:, 10].astype(int), C[:, 14]
a3 = a_out ** 3; Omas = Om / a3 / (Om / a3 + 1 - Om); xs = Omas - 1
dvir = (18 * np.pi ** 2 + 82 * xs - 39 * xs ** 2) / Omas
rv = lambda q: np.cbrt(3 * q * mp / (4 * np.pi * dvir * Om * RHO_CRIT))  # noqa
# groups in dump order: sort by parent, then n descending (the C order; ties by minid are irrelevant here)
o = np.lexsort((-n, par)); x, n, par, st, nm = x[o], n[o], par[o], st[o], nm[o]
starts = np.r_[0, np.where(np.diff(par) != 0)[0] + 1, len(par)]
def accept(racc, facc=1.0):
    acc = np.zeros(len(n), bool)
    for a, b in zip(starts[:-1], starts[1:]):
        r0 = facc * rv(nm[a])
        if racc > 0: r0 = min(r0, racc * rv(n[a]))
        kx, kr = [x[a]], [r0]
        for c in range(a + 1, b):
            if n[c] < 20: continue
            ok = True
            for xx, rr in zip(kx, kr):
                d = x[c] - xx; d -= L * np.round(d / L)
                if (d ** 2).sum() < rr * rr: ok = False; break
            if ok:
                acc[c] = True; kx.append(x[c]); kr.append(rv(n[c]))
    return acc
base = accept(0)
print('slot %d (output %d, a %.4f): replay racc 0: %d split hosts (dump: %d); mismatches %d' % (slot, snap, a_out, base.sum(), (st == 1).sum(), (base != (st == 1)).sum()))
names = cpaint.rockstar_names(pp)
R = otf_rock_diag.read_rock_all(rock, snap, names)
ok = R['m'] > 0
Rx, Rm, Rr, Rpid = R['x'][ok], R['m'][ok], R['rv'][ok] / 1000.0, R['pid'][ok]
tr = cKDTree(Rx, boxsize=L)
# for each core: its Rockstar counterpart (nearest Rockstar halo within 0.5 of its Rvir) and whether that is a host
def rock_of(ix):
    d, j = tr.query(x[ix], k=1)
    good = d < 0.5 * Rr[j]
    return j, good
for racc, facc in ((1.25, 1), (1.15, 1), (1.1, 1), (0, 0.95), (0, 0.9), (0, 0.85), (0, 0.8)):
    a = accept(racc, facc)
    new = a & ~base
    j, good = rock_of(np.where(new)[0])
    host = good & (Rpid[j] == -1)
    sub = good & (Rpid[j] != -1)
    lm = np.log10(Rm[j])
    print('racc %.2f facc %.2f: split hosts %d (+%d); new ones with a Rockstar halo within 0.5 Rvir: host %d, sub %d, none %d; '
          'new Rockstar hosts by log M 10-10.5/10.5-11/11-11.5/11.5+: %d/%d/%d/%d' % (
          racc, facc, a.sum(), new.sum(), host.sum(), sub.sum(), (~good).sum(),
          (host & (lm >= 10) & (lm < 10.5)).sum(), (host & (lm >= 10.5) & (lm < 11)).sum(),
          (host & (lm >= 11) & (lm < 11.5)).sum(), (host & (lm >= 11.5)).sum()))
