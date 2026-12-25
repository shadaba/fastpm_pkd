#!/usr/bin/env python3
"""Compare the on-the-fly halo tables of the pkdgrav3 port (pkdgrav-coarse, coarse/halo_otf.cxx) with FastPM's
halo_otf run on the same particles (src/otf-offline on raw dumps of the same run's snapshots).

Halo IDs depend on each code's FOF group order, so halos are matched by Nfof and centre (nearest centre with the
same Nfof, within --tol Mpc/h). IDs in prog_haloID, pid, upid and the .links rows are mapped through the matches of
their own output before comparing.

Usage: compare_otf_port.py <sahyadri post-process dir> <port dir> <fastpm dir> <boxsize> <first snap> <last snap>
       [--tol 1e-3] [--show 5]
"""
import argparse
import sys

import numpy as np
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument('pp')
ap.add_argument('port')
ap.add_argument('fpm')
ap.add_argument('L', type=float)
ap.add_argument('s0', type=int)
ap.add_argument('s1', type=int)
ap.add_argument('--tol', type=float, default=1e-3)
ap.add_argument('--show', type=int, default=5)
args = ap.parse_args()
sys.path.insert(0, args.pp)
import halo_table_io as hti  # noqa: E402

L = args.L
IDCOLS = ('haloID', 'prog_haloID', 'pid', 'upid')
maps = {}   # snap -> dict port haloID -> fastpm haloID
worst = {}  # column -> (max relative difference, snap, port haloID)
tot = dict(port=0, fpm=0, matched=0, id_bad=0, links_port=0, links_fpm=0, links_same=0)


def mapid(v, m):
    if v < 0:
        return v
    return m.get(int(v), -2)   # -2: halo of an output that was not matched


for s in range(args.s0, args.s1 + 1):
    A = hti.read_records('%s/out_%d.fofso' % (args.port, s))
    B = hti.read_records('%s/out_%d.fofso' % (args.fpm, s))
    tot['port'] += A.size
    tot['fpm'] += B.size
    m = {}
    if A.size and B.size:
        pa = np.stack([A['x'], A['y'], A['z']], 1).astype(np.float64) % L
        pb = np.stack([B['x'], B['y'], B['z']], 1).astype(np.float64) % L
        tb = cKDTree(pb, boxsize=L)
        k = min(8, B.size)
        dd, jj = tb.query(pa, k=k)
        dd, jj = dd.reshape(A.size, k), jj.reshape(A.size, k)
        used = set()
        for i in range(A.size):
            for d, j in zip(dd[i], jj[i]):
                if d > args.tol:
                    break
                if B['Nfof'][j] == A['Nfof'][i] and j not in used:
                    m[int(A['haloID'][i])] = int(B['haloID'][j])
                    used.add(j)
                    break
    maps[s] = m
    tot['matched'] += len(m)
    if len(m) < max(A.size, B.size):
        print('snap %d: %d port halos, %d FastPM halos, %d matched' % (s, A.size, B.size, len(m)))
    # columns of matched halos
    if m:
        ia = {int(h): i for i, h in enumerate(A['haloID'])}
        ib = {int(h): i for i, h in enumerate(B['haloID'])}
        ra = np.array([ia[h] for h in m])
        rb = np.array([ib[m[h]] for h in m])
        a, b = A[ra], B[rb]
        allm = {}
        for t in range(max(0, s - 3), s + 1):
            allm.update(maps.get(t, {}))
        for c in A.dtype.names:
            if c in IDCOLS:
                av = np.array([mapid(v, allm) for v in a[c]])
                bad = av != b[c]
                if c == 'haloID':
                    continue
                if bad.any():
                    tot['id_bad'] += int(bad.sum())
                    for i in np.nonzero(bad)[0][:args.show]:
                        print('snap %d: %s port %d (-> %d) FastPM %d, halo %d Nfof %d' %
                              (s, c, a[c][i], av[i], b[c][i], a['haloID'][i], a['Nfof'][i]))
                continue
            x, y = a[c].astype(np.float64), b[c].astype(np.float64)
            if c in ('x', 'y', 'z', 'x_cm', 'y_cm', 'z_cm'):
                diff = np.abs((x - y + L / 2) % L - L / 2) / L
            else:
                both_nan = np.isnan(x) & np.isnan(y)
                diff = np.where(both_nan, 0.0, np.abs(x - y) / np.maximum(np.abs(y), 1e-30))
                diff = np.where(np.isnan(diff), np.inf, diff)
            i = int(np.argmax(diff))
            if diff[i] > worst.get(c, (-1,))[0]:
                worst[c] = (float(diff[i]), s, int(a['haloID'][i]), float(x[i]), float(y[i]))
    # links
    try:
        la = hti.read_records('%s/out_%d.links' % (args.port, s))
    except (OSError, IOError):
        la = np.zeros(0, dtype=[('prog_haloID', '<i8'), ('desc_haloID', '<i8'), ('nshared', '<i8'), ('is_main_desc', '<i8')])
    try:
        lb = hti.read_records('%s/out_%d.links' % (args.fpm, s))
    except (OSError, IOError):
        lb = la[:0]
    allm = {}
    for t in range(max(0, s - 3), s + 1):
        allm.update(maps.get(t, {}))
    sa = set((mapid(r['prog_haloID'], allm), mapid(r['desc_haloID'], allm), int(r['nshared']), int(r['is_main_desc'])) for r in la)
    sb = set((int(r['prog_haloID']), int(r['desc_haloID']), int(r['nshared']), int(r['is_main_desc'])) for r in lb)
    tot['links_port'] += len(la)
    tot['links_fpm'] += len(lb)
    tot['links_same'] += len(sa & sb)
    if sa != sb:
        print('snap %d: links port %d FastPM %d, same %d; port only %s; FastPM only %s' %
              (s, len(la), len(lb), len(sa & sb), sorted(sa - sb)[:args.show], sorted(sb - sa)[:args.show]))

print('\ntotals over snaps %d..%d: %s' % (args.s0, args.s1, tot))
print('largest difference per column (relative; positions: fraction of the box), snap, port haloID, port, FastPM:')
for c in A.dtype.names:
    if c in worst:
        w = worst[c]
        print('  %-16s %.3g  snap %d halo %d  %.7g %.7g' % (c, w[0], w[1], w[2], w[3], w[4]))
