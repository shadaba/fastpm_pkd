#!/usr/bin/env python3
"""Raw particle dumps of pkdgrav3 HDF5 snapshots for src/otf-offline (FastPM's halo finder on pkdgrav3 particles).

The snapshot must be written with bHDF5, bDoublePos and bDoubleVel (pkdgrav3 drops those flags for tipsy files) and
hold the potential (in the memory model with bHaloOTF, or bDoPotOutput). Output, little-endian: double a, int64 N,
then in particle order double x[N][3] (box units), double v[N][3] (dx/dt, code units), float pot[N] (code units).

Usage: pkd_h5_to_raw.py <out dir> <snapshot.h5> [<snapshot.h5> ...]   (writes <out dir>/<basename>.raw)
"""
import os
import sys

import h5py
import numpy as np

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for fn in sys.argv[2:]:
    with h5py.File(fn, 'r') as f:
        h = f['Header'].attrs
        if not h['Flag_DoublePrecision']:
            sys.exit('%s: not written with bDoublePos and bDoubleVel' % fn)
        g = f['PartType1']
        if g.attrs.get('iOrder', 0) != 0:
            sys.exit('%s: first particle order %d (a part of a snapshot?)' % (fn, g.attrs['iOrder']))
        x = np.ascontiguousarray(g['Coordinates'][:], dtype='<f8')
        v = np.ascontiguousarray(g['Velocities'][:], dtype='<f8')
        p = np.ascontiguousarray(g['Potential'][:], dtype='<f4')
        a = 1.0 / (1.0 + float(h['Redshift']))
    n = x.shape[0]
    if v.shape != (n, 3) or p.shape != (n,):
        sys.exit('%s: shapes %s %s %s' % (fn, x.shape, v.shape, p.shape))
    dst = os.path.join(out, os.path.basename(fn) + '.raw')
    with open(dst + '.part', 'wb') as w:
        np.array([a], '<f8').tofile(w)
        np.array([n], '<i8').tofile(w)
        x.tofile(w)
        v.tofile(w)
        p.tofile(w)
    os.replace(dst + '.part', dst)
    print('%s: a = %.6f, %d particles -> %s' % (fn, a, n, dst))
