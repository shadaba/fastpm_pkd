#!/usr/bin/env python3
"""Convert one pkdgrav3 .pkc snapshot (all subsamples) to a FastPM-style bigfile snapshot, so that the same
tools (fastpm-fof, power spectra) run on both codes.

Frame: FastPM positions = pkdgrav3 positions - 0.5 L/N (pkdgrav3 puts lattice site i at (i + 0.5) L/N),
IDs converted from pkdgrav3 (ix + N (iy + N iz)) to FastPM (iz + N (iy + N ix)). Velocities are written in the
units of the template FastPM snapshot (the template's Header and 1/Velocity attributes are copied).

usage: pkc_to_bigfile.py <pkc prefix, e.g. compressed/snap.02126> <template FastPM snapshot dir> <out dir>
"""
import os, sys, shutil, struct
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/storage/shadab/pkdgrav3_io/pkdgrav3/tools/pkcreader')
from pkcreader import PkcSnapshot
from bigfile_np import write_block, read_attrs

prefix, tmpl, out = sys.argv[1:4]
s = PkcSnapshot(prefix)
d = s.read()
N = int(round(s.npart ** (1 / 3)))
L = s.Lbox
ids = d['ids'].astype(np.int64)
ix, iy, iz = ids % N, (ids // N) % N, ids // (N * N)
fid = iz + N * (iy + N * ix)
pos = (d['pos'] - 0.5 * L / N) % L
# FastPM velocity unit: read the template's Header (UsePeculiarVelocity -> km/s)
hdr_attrs = read_attrs(os.path.join(tmpl, 'Header'))
if hdr_attrs.get('UsePeculiarVelocity', '[ 0 ]').strip('[] ') not in ('1',):
    print('warning: template does not use peculiar velocity; velocities written in km/s anyway')
vel = d['vel']
if os.path.exists(out):
    shutil.rmtree(out)
shutil.copytree(os.path.join(tmpl, 'Header'), os.path.join(out, 'Header'))
for name, arr, dt in [('Position', pos, 'f4'), ('Velocity', vel, 'f4'), ('ID', fid, 'u8')]:
    src = os.path.join(tmpl, '1', name, 'attr-v2')
    lines = open(src).readlines() if os.path.exists(src) else None
    write_block(os.path.join(out, '1', name), arr.astype(dt), lines)
for f in ('attr-v2', 'header'):   # the '1' group itself is a bigfile block (fastpm-fof opens 1/header)
    src = os.path.join(tmpl, '1', f)
    if os.path.exists(src):
        shutil.copy(src, os.path.join(out, '1', f))


def set_f8_attrs(path, values):
    """Rewrite scalar <f8 attributes (hex payload and human-readable copy) in a bigfile attr-v2 file."""
    lines = open(path).readlines()
    for i, ln in enumerate(lines):
        name = ln.split(' ', 1)[0]
        if name in values:
            v = float(values[name])
            lines[i] = '%s <f8 1 %s #HUMANE [ %g ]\n' % (name, struct.pack('<d', v).hex().upper(), v)
    open(path, 'w').writelines(lines)


# the template is another output time: set this snapshot's scale factor
a = s.scale
set_f8_attrs(os.path.join(out, 'Header', 'attr-v2'), {'Time': a, 'ScalingFactor': a})
set_f8_attrs(os.path.join(out, '1', 'attr-v2'), {'a.x': a, 'a.v': a})
print('wrote %s: N = %d^3, L = %g, z = %.5f (pkc z = %.5f)' % (out, N, L, 1 / s.scale - 1, s.redshift))
