#!/usr/bin/env python3
"""Particle count per FastPM pencil domain, measured on a pkdgrav3 .pkc snapshot.

FastPM decomposes particles by the real-space region of the PM mesh: a px x py
process grid in x and y, full length in z.  For each layout this reports
max/mean of the particles a rank owns, and of owned + ghost particles (ghosts:
cells [start-2, end+3) of the grad4 support, the single-field force), which
is what np_alloc_factor has to cover.

usage: pencil_imbalance.py <pkc prefix> <subsample e.g. s01> <Nmesh> [layouts px:py,...]
"""
import sys, time, numpy as np
sys.path.insert(0, '/storage/shadab/pkdgrav3_io/pkdgrav3/tools/pkcreader')
from pkcreader import PkcSnapshot

prefix, sub, Nm = sys.argv[1], sys.argv[2], int(sys.argv[3])
layouts = [tuple(map(int, s.split(':'))) for s in (sys.argv[4] if len(sys.argv) > 4 else
           '16:12,12:16,12:8,8:8,8:6,8:4,6:4,4:4,4:2').split(',')]
GB, GA = 2, 3     # ghost cells below / above (support 6)

t0 = time.time()
s = PkcSnapshot(prefix)
H = np.zeros((Nm, Nm), np.int64)
n = 0
for x, v, ids in s.iter_blocks(subsamples=[float(sub.lstrip('s'))], units='box'):
    ix = np.floor((x[:, 0] + 0.5) * Nm).astype(np.int64) % Nm
    iy = np.floor((x[:, 1] + 0.5) * Nm).astype(np.int64) % Nm
    H += np.bincount(ix * Nm + iy, minlength=Nm * Nm).reshape(Nm, Nm)
    n += len(ix)
print(f'# {prefix} {sub}: {n} particles, z = {s.redshift:.4f}, mesh {Nm}, read {time.time()-t0:.0f} s')
# 2-D periodic prefix sums for box counts
def boxsum(H, x0, x1, y0, y1):
    Nm = H.shape[0]
    xs = np.arange(x0, x1) % Nm; ys = np.arange(y0, y1) % Nm
    return H[np.ix_(xs, ys)].sum()
print('# layout ranks  dx_Mpc/h dy_Mpc/h  own_max own_min own_std  (own+ghost)_max  ghost_mean_frac')
L = s.Lbox
for px, py in layouts:
    if Nm % px or Nm % py:
        continue
    cx, cy = Nm // px, Nm // py
    mean = n / (px * py)
    own = np.array([[boxsum(H, i*cx, (i+1)*cx, j*cy, (j+1)*cy) for j in range(py)] for i in range(px)]) / mean
    ext = np.array([[boxsum(H, i*cx-GB, (i+1)*cx+GA, j*cy-GB, (j+1)*cy+GA) for j in range(py)] for i in range(px)]) / mean
    print(f'{px:2d}x{py:<2d} {px*py:5d}  {L/px:7.2f} {L/py:7.2f}   {own.max():.3f} {own.min():.3f} {own.std():.3f}   {ext.max():.3f}   {(ext-own).mean():.3f}')
