"""Pencils of a 512^3 / 50 Mpc/h snapshot as one of 16 ranks (a 4 x 4 grid in x, y) would hold them, for fofbench.c:
the most populated pencil and the one of median count, float32 x, y, z in [0, L).
  pencils.py <bigfile snapshot dir> <outdir>"""
import sys, os
import numpy as np
snap, out = sys.argv[1], sys.argv[2]
L = 50.0
x = np.fromfile(os.path.join(snap, '1', 'Position', '000000'), dtype='<f4').reshape(-1, 3)
x = np.mod(x, L).astype(np.float32)
x[x >= L] = 0
g = 4
ix = np.minimum((x[:, 0] / (L / g)).astype(int), g - 1)
iy = np.minimum((x[:, 1] / (L / g)).astype(int), g - 1)
cell = ix * g + iy
cnt = np.bincount(cell, minlength=g * g)
order = np.argsort(cnt)
print('particles per pencil: min %d median %d max %d mean %.0f' % (cnt.min(), np.median(cnt), cnt.max(), cnt.mean()))
for name, c in (('max', order[-1]), ('med', order[g * g // 2])):
    sel = x[cell == c]
    sel.tofile(os.path.join(out, 'pencil_%s.f32' % name))
    print('pencil %s: cell %d, %d particles' % (name, c, len(sel)))
