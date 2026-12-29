"""Correctness sets for fastpm_kd_fof (float32 x,y,z): periodic wrap, duplicates, pairs at exactly ll, tiny sets."""
import numpy as np
rng = np.random.default_rng(7)
def cl(n, ctr, s): return ctr + rng.normal(scale=s, size=(n, 3))
# W: box 20, uniform at the run's mean density x8, clusters centred on corners, faces and edges (wrapping), wrapped into [0, 20)
L = 20.0
parts = [L * rng.random((int(8 * 1073.7 * L ** 3 / 8), 3))]
for ctr in ([0, 0, 0], [20, 10, 0], [10, 0, 20], [19.99, 0.01, 5], [5, 5, 5], [0, 10, 10]):
    parts.append(cl(300000, np.array(ctr, float), 0.15)); parts.append(cl(50000, np.array(ctr, float), 0.03))
x = np.concatenate(parts) % L
x[x >= L] = 0
# duplicates: 5000 copies of existing particles, 2000 exact copies of one point
x = np.concatenate([x, x[rng.integers(0, len(x), 5000)], np.repeat(x[:1], 2000, axis=0)])
x.astype(np.float32).tofile('setW.f32'); print('setW', len(x))
# E: pairs at exactly ll (in float32 along an axis) and chains of them, plus noise
ll = np.float32(0.2 * 200.0 / 2048)
base = (10 * rng.random((20000, 3))).astype(np.float32) + np.float32(50)
e = []
for k in range(20000):
    p = base[k].copy(); q = p.copy(); q[k % 3] = np.float32(p[k % 3] + ll); e += [p, q]
x = np.concatenate([np.array(e, np.float32), (50 + 10 * rng.random((200000, 3))).astype(np.float32)])
x.tofile('setE.f32'); print('setE', len(x))
# tiny sets
for n in (0, 1, 2, 7, 9, 100):
    (50 + 0.05 * rng.random((n, 3))).astype(np.float32).tofile('setT%d.f32' % n)
