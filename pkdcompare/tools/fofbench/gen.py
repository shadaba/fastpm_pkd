"""Synthetic particle sets for the FOF kernel benchmark (float32 x,y,z in Mpc/h, inside a 200 Mpc/h periodic box).
A: a cored NFW cluster of 1.3e7 particles (M200b ~ 1e15 Msun/h at the 2048^3 run's particle mass), 300 smaller halos,
   uniform background at the run's mean density, in a 10 Mpc/h cube.
B: z~12-like: uniform at mean density in a 20 Mpc/h cube with 2000 compact clumps of 30-200 particles."""
import numpy as np, sys
rng = np.random.default_rng(12345)
nbar = (2048 / 200.0) ** 3          # particles per (Mpc/h)^3
def nfw_cored(n, r200, c, rc, rmax_fac=1.5):
    rs = r200 / c
    r = np.linspace(0, rmax_fac * r200, 200001)
    xe = np.sqrt(r ** 2 + rc ** 2) / rs
    rho = 1 / (xe * (1 + xe) ** 2)
    m = np.concatenate([[0], np.cumsum(0.5 * (rho[1:] * r[1:] ** 2 + rho[:-1] * r[:-1] ** 2) * np.diff(r))])
    m /= m[-1]
    rr = np.interp(rng.random(n), m, r)
    v = rng.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
    return rr[:, None] * v
def write(name, x):
    x = np.asarray(x, dtype=np.float32)
    x.tofile(name)
    print(name, x.shape[0], 'particles', 'extent', x.min(0), x.max(0))
which = sys.argv[1] if len(sys.argv) > 1 else 'AB'
if 'A' in which:
    L = 10.0; o = 95.0
    parts = [o + L * rng.random((int(nbar * L ** 3), 3))]
    parts.append(o + L / 2 + nfw_cored(13_000_000, 2.43, 5.0, 0.05))
    # smaller halos: N from 1e3 to 1e5 (dN/dlnN ~ N^-1), c = 8, same core, random centres away from the cluster
    for k in range(300):
        n = int(10 ** rng.uniform(3, 5))
        r200 = 2.43 * (n / 13e6) ** (1 / 3)
        ctr = o + 1 + (L - 2) * rng.random(3)
        parts.append(ctr + nfw_cored(n, r200, 8.0, 0.05))
    x = np.concatenate(parts)
    x = x[np.all((x >= o) & (x < o + L), axis=1)]
    write('setA.f32', x)
if 'B' in which:
    L = 20.0; o = 90.0
    parts = [o + L * rng.random((int(nbar * L ** 3), 3))]
    for k in range(2000):
        n = int(rng.integers(30, 200))
        ctr = o + 0.5 + (L - 1) * rng.random(3)
        parts.append(ctr + rng.normal(scale=0.012, size=(n, 3)))
    x = np.concatenate(parts)
    x = x[np.all((x >= o) & (x < o + L), axis=1)]
    write('setB.f32', x)
