#!/usr/bin/env python3
"""Check FastPM halo_otf catalogues of one output against independent computations on the same particles
(the .pkc snapshot written in the same run, with the potential):

  1. spheres: Np_* and phi_* of .vpot against brute-force counts around the catalogue centres (scipy cKDTree);
  2. spherical overdensity: M200b, Mvir, M200c, M500c against the exact radius where the enclosed density falls
     to the threshold (sorted particle distances), and Vmax;
  3. centres: distance of each centre to the nearest particle (it must be a particle);
  4. links: shared counts never exceed the halo sizes, one main descendant per progenitor;
  5. .vahc / .tens / .vpot against the production code (sahyadri vahc_fast.streamed_fields + FastAddValue)
     run on the same .pkc with the catalogue's positions and masses.

Usage: validate_otf.py <post-process dir> <pkcreader dir> <halo dir> <pkc prefix> <snap> <grid> <kmax>
(SAHYADRI_LIBDIR must hold cic_update.so / vpot_sums.so built for this machine)
"""
import sys
import os
import numpy as np
from scipy.spatial import cKDTree

pp, pkr, hdir, prefix, snap, G, kmax = sys.argv[1:8]
snap, G, kmax = int(snap), int(G), float(kmax)
sys.path[:0] = [pp, pkr]
import halo_table_io as hti  # noqa: E402
from pkcreader import PkcSnapshot  # noqa: E402

RHO_CRIT = 2.77519737e11
GN = 4.30091727e-9
pkc = PkcSnapshot(prefix)
L, N, Om, a = pkc.Lbox, round(pkc.npart ** (1 / 3.)), pkc.Om, pkc.scale
fields = ("pos", "vel", "ids") + (("pot",) if pkc.has_potential else ())
d = pkc.read(fields=fields, dtype=np.float64)
X = d["pos"] % L
mp = Om * RHO_CRIT * L**3 / pkc.npart
fof = hti.read_records('%s/out_%d.fofso' % (hdir, snap))
nh = fof.size
print('snap %d: z = %.3f, %d particles, %d halos, potential %s' % (snap, 1 / a - 1, X.shape[0], nh, pkc.has_potential))

tree = cKDTree(X, boxsize=L)
cen = np.stack([fof['x'], fof['y'], fof['z']], axis=1).astype(np.float64) % L


def rel(a_, b_):
    m = np.isfinite(a_) & np.isfinite(b_) & (np.abs(b_) > 0)
    r = np.abs(a_[m] / b_[m] - 1)
    return '%d finite; median %.2e, 99%% %.2e, max %.2e' % (m.sum(), np.median(r), np.percentile(r, 99), r.max()) if m.any() else 'none'


# 3. centres
dn, _ = tree.query(cen)
print('centre to nearest particle: median %.2e, max %.2e Mpc/h (pkc position quantum ~ %.1e)' % (np.median(dn), dn.max(), 1.95e-3))

# 2. SO against the sorted distances
x = 1 / a**3 * Om / (Om / a**3 + 1 - Om) - 1
Oma = Om / a**3 / (Om / a**3 + 1 - Om)
xx = Oma - 1
rhom = Om * RHO_CRIT
thr = {'M200b': 200 * rhom, 'Mvir': (18 * np.pi**2 + 82 * xx - 39 * xx**2) / Oma * rhom,
       'M200c': 200 * rhom / Oma, 'M500c': 500 * rhom / Oma}
ex = {k: np.zeros(nh) for k in thr}
vmax = np.zeros(nh)
for i in range(nh):
    R = 3 * fof['R200b'][i] / 1000 + 0.05
    idx = tree.query_ball_point(cen[i], R)
    dx = X[idx] - cen[i]
    dx -= L * np.round(dx / L)
    r = np.sort(np.sqrt((dx**2).sum(1)))
    n = np.arange(1, r.size + 1)
    dens = n * mp / (4 / 3. * np.pi * np.maximum(r, 1e-12)**3)
    for k, t in thr.items():
        j = np.where((dens >= t) & (n >= 2))[0]
        ex[k][i] = n[j[-1]] * mp if j.size else 0   # Rockstar convention: particles inside the crossing radius
    rv = fof['Rvir'][i] / 1000
    m = (r <= rv) & (r > 0)
    vmax[i] = np.sqrt(GN * n[m] * mp / (a * r[m])).max() if m.any() else 0
for k in thr:
    res_ = ex[k] >= 20 * mp
    print('%-6s OTF vs exact sphere: all %s | >= 20 particles: %s' % (k, rel(fof[k].astype(float), ex[k]),
                                                                   rel(fof[k][res_].astype(float), ex[k][res_])))
print('flagged (SO radius at the search radius): %s' % np.bincount(fof['flags'].astype(int) & 15, minlength=16).nonzero()[0].tolist())
print('Vmax   OTF vs exact: %s' % rel(fof['Vmax'].astype(float), vmax))
big = fof['Nfof'] >= 100
print('  (Nfof >= 100: M200b %s)' % rel(fof['M200b'][big].astype(float), ex['M200b'][big]))

# 4. links
try:
    lk = hti.read_records('%s/out_%d.links' % (hdir, snap))
    if lk.size:
        desc = lk['desc_haloID'] & 0xffffffff
        tot = np.bincount(desc, weights=lk['nshared'], minlength=nh)
        print('links: %d rows; shared particles per descendant <= Nfof: %s; main descendants per progenitor: %s'
              % (lk.size, bool(np.all(tot <= fof['Nfof'])),
                 set(np.bincount(np.unique(lk['prog_haloID'], return_inverse=True)[1], weights=lk['is_main_desc']).astype(int))))
        has = fof['prog_haloID'] >= 0
        print('halos with a main progenitor: %d of %d (Nfof >= 100: %d of %d)' % (has.sum(), nh, (has & big).sum(), big.sum()))
except FileNotFoundError:
    print('links: none at this output')

# 1. spheres + 5. production value-added code
from correlations import PowerSpectrum  # noqa: E402
import readers  # noqa: E402
import vahc_fast  # noqa: E402


def fake_init(self, sim_stem='x', real=1, snap=0, logfile=None, verbose=False, read_header=True):
    self.sim_stem, self.real, self.snap, self.logfile, self.verbose = sim_stem, real, snap, logfile, verbose
    self.Om, self.Lbox, self.npart, self.mpart = Om, L, pkc.npart, mp
    self.halo_path = './'
    self.scale_strings = ['R2R200b', 'R4R200b', 'R6R200b', 'R8R200b', 'R2Mpch', 'R3Mpch', 'R5Mpch']
    self.NENCL_2R200B, self.MHALO_MAX = 0.2, 3e15
    self.vadtypelist = [('ID', 'i8')] + [('lam%d_%s' % (e, s), 'f') for s in self.scale_strings for e in (1, 2, 3)] \
        + [('lamH%d_%s' % (e, s), 'f') for s in self.scale_strings[-2:] for e in (1, 2, 3)] + [('b1', 'f')]


readers.HaloReader.__init__ = fake_init
halos = np.zeros(nh, dtype=[('ID', 'i8'), ('m200b', 'f8'), ('rs', 'f8'), ('rvir', 'f8')])
halos['ID'] = fof['haloID']
halos['m200b'], halos['rs'], halos['rvir'] = fof['M200b'], fof['rs'], fof['Rvir']
ps = PowerSpectrum(grid=G, Lbox=L, verbose=False)
density, npos, vpot = vahc_fast.streamed_fields(pkc, ps, 4, halos=halos, hpos=cen, Om=Om)
av = vahc_fast.FastAddValue(density, threads=4, vpot=vpot, grid=G, kmax=kmax, massdef='m200b', ps=ps,
                            hpos=cen, halos=halos, verbose=False)
want = ['vahc', 'tens'] + (['vpot'] if vpot is not None else [])
res = av.compute(want=want)
print('production mmin %.6g, allowed %d of %d' % (av.mmin, (halos['m200b'] > av.mmin).sum(), nh))
for kind in want:
    mine = hti.read_records('%s/out_%d.%s' % (hdir, snap, kind))
    ref = res[kind]
    worst = []
    for c in ref.dtype.names[1:]:
        a_, b_ = mine[c].astype(float), ref[c].astype(float)
        scale = np.nanmax(np.abs(b_)) if np.isfinite(b_).any() else 1
        both = np.isfinite(a_) & np.isfinite(b_)
        nanmis = int((np.isfinite(a_) != np.isfinite(b_)).sum())
        err = np.nanmax(np.abs(a_[both] - b_[both])) / (scale + 1e-30) if both.any() else 0
        worst.append((err, c, nanmis))
        if os.environ.get('VALIDATE_DETAIL') and both.any():
            d = np.abs(a_ - b_) / (np.nanstd(b_[both]) + 1e-30)
            d[~both] = 0
            j = np.argsort(d)[-3:][::-1]
            print('  %s %s: |diff|/rms median %.1e 99%% %.1e 99.9%% %.1e; worst halos (Nfof, M200b, R200b, OTF, prod): %s' % (
                kind, c, np.median(d[both]), np.percentile(d[both], 99), np.percentile(d[both], 99.9),
                '; '.join('%d %.3g %.3g %.4g %.4g' % (fof['Nfof'][k] if 'Nfof' in fof.dtype.names else -1,
                          fof['M200b'][k], fof['R200b'][k], a_[k], b_[k]) for k in j)))
    worst.sort(reverse=True)
    print('%s: %d columns; max |OTF - production| / max|production| per column, worst 5: %s' % (
        kind, len(worst), ', '.join('%s %.1e%s' % (c, e, (' (nan mismatch %d)' % m) if m else '') for e, c, m in worst[:5])))
if vpot is not None:
    mine = hti.read_records('%s/out_%d.vpot' % (hdir, snap))
    for nm, _ in vahc_fast.SPHERES:
        same = np.mean(mine['Np_' + nm] == vpot['n_sph'][:, list(dict(vahc_fast.SPHERES)).index(nm)])
        print('sphere %-8s Np identical for %.4f of halos; phi %s' % (
            nm, same, rel(mine['phi_' + nm].astype(float), vpot['phi_sph'][:, list(dict(vahc_fast.SPHERES)).index(nm)])))
