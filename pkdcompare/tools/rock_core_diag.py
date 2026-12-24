#!/usr/bin/env python3
"""What the split did at the centre of each Rockstar host the in-run finder misses (fpm512, z = 0), from the core
dump of a run with halo_otf_dump_cores (notes sec:psplit; the classes are rock_none_class.py's).
  rock_core_diag.py OTFDIR ROCKDIR PKDDIR PP TOOLS CORES [SLOT [SAVE.npz]]
OTFDIR: the in-run catalogues the classes are taken from (out_<SLOT>.fofso); CORES: the directory holding
cores_<SLOT>.<rank>.txt of a run whose cores and acceptance are those of OTFDIR's (the outskirt options change neither).
For each unmatched host: the dumped cores (>= nmin particles) within 0.5 Rvir_rock of its centre, by decision:
  rejected : a core was found there and rejected, as lying within the acceptance radius of a kept core
  kept     : a main core or split host is there (the halo exists but is too light, or its centre moved)
  none     : no core of >= nmin particles there (too few particles at b = 0.1, or merged into a bigger core)
For the rejected ones: d / r_acc (the test it failed), and the distance to the bigger Rockstar neighbour in that
neighbour's Rvir (Rockstar calls it a host only if this is > 1). Then, for the main cores of groups with a split
candidate matched to a Rockstar halo, r_acc and Rvir of the main core's own particles against Rockstar's Rvir: which
split_racc makes the acceptance radius Rockstar's. SAVE: per Rockstar host its centre, Rvir, masses, b1, class, what is
at its centre, distance to the bigger neighbour, and that neighbour's centre and Rvir (for rock_none_particles.py)."""
import glob
import os
import sys
import numpy as np
from scipy.spatial import cKDTree

otf, rock, pkd, pp, tools, cdir = sys.argv[1:7]
slot = int(sys.argv[7]) if len(sys.argv) > 7 else 9
save = sys.argv[8] if len(sys.argv) > 8 else None
sys.path.insert(0, tools)
sys.path.insert(0, pp)
import cpaint, cam_twin, cam_mass, otf_rock_diag, step_test  # noqa: E402

L = 50.0
snap = 100   # sahyadri output of the slot: line slot + 1 of OTFDIR/outputs.txt when there is one
if os.path.exists(os.path.join(otf, 'outputs.txt')):
    snap = int(open(os.path.join(otf, 'outputs.txt')).read().split()[slot])
names = cpaint.rockstar_names(pp)
P = cam_twin.read_pkd(pkd, snap, names)
R = otf_rock_diag.read_rock_all(rock, snap, names)
hR = (R['pid'] == -1) & (R['rs'] > 0) & (R['m'] > 0)
lr = np.log10(R['m'][hR])
dmr = cam_mass.am(lr, P['lm'])
lr_am = lr + np.interp(lr, cpaint.MKNOTS, dmr)
b1r = R['b1'][hR]
xr = R['x'][hR]
rr = R['rv'][hR] / 1000.0
lra_all = np.log10(np.maximum(R['m'], 1.0))
rv_all = R['rv'] / 1000.0
drR = otf_rock_diag.nearest_bigger(R['x'], lra_all, rv_all, hR)

H = cam_twin.read_fpm_all(otf, slot)
lo_ = H['lm_own']
t = cKDTree(H['x'], boxsize=L)
n = len(lr)

# classes as rock_none_class.py: -1 matched; 0 absorbed, 1 light, 2 offset, 3 absent, 4 offset-
cls = np.full(n, -1)
for k in range(n):
    nb = t.query_ball_point(xr[k], 0.5 * rr[k])
    if nb:
        d = lo_[np.asarray(nb)] - lr[k]
        if np.min(np.abs(d)) < 0.5:
            continue
        cls[k] = 0 if np.any(d >= 0.5) else 1
        continue
    nb = t.query_ball_point(xr[k], 1.5 * rr[k])
    cls[k] = 3 if not nb else (2 if np.min(np.abs(lo_[np.asarray(nb)] - lr[k])) < 0.5 else 4)

# the core dump
files = sorted(glob.glob(os.path.join(cdir, 'cores_%d.*.txt' % slot)))
if not files:
    sys.exit('no cores_%d.*.txt in %s' % (slot, cdir))
a_out = float(open(files[0]).readline().split()[2].rstrip(';'))
C = np.concatenate([np.atleast_2d(np.loadtxt(f, ndmin=2)) for f in files if os.path.getsize(f) > 0])
cx, cn, cgn, cpar, cst = C[:, 0:3] % L, C[:, 7], C[:, 8], C[:, 9].astype(np.int64), C[:, 10].astype(int)
cu, crs, cracc, cnm = C[:, 11], C[:, 12].astype(int), C[:, 13], C[:, 14]
print('%s (output %d): Rockstar hosts %d; in-run halos %d; dump %s (a = %.4f, %d files): %d cores, %d main, %d split hosts, '
      '%d rejected' % (otf, snap, n, len(lo_), cdir, a_out, len(files), len(C), (cst == 0).sum(), (cst == 1).sum(),
                       (cst == 2).sum()))
tc = cKDTree(cx, boxsize=L)

# bigger Rockstar neighbour (any Rockstar halo, as nearest_bigger): index, and distance in its Rvir
big_i = np.full(n, -1)
big_q = np.full(n, np.inf)
tr = cKDTree(R['x'], boxsize=L)
for k in np.where((cls >= 0) & np.isfinite(drR))[0]:
    nb = np.asarray(tr.query_ball_point(xr[k], 3.5))   # 3 Rvir of the largest halos in the box
    nb = nb[(lra_all[nb] > lr[k]) & (rv_all[nb] > 0)]
    if not len(nb):
        continue
    dd = R['x'][nb] - xr[k]
    dd -= L * np.round(dd / L)
    q = np.sqrt((dd ** 2).sum(1)) / rv_all[nb]
    j = np.argmin(q)
    big_i[k], big_q[k] = nb[j], q[j]

# what is at each host's centre
what = np.full(n, -1)   # 0 rejected, 1 kept, 2 none
crow = np.full(n, -1)
for k in range(n):
    if cls[k] < 0:
        continue
    nb = tc.query_ball_point(xr[k], 0.5 * rr[k])
    if not nb:
        what[k] = 2
        continue
    nb = np.asarray(nb)
    rej = nb[cst[nb] == 2]
    if len(rej):
        what[k] = 0
        crow[k] = rej[np.argmax(cn[rej])]
    else:
        what[k] = 1
        crow[k] = nb[np.argmax(cn[nb])]

if save:
    bx = np.where(big_i[:, None] >= 0, R['x'][np.maximum(big_i, 0)], np.nan)
    br = np.where(big_i >= 0, rv_all[np.maximum(big_i, 0)], np.nan)
    np.savez(save, x=xr, rvir=rr, lm=lr, lm_am=lr_am, b1=b1r, cls=cls, what=what, drR=drR, big_q=big_q, big_x=bx,
             big_rvir=br, big_lm=np.where(big_i >= 0, lra_all[np.maximum(big_i, 0)], np.nan),
             core_n=np.where(crow >= 0, cn[np.maximum(crow, 0)], 0))
names_c = ('absorbed', 'light', 'offset', 'absent', 'offset-')
names_w = ('rejected', 'kept', 'none')
for lo in (10.0, 10.5, 11.0, 11.5):
    b = (lr_am >= lo) & (lr_am < lo + 0.5)
    nb_ = b.sum()
    print('bin %.1f: Rockstar hosts %d; unmatched %d (%.3f of the bin)' % (lo, nb_, (b & (cls >= 0)).sum(),
          (b & (cls >= 0)).sum() / nb_))
    for env, e in (('near', drR < 2), ('far', drR >= 2)):
        for c, nm in enumerate(names_c):
            s = b & e & (cls == c)
            if s.sum() < 5:
                continue
            parts = []
            for w, wn in enumerate(names_w):
                sw = s & (what == w)
                txt = '%s %.3f' % (wn, sw.sum() / nb_)
                if w == 0 and sw.sum() >= 5:
                    j = crow[sw]
                    txt += (' (d/r_acc %.2f [%.2f-%.2f], by a split host %.2f, core n %d, Rockstar d/Rvir_big %.2f '
                            '[%.2f-%.2f])' % (np.median(cu[j]), np.percentile(cu[j], 25), np.percentile(cu[j], 75),
                                              crs[j].mean(), np.median(cn[j]), np.median(big_q[sw]),
                                              np.percentile(big_q[sw], 25), np.percentile(big_q[sw], 75)))
                parts.append(txt)
            print('   %-4s %-8s %.3f: %s' % (env, nm, s.sum() / nb_, '; '.join(parts)))
    miss = b & (cls >= 0) & (cls != 2)
    print('   missing outright (all classes but offset) %.3f: rejected %.3f, kept %.3f, none %.3f' % (
        miss.sum() / nb_, (miss & (what == 0)).sum() / nb_, (miss & (what == 1)).sum() / nb_,
        (miss & (what == 2)).sum() / nb_))

# acceptance radius of main cores against Rockstar's Rvir of the halo at the main core: the nearest Rockstar halo
# (host or sub) within 0.3 of its Rvir; groups with a split candidate only (they are the ones in the dump)
m0 = np.where(cst == 0)[0]
rcore = cracc[m0]   # the acceptance radius used
Om = 0.3137721
RHO_CRIT = 2.77519737e11   # (Msun/h) / (Mpc/h)^3, as halo_otf.c and Rockstar
mp = Om * RHO_CRIT * L ** 3 / 512 ** 3
a3 = a_out ** 3
Omas = Om / a3 / (Om / a3 + 1 - Om)
xs = Omas - 1
dvir_m = (18 * np.pi ** 2 + 82 * xs - 39 * xs ** 2) / Omas
rvir_n = lambda nn: np.cbrt(3 * nn * mp / (4 * np.pi * dvir_m * Om * RHO_CRIT))  # noqa: E731
rv_core = rvir_n(cn[m0])
rv_nmain = rvir_n(cnm[m0])
dist, idx = tr.query(cx[m0], k=1)
ok = (dist < 0.3 * rv_all[idx]) & (rv_all[idx] > 0)
lm_rock = lra_all[idx]
print('main cores of groups with a split candidate: %d, matched to a Rockstar halo within 0.3 Rvir: %d' % (
    len(m0), ok.sum()))
print('  log Mrock   N   r_acc/Rvir_rock [25-75%]   Rvir(core)/Rvir_rock [25-75%]   Rvir(nmain)/Rvir_rock   '
      'core/nmain')
for lo in (10.5, 11.0, 11.5, 12.0, 12.5, 13.0):
    s = ok & (lm_rock >= lo) & (lm_rock < lo + 0.5)
    if s.sum() < 5:
        continue
    q1 = rcore[s] / rv_all[idx[s]]
    q2 = rv_core[s] / rv_all[idx[s]]
    q3 = rv_nmain[s] / rv_all[idx[s]]
    print('  %.1f-%.1f %6d   %.3f [%.3f-%.3f]   %.3f [%.3f-%.3f]   %.3f   %.3f' % (
        lo, lo + 0.5, s.sum(), np.median(q1), np.percentile(q1, 25), np.percentile(q1, 75), np.median(q2),
        np.percentile(q2, 25), np.percentile(q2, 75), np.median(q3), np.median(cn[m0][s] / cnm[m0][s])))
