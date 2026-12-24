#!/usr/bin/env python3
"""Rockstar hosts (fpm512, z = 0) with no in-run counterpart in rock_revmatch's sense: what is at their centre?
  rock_none_class.py OTFDIR ROCKDIR PKDDIR PP TOOLS   (notes sec:rsym; the companion of rock_revmatch.py)
Classes, for each such host (bin by abundance-matched Rockstar mass), near (< 2 Rvir of a bigger Rockstar halo) or far:
  absorbed : an in-run halo within 0.5 Rvir_rock of its centre, >= 0.5 dex heavier (merged into a bigger halo)
  light    : in-run halos within 0.5 Rvir, all >= 0.5 dex lighter
  offset   : nothing within 0.5 Rvir; within 1.5 Rvir an in-run halo within 0.5 dex of its mass (found, off centre)
  offset-  : nothing within 0.5 Rvir; in-run halos within 1.5 Rvir, none within 0.5 dex of its mass
  absent   : nothing within 1.5 Rvir
For 'absorbed': the in-run halo's mass excess and the distance from its centre in its own radius. Last line per bin:
Rockstar's b1 ratio without the hosts that have no in-run halo of about their mass within 1.5 Rvir (all classes but
'offset'), against all of them."""
import os
import sys
import numpy as np
from scipy.spatial import cKDTree

otf, rock, pkd, pp, tools = sys.argv[1:6]
sys.path.insert(0, tools)
sys.path.insert(0, pp)
import cpaint, cam_twin, cam_mass, otf_rock_diag, step_test  # noqa: E402

L = 50.0
snap, i = 100, 9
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
drR = otf_rock_diag.nearest_bigger(R['x'], lra_all, R['rv'] / 1000.0, hR)

H = cam_twin.read_fpm_all(otf, i)
F, dm, it, chg = step_test.fit_rule(H, P, 1.0)
_, h = step_test.rule_select(H, dm, 1.0)
lo_ = H['lm_own']
ro = H['r_own'] / 1000.0
t = cKDTree(H['x'], boxsize=L)
n = len(lr)
print('%s: Rockstar hosts %d; in-run halos %d (hosts by the rule %d)' % (otf, n, len(lo_), h.sum()))

cls = np.full(n, -1)   # -1 matched; 0 absorbed, 1 light, 2 offset (found off centre), 3 absent, 4 offset-
dex = np.full(n, np.nan)
dist = np.full(n, np.nan)
for k in range(n):
    nb = t.query_ball_point(xr[k], 0.5 * rr[k])
    if nb:
        nb = np.asarray(nb)
        d = lo_[nb] - lr[k]
        if np.min(np.abs(d)) < 0.5:
            continue
        if np.any(d >= 0.5):
            cls[k] = 0
            j = nb[d >= 0.5][np.argmax(lo_[nb[d >= 0.5]])]
            dex[k] = lo_[j] - lr[k]
            dx = (xr[k] - H['x'][j] + L / 2) % L - L / 2
            dist[k] = np.sqrt((dx ** 2).sum()) / ro[j]
        else:
            cls[k] = 1
        continue
    nb = t.query_ball_point(xr[k], 1.5 * rr[k])
    if not nb:
        cls[k] = 3
    else:
        cls[k] = 2 if np.min(np.abs(lo_[np.asarray(nb)] - lr[k])) < 0.5 else 4

names_c = ('absorbed', 'light', 'offset', 'absent', 'offset-')
for lo in (10.0, 10.5, 11.0, 11.5):
    b = (lr_am >= lo) & (lr_am < lo + 0.5)
    mP = P['b1'][(P['lm'] >= lo) & (P['lm'] < lo + 0.5)].mean()
    nb_ = b.sum()
    print('bin %.1f: Rockstar hosts %d; unmatched %d (%.3f), b1 %.2f' % (lo, nb_, (b & (cls >= 0)).sum(),
          (b & (cls >= 0)).sum() / nb_, np.nanmean(b1r[b & (cls >= 0)]) / mP))
    for env, e in (('near', drR < 2), ('far', drR >= 2)):
        row = []
        for c, nm in enumerate(names_c):
            s = b & e & (cls == c)
            txt = '%s %.3f' % (nm, s.sum() / nb_)
            if s.sum() >= 10:
                txt += ' (b1 %.2f' % (np.nanmean(b1r[s]) / mP)
                if c == 0:
                    txt += ', +%.2f dex, d/R %.2f' % (np.median(dex[s]), np.median(dist[s]))
                txt += ')'
            row.append(txt)
        print('   %-4s %s' % (env, '; '.join(row)))
    miss = b & (cls >= 0) & (cls != 2)
    print('   Rockstar b1 ratio: all %.3f; without the hosts missing within 1.5 Rvir and 0.5 dex (%.3f of the bin) %.3f'
          % (np.nanmean(b1r[b]) / mP, miss.sum() / nb_, np.nanmean(b1r[b & ~miss]) / mP))
