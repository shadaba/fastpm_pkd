#!/usr/bin/env python3
"""Reverse match (notes sec:soexcl): each Rockstar host on FastPM particles (fpm512, masses abundance matched to
pkdgrav3) -> the in-run halo at its centre (within 0.5 of its Rvir, own mass closest, within 0.5 dex; host or not by
the rule at the calibrated radius). Per 0.5-dex bin: where Rockstar's hosts end up in the in-run catalogue, their b1
(Rockstar's, over pkdgrav3's bin mean), and for the hosts within 2 Rvir of a bigger Rockstar halo ('near') the mass
offset of their counterpart, log M_own - log M_Rockstar; then the near counterparts by split status and own
particles (Mfof). One output (default z = 0: output 100, run-local slot 9).
  rock_revmatch.py OTFDIR ROCKDIR PKDDIR PP [SNAP SLOT]"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
otf, rock, pkd, pp = sys.argv[1:5]
snap, i = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (100, 9)
sys.path.insert(0, pp)
import cam_mass, cam_twin, cpaint, step_test, otf_rock_diag  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

L = 50.0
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

H = cam_twin.read_fpm_all(otf, i)
F, dm, it, chg = step_test.fit_rule(H, P, 1.0)
_, h = step_test.rule_select(H, dm, 1.0)
lc = H['lm_own'] + np.interp(H['lm_own'], cpaint.MKNOTS, dm)
rc = H['r_own'] / 1000.0 * 10 ** ((lc - H['lm_own']) / 3)

# nearest more massive Rockstar halo (hosts and subs) in units of that halo's Rvir: is the host 'near' a bigger one
lra_all = np.log10(np.maximum(R['m'], 1.0))
drR = otf_rock_diag.nearest_bigger(R['x'], lra_all, R['rv'] / 1000.0, hR)

t = cKDTree(H['x'], boxsize=L)
n = len(lr)
cls = np.full(n, 3)            # 0 in-run host same bin, 1 in-run host other bin, 2 in-run non-host, 3 none
dlm = np.full(n, np.nan)
jbin = np.full(n, np.nan)
for k, nb in enumerate(t.query_ball_point(xr, 0.5 * rr)):
    if not nb:
        continue
    nb = np.asarray(nb)
    dd = np.abs(H['lm_own'][nb] - lr[k])
    j = nb[int(np.argmin(dd))]
    if abs(H['lm_own'][j] - lr[k]) >= 0.5:
        continue
    dlm[k] = H['lm_own'][j] - lr[k]
    jbin[k] = lc[j]
    if not h[j]:
        cls[k] = 2
    else:
        cls[k] = 0 if np.floor(2 * lc[j]) == np.floor(2 * lr_am[k]) else 1
print('%s: Rockstar hosts %d, in-run hosts %d' % (os.path.basename(os.path.dirname(otf.rstrip('/'))), n, h.sum()))
for lo in (10.0, 10.5, 11.0, 11.5):
    b = (lr_am >= lo) & (lr_am < lo + 0.5)
    bP = (P['lm'] >= lo) & (P['lm'] < lo + 0.5)
    mP = P['b1'][bP].mean()
    out = ['bin %.1f n %d b1 %.3f:' % (lo, b.sum(), np.nanmean(b1r[b]) / mP)]
    for c, nm in enumerate(('same', 'other', 'nonhost', 'none')):
        s = b & (cls == c)
        if s.sum() < 10:
            out.append('%s %.3f' % (nm, s.sum() / b.sum()))
            continue
        near = np.mean(drR[s] < 2)
        extra = ''
        if c == 1:
            extra = ' lower %.2f' % np.mean(np.floor(2 * jbin[s]) < np.floor(2 * lr_am[s]))
        out.append('%s %.3f b1 %.2f near %.2f dlm %+.3f%s' % (nm, s.sum() / b.sum(), np.nanmean(b1r[s]) / mP, near,
                                                           np.nanmedian(dlm[s]) if c < 3 else np.nan, extra))
    print('  ' + '; '.join(out))
    # the near ones (a bigger Rockstar halo within 2 of its Rvir): mass offset of their in-run counterpart
    s = b & (drR < 2) & (cls <= 2)
    f = b & (drR >= 3) & (cls <= 2)
    print('     Rockstar hosts near a bigger halo: %d (%.3f), b1 %.2f, counterpart dlm median %+.3f mean %+.3f; '
          'far: %d, dlm median %+.3f' % (s.sum(), s.sum() / b.sum(), np.nanmean(b1r[s]) / mP, np.nanmedian(dlm[s]),
                                         np.nanmean(dlm[s]), f.sum(), np.nanmedian(dlm[f])))

# the near Rockstar hosts' counterparts: split hosts or not, own particles, and the tail of large deficits
import halo_table_io as hti  # noqa: E402
o = hti.read_records(os.path.join(otf, 'out_%d.fofso' % i))
mo = np.asarray(o['Mvir'], np.float64)
rows = np.where(mo > 0)[0]
spl = ((np.asarray(o['flags']).astype(np.int64) >> 9) & 1)[rows]
mfof = np.asarray(o['Mfof'], np.float64)[rows]
jj = np.full(n, -1)
for k, nb in enumerate(t.query_ball_point(xr, 0.5 * rr)):
    if not nb:
        continue
    nb = np.asarray(nb)
    j = nb[int(np.argmin(np.abs(H['lm_own'][nb] - lr[k])))]
    if abs(H['lm_own'][j] - lr[k]) < 0.5:
        jj[k] = j
for lo in (10.0, 10.5, 11.0):
    b = (lr_am >= lo) & (lr_am < lo + 0.5) & (jj >= 0)
    for tag, s in (('near', b & (drR < 2)), ('near, dlm<-0.1', b & (drR < 2) & (dlm < -0.1)),
                   ('near, |dlm|<0.05', b & (drR < 2) & (np.abs(dlm) < 0.05)), ('far', b & (drR >= 3))):
        j = jj[s]
        print('  bin %.1f %-17s n %5d: split host %.2f; median log Mvir/Mfof %+.3f; log Mfof - log M_rock %+.3f; '
              'host %.2f' % (lo, tag, s.sum(), spl[j].mean(), np.median(np.log10(10 ** H['lm_own'][j] / mfof[j])),
                             np.median(np.log10(mfof[j]) - lr[s]), h[j].mean()))
