#!/usr/bin/env python3
"""Diagnostics for FastPM on-the-fly halos against the production chain: NFW concentrations and main branches.

  diag_branches_nfw.py --pp <post-process dir> --otf <halo_otf dir> --fpm <Rockstar dir on FastPM .pkc>
                       --pkd <Rockstar dir on pkdgrav3> --aout <outputs_a.txt> [--box 50] [--snaps 100,70,52]

NFW: hosts (pid = -1) of Rockstar on FastPM (fpm) and on pkdgrav3 (pkd) matched by position (< 0.5 Rvir) and Mvir
(ratio within 2), OTF groups matched to fpm hosts the same way. Per Mvir bin: median c = Rvir/rs (NFW fit, Rockstar
rs), c_K = Rvir/rs_klypin (from Vmax/Vvir), Vmax/Vvir, and the matched ratios.
Branches: consistent-trees main branch from the per-output catalogues (out_<s>.trees: the halo at s-1 with mmp = 1
whose descID is the halo at s) for the z = 0 fpm hosts matched to OTF groups; OTF branch from prog_haloID. Per
output: fraction of branches where the OTF progenitor is more than 0.5 Rvir from the consistent-trees one, median
M_OTF/M_ctrees, fraction missing; a_half by two definitions (first output at which M >= Mpeak/2 walking forward;
last output with M < Mpeak/2) for both, against Rockstar's halfmassscale column.
"""
import argparse
import os
import re
import sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--pp', required=True)
ap.add_argument('--otf', required=True)
ap.add_argument('--fpm', required=True)
ap.add_argument('--pkd', required=True)
ap.add_argument('--aout', required=True)
ap.add_argument('--box', type=float, default=50.0)
ap.add_argument('--snaps', default='100,70,52')
ap.add_argument('--out', default='diag')
a = ap.parse_args()
sys.path.insert(0, a.pp)
import halo_table_io as hti  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

L = a.box
aout = np.sort(np.loadtxt(a.aout))
src = open(os.path.join(a.pp, 'readers.py')).read()
names = list(eval(re.search(r'self\.halodatatype = (\{.*?\})\n', src, re.S).group(1),
                   {'int': int, 'float': float}).keys())
USE = ['ID', 'descID', 'pid', 'mmp', 'rvir', 'rs', 'rs_klypin', 'vmax', 'x', 'y', 'z', 'mvir', 'm200b',
       'halfmassscale', 'mpeak']
log = open(a.out + '.txt', 'w')
G = 4.30091e-9  # Mpc (km/s)^2 / Msun


def say(*x):
    s = ' '.join(str(v) for v in x)
    print(s, flush=True)
    log.write(s + '\n')


def trees(d, s):
    f = os.path.join(d, 'out_%d.trees' % s)
    return pd.read_csv(f, sep=r'\s+', comment='#', header=None, names=names, usecols=USE, engine='c')


def otf(s):
    f = os.path.join(a.otf, 'out_%d.fofso' % s)
    return hti.read_records(f) if os.path.exists(f) else None


def pos(t):
    return np.stack([np.asarray(t['x']), np.asarray(t['y']), np.asarray(t['z'])], 1).astype(float) % L


def match(p_from, m_from, r_from, p_to, m_to):
    """index into p_to of the nearest object, and whether it is within 0.5 r_from (Mpc/h) with mass ratio in (0.5, 2)"""
    dd, j = cKDTree(p_to, boxsize=L).query(p_from)
    r = m_to[j] / np.maximum(m_from, 1)
    return j, (m_from > 0) & (dd < 0.5 * r_from) & (r > 0.5) & (r < 2)


def vvir(m, r_kpc, sc):
    return np.sqrt(G * m / (r_kpc / 1000 * sc))   # physical radius: Rockstar rvir is comoving kpc/h


bins = ((1e10, 1e11), (1e11, 1e12), (1e12, 1e13), (1e13, 1e16))
q = lambda x: '%.2f [%.2f,%.2f]' % (np.median(x), np.percentile(x, 16), np.percentile(x, 84))  # noqa: E731

# ---------------- NFW
for s in [int(v) for v in a.snaps.split(',')]:
    sc = aout[s]
    o = otf(s)
    f = trees(a.fpm, s)
    k = trees(a.pkd, s)
    f = f[f['pid'] == -1].reset_index(drop=True)
    k = k[k['pid'] == -1].reset_index(drop=True)
    say('\n=== NFW, snap %d z = %.3f' % (s, 1 / sc - 1))
    # fpm -> pkd
    jk, okk = match(pos(f), f['mvir'].values, f['rvir'].values / 1000, pos(k), k['mvir'].values)
    # OTF -> fpm
    jo, oko = match(pos(o), o['Mvir'].astype(float), o['Rvir'].astype(float) / 1000, pos(f), f['mvir'].values)
    c_f, cK_f = f['rvir'].values / f['rs'].values, f['rvir'].values / f['rs_klypin'].values
    c_k, cK_k = k['rvir'].values / k['rs'].values, k['rvir'].values / k['rs_klypin'].values
    vr_f = f['vmax'].values / vvir(f['mvir'].values, f['rvir'].values, 1)
    vr_k = k['vmax'].values / vvir(k['mvir'].values, k['rvir'].values, 1)
    for lo, hi in bins:
        mk = (k['mvir'].values >= lo) & (k['mvir'].values < hi)
        mf = (f['mvir'].values >= lo) & (f['mvir'].values < hi)
        if mk.sum() < 5:
            continue
        say('  Mvir [%.0e,%.0e) all hosts: c_NFW pkd %s (n=%d) fpm %s (n=%d); c_Klypin pkd %s fpm %s' % (
            lo, hi, q(c_k[mk]), mk.sum(), q(c_f[mf]), mf.sum(), q(cK_k[mk]), q(cK_f[mf])))
        m = okk & mf
        if m.sum() >= 5:
            say('    matched fpm/pkd (n=%d): Mvir %s  c_NFW %s  c_Klypin %s  Vmax/Vvir %s  Vmax %s' % (
                m.sum(), q(f['mvir'].values[m] / k['mvir'].values[jk[m]]), q(c_f[m] / c_k[jk[m]]),
                q(cK_f[m] / cK_k[jk[m]]), q(vr_f[m] / vr_k[jk[m]]), q(f['vmax'].values[m] / k['vmax'].values[jk[m]])))
        mo = oko & (o['Mvir'] >= lo) & (o['Mvir'] < hi)
        if mo.sum() >= 5:
            c_o = o['Rvir'][mo].astype(float) / o['rs'][mo].astype(float)
            say('    matched OTF/fpm (n=%d): c_OTF(Klypin) / c_Klypin %s  / c_NFW %s' % (
                mo.sum(), q(c_o / cK_f[jo[mo]]), q(c_o / c_f[jo[mo]])))
    # concentration-mass relation table (for a correction): median c per log-mass bin, matched pairs
    lm = np.log10(k['mvir'].values[jk[okk]])
    cb = np.arange(10.0, 14.01, 0.25)
    say('  c(M) on matched pairs: log10 Mvir_pkd, n, median c_NFW pkd, fpm, ratio; c_Klypin pkd, fpm, ratio')
    for i in range(cb.size - 1):
        m = (lm >= cb[i]) & (lm < cb[i + 1])
        if m.sum() < 10:
            continue
        a1, b1 = c_k[jk[okk]][m], c_f[okk][m]
        a2, b2 = cK_k[jk[okk]][m], cK_f[okk][m]
        say('    %5.2f %6d  %6.2f %6.2f %5.3f   %6.2f %6.2f %5.3f' % (
            cb[i] + 0.125, m.sum(), np.median(a1), np.median(b1), np.median(b1 / a1), np.median(a2), np.median(b2),
            np.median(b2 / a2)))

# ---------------- branches
s0 = int(a.snaps.split(',')[0])
say('\n=== main branches from snap %d: OTF (prog_haloID) vs consistent-trees on the same particles (mmp)' % s0)
o0 = otf(s0)
f0 = trees(a.fpm, s0)
f0 = f0[f0['pid'] == -1].reset_index(drop=True)
jo, ok = match(pos(o0), o0['Mvir'].astype(float), o0['Rvir'].astype(float) / 1000, pos(f0), f0['mvir'].values)
sel = np.where(ok & (o0['Mvir'] > 1e10))[0]
nb = sel.size
say('  %d matched z = 0 hosts with Mvir > 1e10' % nb)
H_o = np.full((nb, s0 + 1), np.nan)
H_r = np.full((nb, s0 + 1), np.nan)
X_o = np.full((nb, s0 + 1, 3), np.nan)
X_r = np.full((nb, s0 + 1, 3), np.nan)
R_r = np.full((nb, s0 + 1), np.nan)
cur_o = sel.copy()
alive_o = np.ones(nb, bool)
dead_at = np.full(nb, -1)          # output at which the OTF branch ended
snap_o = np.full(nb, s0)            # output of the current OTF halo of each branch (links may skip outputs)
OC = {s0: o0}
rid = f0['ID'].values[jo[sel]]
alive_r = np.ones(nb, bool)
c_r = trees(a.fpm, s0)
for s in range(s0, -1, -1):
    # record
    if s not in OC:
        OC[s] = otf(s)
    at = alive_o & (snap_o == s)
    if at.any() and OC[s] is not None:
        H_o[at, s] = OC[s]['Mvir'][cur_o[at]]
        X_o[at, s] = pos(OC[s])[cur_o[at]]
    if alive_r.any():
        ix = pd.Index(c_r['ID'].values)
        rr = ix.get_indexer(rid)
        alive_r &= rr >= 0
        g = np.where(alive_r)[0]
        H_r[g, s] = c_r['mvir'].values[rr[g]]
        X_r[g, s] = pos(c_r)[rr[g]]
        R_r[g, s] = c_r['rvir'].values[rr[g]]
    if s == 0:
        break
    # step back
    if OC[s] is None:
        dead_at[alive_o & (snap_o == s)] = s
        alive_o &= snap_o != s
    elif at.any():
        prog = OC[s]['prog_haloID'][cur_o[at]].astype(np.int64)
        ps = np.where(prog >= 0, prog >> 32, -1)
        nx = np.full(prog.size, -1)
        for t in np.unique(ps[ps >= 0]):
            if t not in OC:
                OC[t] = otf(t)
            if OC[t] is None:
                continue
            m = ps == t
            nx[m] = pd.Index(OC[t]['haloID'].astype(np.int64)).get_indexer(prog[m])
        ia = np.where(at)[0]
        ok = (prog >= 0) & (nx >= 0)
        alive_o[ia[~ok]] = False
        dead_at[ia[~ok]] = s
        cur_o[ia[ok]] = nx[ok]
        snap_o[ia[ok]] = ps[ok]
    OC.pop(s + 3, None)
    p_r = trees(a.fpm, s - 1)
    mm = p_r[p_r['mmp'] == 1]
    dmap = pd.Series(mm['ID'].values, index=mm['descID'].values)
    dmap = dmap[~dmap.index.duplicated()]
    nxt = dmap.reindex(rid).values
    alive_r &= np.isfinite(nxt)
    rid = np.where(alive_r, np.nan_to_num(nxt, nan=-1), -1).astype(np.int64)
    c_r = p_r

M0 = H_o[:, s0]
say('  per output: n both alive, frac OTF progenitor > 0.5 Rvir from ctrees one, median M_OTF/M_ctrees, '
    'frac OTF branch ended while ctrees alive')
for s in list(range(s0, 0, -10)) + [5, 2]:
    both = np.isfinite(H_o[:, s]) & np.isfinite(H_r[:, s])
    onlyr = (dead_at > s) & np.isfinite(H_r[:, s])
    if both.sum() < 5:
        continue
    d = X_o[both, s] - X_r[both, s]
    d -= L * np.round(d / L)
    far = np.sqrt((d**2).sum(1)) > 0.5 * R_r[both, s] / 1000
    say('    snap %3d a = %.3f: n %6d  far %.3f  M ratio %.3f  OTF ended %.3f' % (
        s, aout[s], both.sum(), far.mean(), np.median(H_o[both, s] / H_r[both, s]),
        onlyr.sum() / max(1, np.isfinite(H_r[:, s]).sum())))


def ahalf(H, mode):
    out = np.full(H.shape[0], np.nan)
    mp = np.nanmax(H, axis=1)
    for i in range(H.shape[0]):
        y = H[i]
        k = np.where(np.isfinite(y))[0]
        if k.size < 2:
            continue
        if mode == 'first':
            up = k[y[k] >= 0.5 * mp[i]]
            b = up.min()
            if b == k.min():
                out[i] = aout[b]
                continue
            p = k[k < b].max()
        else:
            below = k[y[k] < 0.5 * mp[i]]
            if not below.size:
                out[i] = aout[k.min()]
                continue
            p = below.max()
            nn = k[k > p]
            if not nn.size:
                continue
            b = nn.min()
        y0, y1 = y[p], y[b]
        t = (0.5 * mp[i] - y0) / (y1 - y0) if y1 != y0 else 0
        out[i] = aout[p] + t * (aout[b] - aout[p])
    return out


hm = f0['halfmassscale'].values[jo[sel]]
say('  a_half: OTF first / last, ctrees-branch first / last, Rockstar halfmassscale column; corr(OTF last, column)')
ah = {nm + md: ahalf(H, md) for nm, H in (('o', H_o), ('r', H_r)) for md in ('first', 'last')}
for lo, hi in bins:
    m = (M0 >= lo) & (M0 < hi)
    if m.sum() < 5:
        continue
    g = m & np.isfinite(ah['olast']) & np.isfinite(hm)
    say('    Mvir [%.0e,%.0e) n=%5d: OTF %.3f / %.3f  ctrees %.3f / %.3f  column %.3f  corr(OTF first, column) %.3f '
        'corr(OTF last, column) %.3f' % (lo, hi, m.sum(), np.nanmedian(ah['ofirst'][m]), np.nanmedian(ah['olast'][m]),
                                          np.nanmedian(ah['rfirst'][m]), np.nanmedian(ah['rlast'][m]), np.nanmedian(hm[m]),
                                          np.corrcoef(ah['ofirst'][g], hm[g])[0, 1], np.corrcoef(ah['olast'][g], hm[g])[0, 1]))
# mass ratio along the branch versus scale, per bin
say('  median M_OTF / M_ctrees along the branch (both alive), per Mvir(z=0) bin, at a = ' +
    ' '.join('%.2f' % aout[s] for s in (20, 35, 50, 65, 80, 90, 100)))
for lo, hi in bins:
    m = (M0 >= lo) & (M0 < hi)
    row = []
    for s in (20, 35, 50, 65, 80, 90, 100):
        b = m & np.isfinite(H_o[:, s]) & np.isfinite(H_r[:, s])
        row.append('%.3f(%d)' % (np.median(H_o[b, s] / H_r[b, s]), b.sum()) if b.sum() > 5 else '  -  ')
    say('    [%.0e,%.0e): %s' % (lo, hi, ' '.join(row)))
np.savez(a.out + '_branches.npz', H_o=H_o, H_r=H_r, M0=M0, hm=hm, aout=aout)
log.close()
