#!/usr/bin/env python3
"""FastPM on-the-fly halos (halo_otf) against the production chain (Rockstar -> consistent-trees -> vahc).

  compare_otf.py --pp <post-process dir> --otf <halo_otf dir> --rs NAME=<HALO_DIR> [--rs ...]
                 --aout <outputs_a.txt> [--snaps 100,85,70,52] [--out prefix]

For each snapshot: mass functions (OTF FOF groups vs Rockstar hosts, pid = -1; M200b and Mvir), and for every
Rockstar catalogue the hosts matched to OTF groups (nearest host centre within 0.5 R200b of the OTF centre, mass
ratio within 2): median and scatter of M200b, Mvir, Vmax ratios, and of the value-added columns (.vahc, .vpot)
of matched pairs. At the last snapshot: main-branch histories from the OTF links (prog_haloID) against
consistent-trees: Mpeak and the half-mass scale (as consistent-trees: the scale at which the main branch reaches
Mpeak / 2), per mass bin. Writes <out>.txt and <out>_*.png.
"""
import argparse
import os
import re
import sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--pp', required=True)
ap.add_argument('--otf', required=True)
ap.add_argument('--rs', action='append', default=[])
ap.add_argument('--aout', required=True)
ap.add_argument('--snaps', default='100,85,70,52')
ap.add_argument('--box', type=float, default=50.0)
ap.add_argument('--out', default='cmp_otf')
a = ap.parse_args()
sys.path.insert(0, a.pp)
import halo_table_io as hti  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

L = a.box
aout = np.sort(np.loadtxt(a.aout))
snaps = [int(s) for s in a.snaps.split(',')]
src = open(os.path.join(a.pp, 'readers.py')).read()
names = list(eval(re.search(r'self\.halodatatype = (\{.*?\})\n', src, re.S).group(1),
                   {'int': int, 'float': float}).keys())
log = open(a.out + '.txt', 'w')


def say(*x):
    s = ' '.join(str(v) for v in x)
    print(s)
    log.write(s + '\n')


def read_trees(d, s):
    import pandas as pd
    f = os.path.join(d, 'out_%d.trees' % s)
    t = pd.read_csv(f, sep=r'\s+', comment='#', header=None, names=names, engine='c')
    return t


def otf(s, kind='fofso'):
    f = os.path.join(a.otf, 'out_%d.%s' % (s, kind))
    return hti.read_records(f) if os.path.exists(f) else None


def rs_va(d, s, kind):
    f = os.path.join(d, 'out_%d.%s' % (s, kind))
    return hti.read_records(f) if os.path.exists(f) else None


rs = dict(x.split('=', 1) for x in a.rs)
mbins = np.logspace(10, 15, 21)
mc = np.sqrt(mbins[1:] * mbins[:-1])
V = L**3
figs = {}
for s in snaps:
    z = 1 / aout[s] - 1
    o = otf(s)
    say('\n=== snap %d  z = %.3f : OTF %d FOF groups' % (s, z, o.size))
    hmf = {'OTF': {k: np.histogram(o[k], mbins)[0] for k in ('M200b', 'Mvir')}}
    cat = {}
    for nm, d in rs.items():
        t = read_trees(d, s)
        cat[nm] = t
        host = t[t['pid'] == -1]
        hmf[nm] = {'M200b': np.histogram(host['m200b'], mbins)[0], 'Mvir': np.histogram(host['mvir'], mbins)[0]}
        say('  %s: %d halos, %d hosts' % (nm, len(t), len(host)))
    for k in ('M200b', 'Mvir'):
        say('  mass function %s: log10 M, n(OTF), then ratio n(Rockstar)/n(OTF)' % k)
        for i in range(mc.size):
            n0 = hmf['OTF'][k][i]
            if n0 == 0 and all(hmf[nm][k.lower() if False else k][i] == 0 for nm in rs):
                continue
            say('    %5.2f %7d  ' % (np.log10(mc[i]), n0) + '  '.join(
                '%s %.3f' % (nm, hmf[nm][k][i] / n0 if n0 else np.nan) for nm in rs))
    figs[s] = (hmf, z)
    # matched pairs
    cen = np.stack([o['x'], o['y'], o['z']], 1).astype(float) % L
    ov = otf(s, 'vahc')
    op = otf(s, 'vpot')
    for nm, t in cat.items():
        host = t[t['pid'] == -1]
        hp = np.stack([host['x'], host['y'], host['z']], 1) % L
        tr = cKDTree(hp, boxsize=L)
        dd, j = tr.query(cen)
        ok = (o['M200b'] > 0) & (dd < 0.5 * o['R200b'] / 1000)
        r = host['m200b'].values[j] / np.maximum(o['M200b'], 1)
        ok &= (r > 0.5) & (r < 2)
        say('  matched to %s hosts: %d of %d OTF groups with M200b > 0' % (nm, ok.sum(), (o['M200b'] > 0).sum()))
        for lo, hi in ((1e10, 1e11), (1e11, 1e12), (1e12, 1e13), (1e13, 1e16)):
            m = ok & (o['M200b'] >= lo) & (o['M200b'] < hi)
            if m.sum() < 5:
                continue
            row = []
            for ko, kr in (('M200b', 'm200b'), ('Mvir', 'mvir'), ('Vmax', 'vmax')):
                q = host[kr].values[j[m]] / np.maximum(o[ko][m], 1e-30)
                row.append('%s %.3f+-%.3f' % (ko, np.median(q), 0.5 * (np.percentile(q, 84) - np.percentile(q, 16))))
            dpos = dd[m] / (o['R200b'][m] / 1000)
            say('    M200b [%.0e, %.0e): n=%5d  Rockstar/OTF  %s  |dx|/R200b median %.3f' % (lo, hi, m.sum(), '  '.join(row), np.median(dpos)))
        va = rs_va(rs[nm], s, 'vahc')
        if ov is not None and va is not None and len(va) == len(t):
            hidx = np.where(t['pid'].values == -1)[0][j]
            for c in ('lam1_R2Mpch', 'lam3_R2Mpch', 'lam1_R2R200b', 'lam1_R8R200b', 'lamH1_R3Mpch', 'b1'):
                m = ok & np.isfinite(ov[c]) & (ov[c] != 0) & (o['M200b'] > 1e11)
                x, y = ov[c][m].astype(float), va[c][hidx[m]].astype(float)
                g = np.isfinite(y) & (y != 0)
                if g.sum() > 5:
                    say('    vahc %-14s n=%5d  corr %.4f  median(Rockstar-OTF) %+.4f  rms diff / rms %.3f' % (
                        c, g.sum(), np.corrcoef(x[g], y[g])[0, 1], np.median(y[g] - x[g]),
                        np.sqrt(np.mean((y[g] - x[g])**2)) / np.sqrt(np.mean(y[g]**2))))
        vp = rs_va(rs[nm], s, 'vpot')
        if op is not None and vp is not None and len(vp) == len(t):
            hidx = np.where(t['pid'].values == -1)[0][j]
            for c in ('phi_R200b', 'phi_Rvir', 'phi_R2Mpch', 'phi_R5Mpch'):
                m = ok & np.isfinite(op[c]) & (o['M200b'] > 1e11)
                x, y = op[c][m].astype(float), vp[c][hidx[m]].astype(float)
                g = np.isfinite(y)
                if g.sum() > 5:
                    say('    vpot %-14s n=%5d  corr %.4f  median ratio %.4f' % (c, g.sum(), np.corrcoef(x[g], y[g])[0, 1],
                                                                             np.median(y[g] / x[g])))

# ---- main-branch histories at the last snapshot
s0 = max(snaps)
say('\n=== main branches from snap %d' % s0)
cats = {}
for s in range(s0, -1, -1):
    c = otf(s)
    if c is None:
        break
    cats[s] = c
o0 = cats[s0]
idx = {s: {int(h): i for i, h in enumerate(c['haloID'])} for s, c in cats.items()}
nh = o0.size
hist = np.full((nh, s0 + 1), np.nan)
cur = np.arange(nh)
alive = np.ones(nh, bool)
for s in range(s0, min(cats) - 1, -1):
    c = cats[s]
    hist[alive, s] = c['Mvir'][cur[alive]]
    if s == min(cats):
        break
    nxt = np.full(nh, -1)
    pid = c['prog_haloID'][cur]
    for i in np.where(alive)[0]:
        p = int(pid[i])
        k = idx[s - 1].get(p, -1) if p >= 0 else -1
        nxt[i] = k
    alive &= nxt >= 0
    cur = np.where(alive, nxt, 0)
M0 = o0['Mvir']
mpeak_otf = np.nanmax(hist, axis=1)


def half_scale(h, m0):
    """first scale (interpolated in a) at which the main branch reaches m0 / 2, walking back from the end"""
    out = np.full(h.shape[0], np.nan)
    for i in range(h.shape[0]):
        y = h[i]
        k = np.where(np.isfinite(y))[0]
        if k.size < 2 or not m0[i] > 0:
            continue
        below = k[y[k] < 0.5 * m0[i]]
        if not below.size:
            continue
        b = below.max()
        if b + 1 > k.max():
            continue
        y0, y1 = y[b], y[b + 1]
        f = (0.5 * m0[i] - y0) / (y1 - y0) if y1 != y0 else 0
        out[i] = aout[b] + f * (aout[b + 1] - aout[b])
    return out


ah_otf = half_scale(hist, mpeak_otf)   # consistent-trees Halfmass_Scale: main progenitor reaches Mpeak / 2
cen = np.stack([o0['x'], o0['y'], o0['z']], 1).astype(float) % L
for nm, d in rs.items():
    t = read_trees(d, s0)
    host = t[t['pid'] == -1]
    hp = np.stack([host['x'], host['y'], host['z']], 1) % L
    dd, j = cKDTree(hp, boxsize=L).query(cen)
    r = host['mvir'].values[j] / np.maximum(M0, 1)
    ok = (M0 > 0) & (dd < 0.5 * o0['Rvir'] / 1000) & (r > 0.5) & (r < 2)
    say('  vs %s: %d matched hosts' % (nm, ok.sum()))
    for lo, hi in ((1e10, 1e11), (1e11, 1e12), (1e12, 1e13), (1e13, 1e16)):
        m = ok & (M0 >= lo) & (M0 < hi) & np.isfinite(ah_otf)
        if m.sum() < 5:
            continue
        ah_rs = host['halfmassscale'].values[j[m]]
        mp_rs = host['mpeak'].values[j[m]]
        say('    Mvir [%.0e, %.0e): n=%5d  a_half OTF %.3f+-%.3f  Rockstar %.3f+-%.3f  corr %.3f | Mpeak/Mvir OTF %.3f Rockstar %.3f' % (
            lo, hi, m.sum(), np.median(ah_otf[m]), np.std(ah_otf[m]), np.median(ah_rs), np.std(ah_rs),
            np.corrcoef(ah_otf[m], ah_rs)[0, 1], np.median(mpeak_otf[m] / M0[m]), np.median(mp_rs / host['mvir'].values[j[m]])))
nlink = np.isfinite(hist).sum(axis=1)
say('  OTF main-branch length (outputs) for Mvir > 1e12: median %d of %d' % (np.median(nlink[M0 > 1e12]), s0 + 1))

# ---- figure: mass function ratios
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(snaps), figsize=(4 * len(snaps), 3.4), sharey=True)
    axs = np.atleast_1d(axs)
    colors = ['#2a6fdb', '#d9822b', '#3a9d5d', '#b3474f']
    for ax, s in zip(axs, snaps):
        hmf, z = figs[s]
        for ci, nm in enumerate(rs):
            for k, ls in (('M200b', '-'), ('Mvir', '--')):
                n0 = hmf['OTF'][k].astype(float)
                g = n0 > 10
                ax.plot(mc[g], hmf[nm][k][g] / n0[g], ls, color=colors[ci % 4], lw=2, label='%s %s' % (nm, k))
        ax.axhline(1, color='0.6', lw=1)
        ax.set_xscale('log')
        ax.set_ylim(0.5, 1.5)
        ax.set_title('z = %.2f' % z)
        ax.set_xlabel('M [Msun/h]')
    axs[0].set_ylabel('n(Rockstar hosts) / n(OTF FOF+SO)')
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(a.out + '_hmf.png', dpi=130)
except Exception as e:  # noqa: BLE001
    say('figure failed: %s' % e)
log.close()
