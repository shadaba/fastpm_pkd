#!/usr/bin/env python3
"""Correct the NFW parameters of FastPM on-the-fly (halo_otf) halos towards pkdgrav3, using only in-run quantities.

  ccorr_otf.py --pp <post-process dir> --pkd <Rockstar+ctrees on pkdgrav3> --otf <halo_otf dir> --aout <outputs_a.txt>
               [--box 50] [--snaps 100,70,52,40] [--out ccorr_otf]

Every OTF halo with Mvir > 1e10 is matched to a pkdgrav3 host (pid = -1; nearest centre within 0.5 Rvir, Mvir ratio
within 2). Targets (pkdgrav3 host): log10 c_NFW = Rvir/rs, log10 c_K = Rvir/rs_klypin, log10 Vmax, log10 Mvir.
Predictors, all from the OTF catalogue: log Mvir (and its square), log(Vmax/Vvir), log c_K(OTF), log(Rvmax/Rvir),
log(M500c/M200c), log(M200c/Mvir), and, from the in-run main branch (prog_haloID), the half-mass scale (first output
where M >= Mpeak/2, as consistent-trees) and log(Mpeak/Mvir). Linear least squares, two-fold cross-validated rms
per mass bin, per snapshot and pooled over snapshots (adding log a terms). The pooled fit is written to
<out>_coef.txt. The corrected catalogue is then drawn as prediction + Gaussian residual (rms per mass bin) and its
median and scatter of log c compared with pkdgrav3 per bin.
"""
import argparse
import os
import re
import sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--pp', required=True)
ap.add_argument('--pkd', required=True)
ap.add_argument('--otf', required=True)
ap.add_argument('--aout', required=True)
ap.add_argument('--box', type=float, default=50.0)
ap.add_argument('--snaps', default='100,70,52,40')
ap.add_argument('--out', default='ccorr_otf')
a = ap.parse_args()
sys.path.insert(0, a.pp)
import halo_table_io as hti  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

L = a.box
G = 4.30091e-6          # kpc (km/s)^2 / Msun
aout = np.sort(np.loadtxt(a.aout))
src = open(os.path.join(a.pp, 'readers.py')).read()
names = list(eval(re.search(r'self\.halodatatype = (\{.*?\})\n', src, re.S).group(1),
                   {'int': int, 'float': float}).keys())
log = open(a.out + '.txt', 'w')
BINS = ((1e10, 1e11), (1e11, 1e12), (1e12, 1e17))


def say(*x):
    s = ' '.join(str(v) for v in x)
    print(s, flush=True)
    log.write(s + '\n')


snaps = [int(v) for v in a.snaps.split(',')]
cats = {}
for s in range(max(snaps), -1, -1):
    f = os.path.join(a.otf, 'out_%d.fofso' % s)
    if not os.path.exists(f):
        break
    cats[s] = hti.read_records(f)
idx = {s: pd.Series(np.arange(c.size), index=c['haloID'].astype(np.int64)) for s, c in cats.items()}


def branch(s0):
    """Mvir along the in-run main branch of every halo of output s0 (links may skip outputs)"""
    n = cats[s0].size
    hist = np.full((n, s0 + 1), np.nan)
    cs, ci = np.full(n, s0), np.arange(n)
    alive = np.ones(n, bool)
    while alive.any():
        for s in np.unique(cs[alive]):
            m = alive & (cs == s)
            hist[m, s] = cats[s]['Mvir'][ci[m]]
            p = cats[s]['prog_haloID'][ci[m]].astype(np.int64)
            ps = p >> 32
            nxt = np.full(m.sum(), -1)
            for t in np.unique(ps[p >= 0]):
                if t in idx:
                    q = (p >= 0) & (ps == t)
                    nxt[q] = idx[t].reindex(p[q]).fillna(-1).values.astype(int)
            w = np.where(m)[0]
            ok = nxt >= 0
            cs[w[ok]], ci[w[ok]] = ps[ok], nxt[ok]
            alive[w[~ok]] = False
    return hist


def half_scale(h, m0):
    out = np.full(h.shape[0], np.nan)
    for i in range(h.shape[0]):
        y = h[i]
        k = np.where(np.isfinite(y))[0]
        if k.size < 2 or not m0[i] > 0:
            continue
        b = k[y[k] >= 0.5 * m0[i]].min()
        if b == k.min():
            out[i] = aout[b]
            continue
        p = k[k < b].max()
        f = (0.5 * m0[i] - y[p]) / (y[b] - y[p]) if y[b] != y[p] else 0
        out[i] = aout[p] + f * (aout[b] - aout[p])
    return out


def L10(x):
    return np.log10(np.maximum(np.asarray(x, float), 1e-30))


def cv_res(X, y, k=2, seed=1):
    f = np.random.default_rng(seed).integers(0, k, y.size)
    res = np.empty_like(y)
    for i in range(k):
        w = np.linalg.lstsq(X[f != i], y[f != i], rcond=None)[0]
        res[f == i] = y[f == i] - X[f == i] @ w
    return res


rows = []
for s in snaps:
    sc = aout[s]
    o = cats[s]
    hist = branch(s)
    mpeak = np.nanmax(hist, axis=1)
    ah = half_scale(hist, mpeak)
    k = pd.read_csv(os.path.join(a.pkd, 'out_%d.trees' % s), sep=r'\s+', comment='#', header=None, names=names,
                    usecols=['pid', 'x', 'y', 'z', 'mvir', 'rvir', 'rs', 'rs_klypin', 'vmax'], engine='c')
    k = k[(k['pid'] == -1) & (k['rs'] > 0) & (k['rs_klypin'] > 0)].reset_index(drop=True)
    tree = cKDTree(np.stack([k['x'], k['y'], k['z']], 1) % L, boxsize=L)
    dd, j = tree.query(np.stack([o['x'], o['y'], o['z']], 1).astype(float) % L)
    mo = o['Mvir'].astype(float)
    r = k['mvir'].values[j] / np.maximum(mo, 1)
    ok = ((mo > 1e10) & (o['rs'] > 0) & (o['Vmax'] > 0) & (o['Rvmax'] > 0) & (o['M200c'] > 0) & (o['M500c'] > 0)
          & (dd < 0.5 * o['Rvir'] / 1000) & (r > 0.5) & (r < 2) & np.isfinite(ah))
    o, kk = o[ok], k.iloc[j[ok]]
    lM = L10(o['Mvir'])
    vv = np.sqrt(G * o['Mvir'].astype(float) / (o['Rvir'].astype(float) * sc))
    d = pd.DataFrame({
        'snap': s, 'la': np.log10(sc), 'Mo': o['Mvir'].astype(float),
        'logM': lM - 11, 'logM2': (lM - 11)**2,
        'vrat': L10(o['Vmax'] / vv), 'cK': L10(o['Rvir'] / o['rs']), 'rvm': L10(o['Rvmax'] / o['Rvir']),
        'm5': L10(o['M500c'] / o['M200c']), 'm2': L10(o['M200c'] / o['Mvir']),
        'ah': ah[ok] / sc, 'mp': L10(np.maximum(mpeak[ok] / o['Mvir'], 1)),
        'y_cN': L10(kk['rvir'].values / kk['rs'].values), 'y_cK': L10(kk['rvir'].values / kk['rs_klypin'].values),
        'y_V': L10(kk['vmax'].values), 'y_M': L10(kk['mvir'].values),
        'x_V': L10(o['Vmax']), 'x_M': lM,
    })
    rows.append(d)
D = pd.concat(rows, ignore_index=True)
for c in ('logM', 'vrat', 'cK', 'rvm', 'm5', 'm2', 'ah', 'mp'):
    D[c + '_la'] = D[c] * D['la']

SETS = [
    ('M', ['logM', 'logM2']),
    ('M+cK+vrat', ['logM', 'logM2', 'cK', 'vrat']),
    ('M+cK+vrat+profile', ['logM', 'logM2', 'cK', 'vrat', 'rvm', 'm5', 'm2']),
    ('M+profile+history', ['logM', 'logM2', 'cK', 'vrat', 'rvm', 'm5', 'm2', 'ah', 'mp']),
]
TGT = [('c_NFW', 'y_cN', None), ('c_K', 'y_cK', None), ('Vmax', 'y_V', 'x_V'), ('Mvir', 'y_M', 'x_M')]


def report(d, tag, extra=()):
    say('\n=== %s: %d matched OTF halos (Mvir_OTF > 1e10); cross-validated rms (dex): all | 1e10-1e11 | 1e11-1e12 | >1e12'
        % (tag, len(d)))
    out = {}
    for tn, yc, xc in TGT:
        y = d[yc].values
        say('  target log10 %s(pkd); its own scatter %.3f%s' % (
            tn, y.std(), '' if xc is None else ', uncorrected OTF rms %.3f, median offset %.3f' % (
                np.sqrt(np.mean((y - d[xc].values)**2)), np.median(y - d[xc].values))))
        for nm, cols in SETS:
            cols = cols + [c + '_la' for c in cols if c != 'logM2' and extra] + list(extra)
            X = np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])
            res = cv_res(X, y)
            row = ['%.3f' % np.sqrt(np.mean(res**2))]
            for lo, hi in BINS:
                m = (d['Mo'].values >= lo) & (d['Mo'].values < hi)
                row.append('%.3f(%d)' % (np.sqrt(np.mean(res[m]**2)), m.sum()) if m.sum() > 5 else '-')
            say('    %-22s %s' % (nm, '  '.join(row)))
            out[(tn, nm)] = (cols, np.linalg.lstsq(X, y, rcond=None)[0], res)
    return out


for s in snaps:
    report(D[D['snap'] == s].reset_index(drop=True), 'snap %d z = %.3f' % (s, 1 / aout[s] - 1))
fit = report(D, 'pooled over snaps %s (with log a terms)' % a.snaps, extra=('la',))

# coefficients of the pooled model and a test of the corrected catalogue (prediction + residual scatter)
with open(a.out + '_coef.txt', 'w') as cf:
    for (tn, nm), (cols, w, res) in fit.items():
        sig = []
        for lo, hi in BINS:
            m = (D['Mo'].values >= lo) & (D['Mo'].values < hi)
            sig.append(np.sqrt(np.mean(res[m]**2)))
        cf.write('%s | %s | %s | sigma %s\n' % (tn, nm, ' '.join('%s=%.6g' % (c, v) for c, v in zip(['1'] + cols, w)),
                                                ' '.join('%.4f' % v for v in sig)))
say('\n=== corrected catalogue (pooled model "M+profile+history", prediction + Gaussian residual): per snap and bin,')
say('    median and std of log10 c: pkdgrav3 | raw OTF | corrected')
rng = np.random.default_rng(7)
for tn, yc in (('c_NFW', 'y_cN'), ('c_K', 'y_cK')):
    cols, w, res = fit[(tn, 'M+profile+history')]
    X = np.column_stack([np.ones(len(D))] + [D[c].values for c in cols])
    pred = X @ w
    say('  %s' % tn)
    for s in snaps:
        row = []
        for lo, hi in BINS:
            m = (D['snap'].values == s) & (D['Mo'].values >= lo) & (D['Mo'].values < hi)
            if m.sum() < 6:
                continue
            sg = np.sqrt(np.mean(res[m]**2))
            cor = pred[m] + rng.normal(0, sg, m.sum())
            y, raw = D[yc].values[m], D['cK'].values[m]
            row.append('[%.0e,%.0e) %.2f/%.2f | %.2f/%.2f | %.2f/%.2f' % (
                lo, hi, np.median(y), y.std(), np.median(raw), raw.std(), np.median(cor), cor.std()))
        say('    snap %3d: %s' % (s, ' || '.join(row)))
log.close()
