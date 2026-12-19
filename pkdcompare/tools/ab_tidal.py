#!/usr/bin/env python3
"""NFW correction of FastPM on-the-fly halos with tidal-anisotropy predictors, and concentration-dependent clustering.

  ab_tidal.py --pp <post-process dir> --aout <outputs_a.txt> [--box 50] [--snaps 100,70,52,40] [--ab-snaps 100,52]
              --train OTF,VAHC,PKD [--test OTF,VAHC,PKD] [--out ab_tidal]

A set is OTF = halo_otf directory (out_<s>.fofso and links), VAHC = directory of the in-run out_<s>.vahc of the
same FOF catalogue (rows keyed by haloID), PKD = Rockstar + consistent-trees + vahc directory of the matched
pkdgrav3 run.

Tidal anisotropy (Paranjape, Hahn & Sheth 2018; Ramakrishnan et al. 2019): with the tidal-tensor eigenvalues
lam1..3 of the production .vahc at Gaussian scale R_G = n R200b / sqrt(5) (columns lam*_R<n>R200b; their trace is
the smoothed delta), alpha = sqrt(q^2) / (1 + delta), q^2 = ((l1-l2)^2 + (l2-l3)^2 + (l3-l1)^2) / 2; n = 4 is
the scale of those papers.

1. Correction. OTF halos (Mvir > 1e10) matched to pkdgrav3 hosts; targets log10 c_NFW, c_K, Vmax, Mvir of the
   host; predictor sets as ccorr_otf.py ("base" = mass, profile, in-run history) plus alpha and delta from the
   in-run vahc, and, as a bound, alpha of the pkdgrav3 host. Pooled over --snaps with log a terms; cross-validated
   rms on the training set, and out-of-sample rms on the test set when given.
2. Clustering by concentration. Per output in --ab-snaps and Mvir bin: halos split into quartiles of c; bias of a
   quartile = mean of the per-halo b1 (vahc: halo-matter cross power over matter power at k < kmax). Compared:
   pkdgrav3 hosts (their c, Mvir, b1), raw OTF (c_K, Mvir, b1 of FastPM), corrected OTF (predicted Mvir and
   c_NFW + Gaussian residual, without and with the tidal predictors). Bootstrap errors.
"""
import argparse
import os
import re
import sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--pp', required=True)
ap.add_argument('--aout', required=True)
ap.add_argument('--box', type=float, default=50.0)
ap.add_argument('--snaps', default='100,70,52,40')
ap.add_argument('--ab-snaps', default='100,52')
ap.add_argument('--train', required=True)
ap.add_argument('--test')
ap.add_argument('--out', default='ab_tidal')
a = ap.parse_args()
sys.path.insert(0, a.pp)
import halo_table_io as hti  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

L = a.box
G = 4.30091e-6
aout = np.sort(np.loadtxt(a.aout))
src = open(os.path.join(a.pp, 'readers.py')).read()
names = list(eval(re.search(r'self\.halodatatype = (\{.*?\})\n', src, re.S).group(1),
                   {'int': int, 'float': float}).keys())
SNAPS = [int(v) for v in a.snaps.split(',')]
ABS = [int(v) for v in a.ab_snaps.split(',')]
log = open(a.out + '.txt', 'w')
BINS = ((1e10, 1e11), (1e11, 1e12), (1e12, 1e17))
ABBINS = ((10**10.5, 1e11), (1e11, 10**11.5), (10**11.5, 1e12), (1e12, 1e13))
rng = np.random.default_rng(11)


def say(*x):
    s = ' '.join(str(v) for v in x)
    print(s, flush=True)
    log.write(s + '\n')


def L10(x):
    return np.log10(np.maximum(np.asarray(x, float), 1e-30))


def tidal(v, n):
    l1, l2, l3 = (np.asarray(v['lam%d_R%dR200b' % (i, n)], float) for i in (1, 2, 3))
    d = l1 + l2 + l3
    q = np.sqrt(0.5 * ((l1 - l2)**2 + (l2 - l3)**2 + (l3 - l1)**2))
    al = np.where(1 + d > 0, q / np.maximum(1 + d, 1e-30), np.nan)
    return al, d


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


PCOLS = ['logM', 'logM2', 'alpha2', 'alpha4', 'alpha8', 'delta2', 'delta4', 'delta8', 'dpar']


def load_set(spec, tag):
    otf, vdir, pkd = spec.split(',')
    cats = {}
    for s in range(max(SNAPS + ABS), -1, -1):
        f = os.path.join(otf, 'out_%d.fofso' % s)
        if not os.path.exists(f):
            break
        cats[s] = hti.read_records(f)
    idx = {s: pd.Series(np.arange(c.size), index=c['haloID'].astype(np.int64)) for s, c in cats.items()}

    def branch(s0):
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

    O, K = [], []
    for s in sorted(set(SNAPS + ABS), reverse=True):
        sc = aout[s]
        o = cats[s]
        hist = branch(s)
        mpeak = np.nanmax(hist, axis=1)
        ah = half_scale(hist, mpeak)
        v = pd.DataFrame(hti.read_records(os.path.join(vdir, 'out_%d.vahc' % s))).set_index('haloID')
        v = v.reindex(o['haloID'].astype(np.int64))
        mo = o['Mvir'].astype(float)
        vv = np.sqrt(G * mo / (np.maximum(o['Rvir'].astype(float), 1e-9) * sc))
        d = pd.DataFrame({
            'snap': s, 'la': np.log10(sc), 'Mo': mo, 'x': o['x'], 'y': o['y'], 'z': o['z'], 'Rvir': o['Rvir'],
            'logM': L10(mo) - 11, 'logM2': (L10(mo) - 11)**2,
            'vrat': L10(o['Vmax'] / vv), 'cK': L10(o['Rvir'] / np.maximum(o['rs'], 1e-9)),
            'rvm': L10(o['Rvmax'] / np.maximum(o['Rvir'], 1e-9)),
            'm5': L10(o['M500c'] / np.maximum(o['M200c'], 1)), 'm2': L10(o['M200c'] / np.maximum(mo, 1)),
            'ah': np.where(np.isfinite(ah), ah / sc, 1.0), 'mp': L10(np.maximum(np.nan_to_num(mpeak) / np.maximum(mo, 1), 1)),
            'b1': v['b1'].values, 'x_V': L10(o['Vmax']), 'x_M': L10(mo)})
        # split host (flags bit 9) and the distance to the nearest more massive OTF halo in units of its Rvir
        # (log10, capped at 10 Rvir): a split host sits at its parent's edge, an isolated halo far from any
        d['sp'] = ((o['flags'].astype(np.int64) >> 9) & 1).astype(float)
        # Rockstar host rule written by halo_otf (pid = -1 for hosts); older catalogues: nan
        d['host'] = (o['pid'] < 0).astype(float) if 'pid' in o.dtype.names else np.nan
        pos = np.stack([o['x'], o['y'], o['z']], 1).astype(float) % L
        nb = min(33, len(mo))
        dn, jn = cKDTree(pos, boxsize=L).query(pos, k=nb)
        rn = o['Rvir'].astype(float)[jn] / 1000
        q = np.where(mo[jn] > mo[:, None], dn / np.maximum(rn, 1e-6), np.inf)
        d['dpar'] = np.log10(np.clip(q.min(1), 0.05, 10.0))
        for n in (2, 4, 8):
            al, dl = tidal(v, n)
            d['alpha%d' % n] = L10(al)
            d['delta%d' % n] = np.log10(np.maximum(1 + dl, 1e-3))
        good = ((mo > 1e10) & (o['rs'] > 0) & (o['Vmax'] > 0) & (o['Rvmax'] > 0) & (o['M200c'] > 0) & (o['M500c'] > 0)
                & np.isfinite(d['alpha4'].values) & np.isfinite(d['b1'].values))
        d = d[good].reset_index(drop=True)
        k = pd.read_csv(os.path.join(pkd, 'out_%d.trees' % s), sep=r'\s+', comment='#', header=None, names=names,
                        usecols=['ID', 'pid', 'x', 'y', 'z', 'mvir', 'rvir', 'rs', 'rs_klypin', 'vmax'], engine='c')
        k = k[(k['pid'] == -1) & (k['rs'] > 0) & (k['rs_klypin'] > 0)].reset_index(drop=True)
        kv = pd.DataFrame(hti.read_records(os.path.join(pkd, 'out_%d.vahc' % s))).set_index('haloID').reindex(k['ID'].values)
        for n in (2, 4, 8):
            al, dl = tidal(kv, n)
            k['alpha%d' % n] = L10(al)
            k['delta%d' % n] = np.log10(np.maximum(1 + dl, 1e-3))
        k['b1'] = kv['b1'].values
        k['logM'] = L10(k['mvir']) - 11
        k['logM2'] = k['logM']**2
        kp = np.stack([k['x'], k['y'], k['z']], 1) % L
        km, kr = k['mvir'].values, k['rvir'].values / 1000
        dn, jn = cKDTree(kp, boxsize=L).query(kp, k=min(33, len(k)))
        q = np.where(km[jn] > km[:, None], dn / np.maximum(kr[jn], 1e-6), np.inf)
        k['dpar'] = np.log10(np.clip(q.min(1), 0.05, 10.0))
        k['y_cN'] = L10(k['rvir'] / k['rs'])
        k['y_cK'] = L10(k['rvir'] / k['rs_klypin'])
        k['snap'] = s
        tree = cKDTree(np.stack([k['x'], k['y'], k['z']], 1) % L, boxsize=L)
        dd, j = tree.query(np.stack([d['x'], d['y'], d['z']], 1).astype(float) % L)
        r = k['mvir'].values[j] / d['Mo'].values
        d['matched'] = (dd < 0.5 * d['Rvir'].values / 1000) & (r > 0.5) & (r < 2)
        hit = np.zeros(len(k), bool)
        hit[j[d['matched'].values]] = True
        k['hit'] = hit
        for c, kc in (('y_cN', 'y_cN'), ('y_cK', 'y_cK'), ('alpha_pkd', 'alpha4'), ('b1_pkd', 'b1')):
            d[c] = k[kc].values[j]
        d['y_V'] = L10(k['vmax'].values[j])
        d['y_M'] = L10(k['mvir'].values[j])
        O.append(d)
        K.append(k[(k['mvir'] > 1e10) & np.isfinite(k['b1'])][['snap', 'mvir', 'y_cN', 'y_cK', 'b1', 'hit'] + PCOLS])
        say('%s snap %d: %d OTF halos (Mvir > 1e10, vahc ok), %d matched; %d pkdgrav3 hosts > 1e10; pkd vahc rows found %.3f'
            % (tag, s, len(d), d['matched'].sum(), len(K[-1]), np.isfinite(kv['b1'].values).mean()))
    O = pd.concat(O, ignore_index=True)
    for c in SPX:   # split-host interactions: a separate linear model for split hosts
        O['sp_' + c] = O['sp'] * O[c]
        O['sp_' + c + '_la'] = O['sp_' + c] * O['la']
    for c in ('logM', 'vrat', 'cK', 'rvm', 'm5', 'm2', 'ah', 'mp', 'alpha2', 'alpha4', 'alpha8', 'delta2', 'delta4',
              'delta8', 'alpha_pkd', 'b1', 'sp', 'dpar'):
        O[c + '_la'] = O[c] * O['la']
    return O, pd.concat(K, ignore_index=True)


ENV = ['alpha2', 'alpha4', 'alpha8', 'delta2', 'delta4', 'delta8', 'b1']
BASE = ['logM', 'logM2', 'cK', 'vrat', 'rvm', 'm5', 'm2', 'ah', 'mp']
SPX = ['logM', 'cK', 'vrat', 'rvm', 'm5', 'm2', 'ah', 'mp', 'dpar', 'alpha4', 'delta4', 'b1']
SETS = [
    ('M', ['logM', 'logM2']),
    ('base (M+profile+history)', BASE),
    ('base+alpha4', BASE + ['alpha4']),
    ('base+alpha4+delta4', BASE + ['alpha4', 'delta4']),
    ('base+alpha,delta (2,4,8 R200b)', BASE + ['alpha2', 'alpha4', 'alpha8', 'delta2', 'delta4', 'delta8']),
    ('base+env (alpha,delta 2,4,8 + b1)', BASE + ENV),
    ('base+env+split (split flag, d to parent)', BASE + ENV + ['sp', 'dpar']),
    ('base+env+split x (own model for split hosts)', BASE + ENV + ['sp', 'dpar'] + ['sp_' + c for c in SPX]),
    ('M+alpha4+delta4', ['logM', 'logM2', 'alpha4', 'delta4']),
    ('base+alpha4(pkd) [bound]', BASE + ['alpha_pkd']),
]
TGT = [('c_NFW', 'y_cN'), ('c_K', 'y_cK'), ('Vmax', 'y_V'), ('Mvir', 'y_M')]


def design(d, cols):
    cols = cols + [c + '_la' for c in cols if c != 'logM2'] + ['la']
    return np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])


def binrms(res, M):
    out = ['%.3f' % np.sqrt(np.mean(res**2))]
    for lo, hi in BINS:
        m = (M >= lo) & (M < hi)
        out.append('%.3f' % np.sqrt(np.mean(res[m]**2)) if m.sum() > 5 else '-')
    return ' '.join(out)


def cv_res(X, y, k=2, seed=1):
    f = np.random.default_rng(seed).integers(0, k, y.size)
    res = np.empty_like(y)
    for i in range(k):
        w = np.linalg.lstsq(X[f != i], y[f != i], rcond=None)[0]
        res[f == i] = y[f == i] - X[f == i] @ w
    return res


Otr, Ktr = load_set(a.train, 'train')
Ote, Kte = load_set(a.test, 'test') if a.test else (None, None)
Mtr = Otr[Otr['matched'] & Otr['snap'].isin(SNAPS)].reset_index(drop=True)
Mte = Ote[Ote['matched'] & Ote['snap'].isin(SNAPS)].reset_index(drop=True) if a.test else None

say('\n=== tidal anisotropy alpha (R_G = 4 R200b / sqrt 5) of matched halos: OTF (FastPM field) vs pkdgrav3 host')
for s in SNAPS:
    m = Mtr['snap'] == s
    say('  snap %3d: corr(log alpha) %.3f, median log alpha OTF %.3f pkd %.3f; corr with log c_NFW(pkd): alpha_OTF %.3f '
        'alpha_pkd %.3f; at fixed mass (residual of a cubic in log M): %.3f %.3f' % (
            s, np.corrcoef(Mtr['alpha4'][m], Mtr['alpha_pkd'][m])[0, 1], Mtr['alpha4'][m].median(),
            Mtr['alpha_pkd'][m].median(), np.corrcoef(Mtr['alpha4'][m], Mtr['y_cN'][m])[0, 1],
            np.corrcoef(Mtr['alpha_pkd'][m], Mtr['y_cN'][m])[0, 1],
            *[np.corrcoef(Mtr[c][m] - np.polyval(np.polyfit(Mtr['logM'][m], Mtr[c][m], 3), Mtr['logM'][m]),
                          Mtr['y_cN'][m] - np.polyval(np.polyfit(Mtr['logM'][m], Mtr['y_cN'][m], 3), Mtr['logM'][m]))[0, 1]
              for c in ('alpha4', 'alpha_pkd')]))

say('\n=== correlation with per-halo b1 at fixed mass (residuals of cubics in log M), matched halos: b1 of pkdgrav3 / of FastPM')
for s in SNAPS:
    m = (Mtr['snap'] == s).values
    lm = Mtr['logM'].values[m]

    def rr(v):
        v = np.asarray(v, float)[m]
        return v - np.polyval(np.polyfit(lm, v, 3), lm)
    bp, bo = rr(Mtr['b1_pkd']), rr(Mtr['b1'])
    say('  snap %3d: corr(b1 pkd, b1 OTF) %.3f; ' % (s, np.corrcoef(bp, bo)[0, 1]) + '  '.join(
        '%s %+.3f/%+.3f' % (c, np.corrcoef(rr(Mtr[c]), bp)[0, 1], np.corrcoef(rr(Mtr[c]), bo)[0, 1])
        for c in ('y_cN', 'y_cK', 'cK', 'vrat', 'rvm', 'm5', 'm2', 'ah', 'mp', 'alpha4', 'delta4', 'delta8', 'alpha_pkd')))

say('\n=== correction, pooled over snaps %s with log a terms; rms (dex): all, 1e10-1e11, 1e11-1e12, >1e12' % a.snaps)
say('    train: cross-validated (n=%d)%s' % (len(Mtr), '; test: fit on train, applied to test (n=%d)' % len(Mte) if a.test else ''))
FIT = {}
for tn, yc in TGT:
    say('  target log10 %s(pkd)' % tn)
    for nm, cols in SETS:
        X = design(Mtr, cols)
        y = Mtr[yc].values
        res = cv_res(X, y)
        w = np.linalg.lstsq(X, y, rcond=None)[0]
        FIT[(tn, nm)] = (cols, w, y - X @ w)
        FIT[(tn, nm.split(' ')[0])] = FIT[(tn, nm)]
        row = 'train %s' % binrms(res, Mtr['Mo'].values)
        if a.test:
            rt = Mte[yc].values - design(Mte, cols) @ w
            row += ' | test %s  (median offset %+.3f)' % (binrms(rt, Mte['Mo'].values), np.median(rt))
        say('    %-32s %s' % (nm, row))


def sigma_of(tn, nm, d):
    """residual rms of the training fit per (snap, Mvir bin), looked up for the rows of d"""
    cols, w, res = FIT[(tn, nm)]
    sig = np.zeros(len(d))
    for s in d['snap'].unique():
        for lo, hi in BINS:
            mt = (Mtr['snap'].values == s) & (Mtr['Mo'].values >= lo) & (Mtr['Mo'].values < hi)
            sg = np.sqrt(np.mean(res[mt]**2)) if mt.sum() > 20 else np.sqrt(np.mean(res**2))
            sig[(d['snap'].values == s) & (d['Mo'].values >= lo) & (d['Mo'].values < hi)] = sg
    return sig


def corrected(d, nm, seed=5):
    r = np.random.default_rng(seed)
    out = {}
    for tn, key in (('Mvir', 'M'), ('c_NFW', 'c')):
        cols, w, _ = FIT[(tn, nm)]
        out[key] = design(d, cols) @ w + r.normal(0, 1, len(d)) * sigma_of(tn, nm, d)
    return 10**out['M'], out['c']


# Painting: c_NFW drawn from P(c | M, environment) fitted on the pkdgrav3 hosts themselves (all of them, not matched
# pairs), per output, and applied with FastPM's own M and environment; FastPM's unresolved profile measures are not
# used. ab_ceiling.py shows these predictors carry the whole c-dependent bias of the pkdgrav3 hosts.
PSETS = [('paint M+env', ['logM', 'logM2', 'alpha2', 'alpha4', 'alpha8', 'delta2', 'delta4', 'delta8']),
         ('paint M+env+b1', ['logM', 'logM2', 'alpha2', 'alpha4', 'alpha8', 'delta2', 'delta4', 'delta8', 'b1']),
         ('paint M+env+b1+dpar', ['logM', 'logM2', 'alpha2', 'alpha4', 'alpha8', 'delta2', 'delta4', 'delta8', 'b1',
                                  'dpar']),
         ('paint M x env+b1', ['logM', 'logM2', 'alpha2', 'alpha4', 'alpha8', 'delta2', 'delta4', 'delta8', 'b1',
                               'logM*alpha2', 'logM*alpha4', 'logM*alpha8', 'logM*delta2', 'logM*delta4',
                               'logM*delta8', 'logM*b1'])]


def pcol(d, c):
    if '*' in c:
        u, v = c.split('*')
        return d[u].values * d[v].values
    return d[c].values


PFIT = {}
say('\n=== painting fits on the pkdgrav3 hosts of the train set (per output)')
for s_ in ABS:
    ks_ = Ktr[(Ktr['snap'] == s_)]
    ks_ = ks_[np.all(np.isfinite(ks_[PSETS[2][1] + ['y_cN']].values), axis=1)]
    for nm, cols in PSETS:
        X = np.column_stack([np.ones(len(ks_))] + [pcol(ks_, c) for c in cols])
        w = np.linalg.lstsq(X, ks_['y_cN'].values, rcond=None)[0]
        r = ks_['y_cN'].values - X @ w
        sg = [np.sqrt(np.mean(r[(ks_['mvir'].values >= lo) & (ks_['mvir'].values < hi)]**2)) for lo, hi in ABBINS]
        PFIT[(s_, nm)] = (cols, w, sg)
        say('  %s, snap %d: fitted on %d pkdgrav3 hosts, residual rms per AB bin %s' % (
            nm, s_, len(ks_), ' '.join('%.3f' % v for v in sg)))


def painted(d, s, nm, mcol, seed=21):
    cols, w, sg = PFIT[(s, nm)]
    r = np.random.default_rng(seed)
    X = np.column_stack([np.ones(len(d))] + [pcol(d, c) for c in cols])
    M = d[mcol].values
    sig = np.full(len(d), sg[0])
    for (lo, hi), g in zip(ABBINS, sg):
        sig[(M >= hi)] = g
        sig[(M >= lo) & (M < hi)] = g
    out = np.full(len(d), np.nan)
    m = (d['snap'].values == s)
    out[m] = X[m] @ w + r.normal(0, 1, m.sum()) * sig[m]
    return out


from scipy.spatial import cKDTree as _T
KNN_F = ['logM', 'la', 'alpha4', 'delta4', 'delta8', 'b1']
KNN_S = KNN_F + ['sp', 'dpar']


def corrected_knn(d, nm, k=32, seed=9, feats=KNN_F):
    """mean of the model nm + the residual (M and c together) of a random one of the k training pairs nearest in
    (log M, log a, alpha4, delta4, delta8, b1), standardised; a row's own training pair is excluded"""
    r = np.random.default_rng(seed)
    mu = Mtr[feats].mean().values
    sd = np.maximum(Mtr[feats].std().values, 1e-6)
    tr = _T((Mtr[feats].values - mu) / sd)
    dist, j = tr.query((d[feats].values - mu) / sd, k=k + 1)
    pick = r.integers(0, k, len(d))
    self_ = dist[:, 0] == 0
    jj = np.where(self_, j[np.arange(len(d)), pick + 1], j[np.arange(len(d)), pick])
    out = []
    for tn in ('Mvir', 'c_NFW'):
        cols, w, res = FIT[(tn, nm)]
        out.append(design(d, cols) @ w + res[jj])
    return 10**out[0], out[1]


def quartile_bias(M, c, b, s_mask, nboot=200):
    rows = []
    for lo, hi in ABBINS:
        m = s_mask & (M >= lo) & (M < hi)
        if m.sum() < 80:
            rows.append(None)
            continue
        cc, bb = c[m], b[m]
        q = np.quantile(cc, [0.25, 0.75])
        lo_, hi_ = bb[cc <= q[0]], bb[cc >= q[1]]
        bs = []
        for _ in range(nboot):
            x = rng.choice(lo_, lo_.size).mean()
            y = rng.choice(hi_, hi_.size).mean()
            bs.append(y - x)
        rows.append((m.sum(), bb.mean(), lo_.mean(), hi_.mean(), hi_.mean() - lo_.mean(), np.std(bs)))
    return rows


def ab_report(O, K, tag):
    say('\n=== clustering by concentration (%s): per Mvir bin, n, mean b1, b1 of lowest / highest quartile of '
        'the split variable, difference high - low +- bootstrap' % tag)
    say('    bins: %s' % ', '.join('[%.1f,%.1f)' % (np.log10(lo), np.log10(hi)) for lo, hi in ABBINS))
    M0, Ma = corrected(O, 'base (M+profile+history)')
    M1, Mb = corrected(O, 'base+alpha4+delta4')
    M2, Mc = corrected(O, 'base+alpha,delta (2,4,8 R200b)')
    M3, Md = corrected(O, 'base+env (alpha,delta 2,4,8 + b1)')
    M4, Me = corrected_knn(O, 'base')
    M5, Mf = corrected_knn(O, 'base+env (alpha,delta 2,4,8 + b1)')
    M6, Mg = corrected(O, 'base+env+split (split flag, d to parent)')
    M7, Mh = corrected_knn(O, 'base+env+split (split flag, d to parent)', feats=KNN_S)
    M8, Mi = corrected(O, 'base+env+split x (own model for split hosts)')
    M9, Mj = corrected_knn(O, 'base+env+split x (own model for split hosts)', feats=KNN_S)
    for s in ABS:
        say('  snap %d (z = %.3f)' % (s, 1 / aout[s] - 1))
        ks, os_ = (K['snap'] == s).values, (O['snap'] == s).values
        mt = os_ & O['matched'].values
        cases = [
            ('pkdgrav3 hosts: c_NFW', K['mvir'].values, K['y_cN'].values, K['b1'].values, ks),
            ('pkdgrav3 hosts: c_K', K['mvir'].values, K['y_cK'].values, K['b1'].values, ks),
            ('pkdgrav3 hosts: alpha', K['mvir'].values, K['alpha4'].values, K['b1'].values, ks),
            ('OTF raw c_K', O['Mo'].values, O['cK'].values, O['b1'].values, os_),
            ('OTF corrected: base', M0, Ma, O['b1'].values, os_),
            ('OTF corrected: +alpha,delta R4', M1, Mb, O['b1'].values, os_),
            ('OTF corrected: +alpha,delta R2,4,8', M2, Mc, O['b1'].values, os_),
            ('OTF corrected: +env (with b1)', M3, Md, O['b1'].values, os_),
            ('OTF corrected: base, kNN residual', M4, Me, O['b1'].values, os_),
            ('OTF corrected: +env, kNN residual', M5, Mf, O['b1'].values, os_),
            ('OTF corrected: +env+split', M6, Mg, O['b1'].values, os_),
            ('OTF corrected: +env+split, kNN resid.', M7, Mh, O['b1'].values, os_),
            ('OTF corrected: split x', M8, Mi, O['b1'].values, os_),
            ('OTF corrected: split x, kNN resid.', M9, Mj, O['b1'].values, os_),
            ('OTF split hosts: corrected split x', M8, Mi, O['b1'].values, os_ & (O['sp'].values > 0)),
            ('OTF split hosts: corrected +env+split', M6, Mg, O['b1'].values, os_ & (O['sp'].values > 0)),
            ('OTF other halos: corrected +env+split', M6, Mg, O['b1'].values, os_ & (O['sp'].values == 0)),
            ('OTF split hosts: raw c_K', O['Mo'].values, O['cK'].values, O['b1'].values, os_ & (O['sp'].values > 0)),
            ('pkd hosts with OTF match: c_NFW', K['mvir'].values, K['y_cN'].values, K['b1'].values, ks & K['hit'].values),
            ('pkd hosts without OTF match: c_NFW', K['mvir'].values, K['y_cN'].values, K['b1'].values, ks & ~K['hit'].values),
            ('matched pairs, pkd M, b1: true c', 10**O['y_M'].values, O['y_cN'].values, O['b1_pkd'].values, mt),
            ('matched pairs: corrected base', 10**O['y_M'].values, Ma, O['b1_pkd'].values, mt),
            ('matched pairs: corrected +env', 10**O['y_M'].values, Md, O['b1_pkd'].values, mt),
            ('matched pairs: base, kNN residual', 10**O['y_M'].values, Me, O['b1_pkd'].values, mt),
            ('matched pairs: +env, kNN residual', 10**O['y_M'].values, Mf, O['b1_pkd'].values, mt),
            ('matched pairs: +env+split, kNN resid.', 10**O['y_M'].values, Mh, O['b1_pkd'].values, mt),
            ('matched pairs: split x, kNN resid.', 10**O['y_M'].values, Mj, O['b1_pkd'].values, mt),
            ('matched split hosts: true c', 10**O['y_M'].values, O['y_cN'].values, O['b1_pkd'].values, mt & (O['sp'].values > 0)),
            ('matched split hosts: raw c_K', 10**O['y_M'].values, O['cK'].values, O['b1_pkd'].values, mt & (O['sp'].values > 0)),
            ('matched pairs: raw OTF c_K', 10**O['y_M'].values, O['cK'].values, O['b1_pkd'].values, mt),
            ('OTF: alpha', O['Mo'].values, O['alpha4'].values, O['b1'].values, os_),
        ] + [('OTF ' + nm, O['Mo'].values, painted(O, s, nm, 'Mo'), O['b1'].values, os_) for nm, _ in PSETS] + [
            ('OTF paint M+env+b1, not split hosts', O['Mo'].values, painted(O, s, 'paint M+env+b1', 'Mo'),
             O['b1'].values, os_ & (O['sp'].values == 0)),
            ('OTF paint M+env+b1, outside bigger Rvir', O['Mo'].values, painted(O, s, 'paint M+env+b1', 'Mo'),
             O['b1'].values, os_ & (O['dpar'].values > 0)),
            ('OTF paint M x env+b1, outside bigger Rvir', O['Mo'].values, painted(O, s, 'paint M x env+b1', 'Mo'),
             O['b1'].values, os_ & (O['dpar'].values > 0)),
            ('OTF paint M x env+b1, pid = -1 (in run)', O['Mo'].values, painted(O, s, 'paint M x env+b1', 'Mo'),
             O['b1'].values, os_ & (O['host'].values == 1)),
            ('OTF: alpha, outside bigger Rvir', O['Mo'].values, O['alpha4'].values, O['b1'].values,
             os_ & (O['dpar'].values > 0)),
            ('OTF split hosts inside bigger Rvir: n, b1', O['Mo'].values, O['alpha4'].values, O['b1'].values,
             os_ & (O['dpar'].values <= 0) & (O['sp'].values > 0)),
            ('pkd hosts inside bigger Rvir: n, b1', K['mvir'].values, K['alpha4'].values, K['b1'].values,
             ks & (K['dpar'].values <= 0))] + [
            ('pkd self-' + nm, K['mvir'].values, painted(K, s, nm, 'mvir'), K['b1'].values, ks) for nm, _ in PSETS]
        for nm, M, c, b, msk in cases:
            rows = quartile_bias(M, c, b, msk & np.isfinite(c) & np.isfinite(b))
            say('    %-36s %s' % (nm, ' | '.join('-' if r is None else '%5d %.2f %.2f/%.2f %+.2f+-%.2f' % r for r in rows)))


ab_report(Otr, Ktr, 'train set, model fitted on it')
if a.test:
    ab_report(Ote, Kte, 'test set, model fitted on the train set')
log.close()
