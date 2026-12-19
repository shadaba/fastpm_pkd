#!/usr/bin/env python
"""Compare concentration painters on pkdgrav3 hosts: in sample (fit and paint the same seed) and across seeds
(fit on one seed, paint the hosts of the other), at several outputs.

Painters (fitted per output on hosts with Mvir > 1e10 and all ENV finite):
  ols        current model: global OLS on 1, m, m^2, ENV, m x ENV; Gaussian residual with sigma per 0.25-dex bin
  olsbin     OLS per 0.25-dex mass bin (merged to >= 1500 hosts) on 1, m, ENV; Gaussian residual per bin
  ns         normal-score (Gaussian copula) model, linear in the ENV normal scores, separate fits in mass windows
             merged to >= 1500 hosts (cpaint.fit_ns method='win')
  vc         the same with coefficients smooth in mass (method='vc', penalty cpaint.NS_LAM; vc100 / vc1000: penalty
             100 / 1000)
  vchet      vc with log-variance linear in the ENV normal scores
  vchinge    vc with an additive hinge basis in each ENV normal score (knots cpaint.NS_KNOTS)
  knn        nonparametric reference: log c of a random one of the k nearest hosts of the training seed in
             (ENV normal scores, log M / 0.05 dex); in sample the halo itself is excluded
ENV normal scores of the painted hosts are ranked among the painted hosts themselves (as on application).

Statistic per output and Mvir bin [10.5,11), [11,11.5), [11.5,12), [12,13): split = b1(top c quartile) -
b1(bottom quartile). The painted hosts are the same halos with the same b1 as the true ones, so the reference error is
the draw-to-draw spread of the painted split (the truth is one draw if the model is right): z = (true - mean of
draws) / (sd of draws * sqrt(1 + 1/D)). Reported: mean painted - true, per bin and overall; chi2_pred = sum z^2;
median log c offset (painted - true) and rms ratio, per bin.

usage: cpaint_diag.py --pp POSTPROCESS --pkd DIR_SEED1,DIR_SEED2 [--snaps ...] [--draws 40] [--painters ...]
"""
import argparse
import os
import sys
import time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpaint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--pp', required=True)
ap.add_argument('--pkd', required=True)
ap.add_argument('--snaps', default='100,95,90,80,70,60,52,45,40,30,20')
ap.add_argument('--draws', type=int, default=40)
ap.add_argument('--painters', default='ols,olsbin,ns,vc,vc100,vc1000,vchet,vchinge,knn')
ap.add_argument('--knn', type=int, default=20)
ap.add_argument('--detail', default='100,52')
a = ap.parse_args()
sys.path.insert(0, a.pp)
import halo_table_io as hti  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

names = cpaint.rockstar_names(a.pp)
TB = ((10.5, 11.0), (11.0, 11.5), (11.5, 12.0), (12.0, 13.0))
P = a.painters.split(',')
D = a.draws
SEEDS = a.pkd.split(',')
PAIRS = [(0, 0), (1, 1), (0, 1), (1, 0)]
DET = [int(v) for v in a.detail.split(',')]


def load(d, s):
    k = pd.read_csv(os.path.join(d, 'out_%d.trees' % s), sep=r'\s+', comment='#', header=None, names=names,
                    usecols=['ID', 'pid', 'mvir', 'rvir', 'rs'], engine='c')
    k = k[(k['pid'] == -1) & (k['rs'] > 0) & (k['mvir'] > 1e10)].reset_index(drop=True)
    v = pd.DataFrame(hti.read_records(os.path.join(d, 'out_%d.vahc' % s))).set_index('haloID').reindex(k['ID'].values)
    f = cpaint.features(k['mvir'].values, v)
    c = np.log10(k['rvir'].values / k['rs'].values)
    ok = np.isfinite(c) & np.all([np.isfinite(f[u]) for u in cpaint.ENV], axis=0)
    H = {'f': {u: np.asarray(x)[ok] for u, x in f.items()}, 'c': c[ok], 'm': np.log10(k['mvir'].values[ok])}
    H['E'] = cpaint.env_matrix(H['f'])
    H['b1'] = H['E'][:, -1]
    H['zE'] = cpaint.nscores(H['m'], H['E'])
    return H


def splits(m, c, b):
    out = np.full(len(TB), np.nan)
    for i, (lo, hi) in enumerate(TB):
        s = (m >= lo) & (m < hi)
        if s.sum() < 80:
            continue
        q1, q3 = np.quantile(c[s], [0.25, 0.75])
        out[i] = b[s][c[s] >= q3].mean() - b[s][c[s] <= q1].mean()
    return out


def binstat(m, c, fn):
    out = np.full(len(TB), np.nan)
    for i, (lo, hi) in enumerate(TB):
        s = (m >= lo) & (m < hi)
        if s.sum() >= 20:
            out[i] = fn(c[s])
    return out


def fit_olsbin(H):
    ib = np.clip(np.searchsorted(cpaint.MEDGES, H['m']) - 1, 0, len(cpaint.NS_CEN) - 1)
    W = np.full((len(cpaint.NS_CEN), H['E'].shape[1] + 2), np.nan)
    S = np.full((len(cpaint.NS_CEN), 1), np.nan)
    for b, wb in enumerate(cpaint._windows(ib, cpaint.NS_NREG)):
        if wb is None:
            continue
        w = (ib >= wb[0]) & (ib <= wb[1])
        X = np.column_stack([np.ones(w.sum()), H['m'][w] - cpaint.NS_CEN[b], H['E'][w]])
        W[b] = np.linalg.lstsq(X, H['c'][w], rcond=None)[0]
        S[b] = np.std(H['c'][w] - X @ W[b])
    return cpaint._fill_rows(W), cpaint._fill_rows(S)[:, 0]


def paint_olsbin(mod, H, rng):
    W, S = mod
    ib = np.clip(np.searchsorted(cpaint.MEDGES, H['m']) - 1, 0, len(cpaint.NS_CEN) - 1)
    X = np.column_stack([np.ones(len(H['m'])), H['m'] - cpaint.NS_CEN[ib], H['E']])
    return np.sum(X * W[ib], axis=1) + S[ib] * rng.standard_normal(len(ib))


def paint_ols(e, H, rng):
    X = cpaint.design(H['f'], e['full']['cols'], e['lo'], e['hi'])
    ib = np.clip(np.searchsorted(cpaint.MEDGES, H['m']) - 1, 0, len(cpaint.MEDGES) - 2)
    return X @ np.asarray(e['full']['w']) + np.asarray(e['full']['sigma'])[ib] * rng.standard_normal(len(ib))


def paint_ns(ns, H, rng):
    zb, v = cpaint.ns_mean_var(ns, H['m'], H['zE'])
    return cpaint.ns_logc(ns, H['m'], cpaint.ndtr(zb + np.sqrt(v) * rng.standard_normal(len(zb))))


def knn_nb(T, H, same):
    hm = 0.05
    tree = cKDTree(np.column_stack([T['zE'], T['m'] / hm]))
    kk = a.knn + 1 if same else a.knn
    _, nn = tree.query(np.column_stack([H['zE'], H['m'] / hm]), k=kk)
    if same:
        i = np.arange(len(nn))
        first_self = nn[:, 0] == i
        nn = np.where(first_self[:, None], nn[:, 1:], nn[:, :-1])
    return nn


NSOPT = {'ns': dict(method='win'), 'vc': dict(method='vc'), 'vc100': dict(method='vc', lam=100.0),
         'vc1000': dict(method='vc', lam=1000.0), 'vchet': dict(method='vc', het=True),
         'vchinge': dict(method='vc', basis='hinge'), 'vchingehet': dict(method='vc', basis='hinge', het=True)}
R = {(p, pr): {k: [] for k in ('t', 'pm', 'ps', 'med', 'rr')} for p in P for pr in PAIRS}
snaps = [int(v) for v in a.snaps.split(',')]
t0 = time.time()
for s in snaps:
    H = [load(d, s) for d in SEEDS]
    M = []
    for h in H:
        mod = {}
        for p in P:
            if p == 'ols':
                mod[p] = cpaint.fit_output(h['f'], h['c'], 10**h['m'])
            elif p == 'olsbin':
                mod[p] = fit_olsbin(h)
            elif p in NSOPT:
                mod[p] = cpaint.fit_ns(h['m'], h['E'], h['c'], **NSOPT[p])
        M.append(mod)
    if s in DET:
        print('\n== snap %d: residual diagnostics, seed %s (OLS-current residual r and normal-score residual of ns, '
              'per b1 quintile in each bin: mean r, sd r | mean, sd)' % (s, SEEDS[0].rstrip('/').split('/')[-2]))
        h = H[0]
        e = M[0].get('ols') or cpaint.fit_output(h['f'], h['c'], 10**h['m'])
        r = h['c'] - cpaint.design(h['f'], e['full']['cols'], e['lo'], e['hi']) @ np.asarray(e['full']['w'])
        ns = M[0].get('vc') or cpaint.fit_ns(h['m'], h['E'], h['c'])
        zc = cpaint.nscores(h['m'], h['c'])[:, 0]
        rz = zc - cpaint.ns_mean_var(ns, h['m'], h['zE'])[0]
        for lo, hi in TB:
            sb = (h['m'] >= lo) & (h['m'] < hi)
            qs = np.quantile(h['b1'][sb], [0.2, 0.4, 0.6, 0.8])
            k = np.searchsorted(qs, h['b1'][sb])
            row = ['%+.3f %.3f | %+.2f %.2f' % (r[sb][k == j].mean(), r[sb][k == j].std(), rz[sb][k == j].mean(),
                                                rz[sb][k == j].std()) for j in range(5)]
            print('  [%.1f,%.1f) %5d  %s' % (lo, hi, sb.sum(), '  ||  '.join(row)))
    for (i, j) in PAIRS:
        T, G = H[i], H[j]
        tr = splits(G['m'], G['c'], G['b1'])
        mt = binstat(G['m'], G['c'], np.median)
        st = binstat(G['m'], G['c'], np.std)
        for p in P:
            rng = np.random.default_rng(1000 * s + 10 * i + j)
            if p == 'knn':
                nn = knn_nb(T, G, i == j)
            S, MD, RR = [], [], []
            for d in range(D):
                if p == 'ols':
                    cp = paint_ols(M[i][p], G, rng)
                elif p == 'olsbin':
                    cp = paint_olsbin(M[i][p], G, rng)
                elif p in NSOPT:
                    cp = paint_ns(M[i][p], G, rng)
                elif p == 'knn':
                    cp = T['c'][nn[np.arange(len(nn)), rng.integers(0, nn.shape[1], len(nn))]]
                S.append(splits(G['m'], cp, G['b1']))
                MD.append(binstat(G['m'], cp, np.median) - mt)
                RR.append(binstat(G['m'], cp, np.std) / st)
            S = np.array(S)
            q = R[(p, (i, j))]
            q['t'].append(tr); q['pm'].append(S.mean(0)); q['ps'].append(S.std(0))
            q['med'].append(np.mean(MD, 0)); q['rr'].append(np.mean(RR, 0))
            if s in DET and i == j:
                print('  snap %d seed %d %-10s true %s | painted %s' % (
                    s, i + 1, p, ' '.join('%+.2f' % x for x in tr),
                    ' '.join('%+.2f(%.2f)' % (x, y) for x, y in zip(S.mean(0), S.std(0)))), flush=True)
    print('snap %d done, %d / %d hosts, %.0f s' % (s, len(H[0]['m']), len(H[1]['m']), time.time() - t0), flush=True)

print('\n== summary over %d outputs x %d bins, %d draws; pairs fit->paint (1 = %s, 2 = %s)' % (
    len(snaps), len(TB), D, SEEDS[0].rstrip('/').split('/')[-2], SEEDS[1].rstrip('/').split('/')[-2]))
print('   %-10s %-5s %-8s %-31s %-14s %-23s %s' % ('painter', 'pair', 'mean off', 'mean off per bin', 'chi2_pred/N',
                                                    'median off mean/rms', 'rms ratio per bin'))
for p in P:
    for (i, j) in PAIRS:
        q = {k: np.array(v) for k, v in R[(p, (i, j))].items()}
        off = q['pm'] - q['t']
        z = (q['t'] - q['pm']) / (q['ps'] * np.sqrt(1 + 1.0 / D))
        ok = np.isfinite(z)
        print('   %-10s %d->%d  %+.3f   %-31s %5.1f/%-3d     %+.4f / %.4f       %s' % (
            p, i + 1, j + 1, np.nanmean(off), ' '.join('%+.3f' % x for x in np.nanmean(off, 0)),
            np.sum(z[ok]**2), ok.sum(), np.nanmean(q['med']), np.sqrt(np.nanmean(q['med']**2)),
            ' '.join('%.3f' % x for x in np.nanmean(q['rr'], 0))))
