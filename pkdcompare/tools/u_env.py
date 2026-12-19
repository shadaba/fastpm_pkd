#!/usr/bin/env python
"""Traceless determinant U of the tidal tensor (Nikakhtar, Nagai, Musso & Sheth, arXiv:2509.07153, eq. 8) as a
halo-environment variable: is it independent of delta and alpha, is it biased between FastPM and pkdgrav3, and does
it add to the concentration painting?

Per tidal scale (vahc eigenvalues l1 >= l2 >= l3; n R200b and fixed Mpc/h scales; R_G as in addvalue):
  eps = l1 + l2 + l3 (= delta),  x_i = l_i - eps/3,
  q^2 = (3/2) sum x_i^2  (identical to our q^2 = ((l1-l2)^2 + (l2-l3)^2 + (l3-l1)^2)/2),
  U^3 = sum x_i^3 = 3 x1 x2 x3  (signed: U > 0 prolate-like / filament, U < 0 oblate-like / sheet),
  mu3 = (9/2) (U/q)^3 in [-1, 1]  (amplitude-free shape; uniform and independent of delta, q in a Gaussian field),
  alpha = q / (1 + delta).
Scaled versions: U_p = U / (1 + delta)^p with p from the slope of log|U| on log(1 + delta) (removes the delta
correlation of |U|; the sign of U is kept), and U_ap = U / (q^a (1 + delta)^p) with (a, p) from the joint OLS of
log|U| on log q and log(1 + delta) (its log is then uncorrelated with log q, log(1 + delta) and so log alpha).

Part A, pkdgrav3 hosts: Spearman correlation of each U variant with log(1+delta), log alpha, and with the residual of
  log c_NFW after the fit on M + alpha, delta (2, 4, 8 R200b): the information on c that U adds.
Part B, matched FastPM - pkdgrav3 hosts (match as env_bias.py): mean difference / pkd rms, and correlation.
Part C, ceiling on pkdgrav3 alone (as ab_ceiling.py, 2-fold CV): cv rms of log c, r, painted b1 split per
  Mvir bin, for predictor sets with and without U; and on the matched pairs the transfer error of the fitted model:
  mean and rms of pred(FastPM inputs) - pred(pkd inputs), using each code's own mass.

usage: u_env.py --pp POSTPROCESS --otf HALODIR --pkd DIR --box 50 [--snaps 100,52] [--out u_env]
"""
import argparse
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpaint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--pp', required=True)
ap.add_argument('--otf', required=True)
ap.add_argument('--pkd', required=True)
ap.add_argument('--box', type=float, required=True)
ap.add_argument('--snaps', default='100,52')
ap.add_argument('--out', default='u_env')
a = ap.parse_args()
sys.path.insert(0, a.pp)
import halo_table_io as hti  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

L = a.box
names = cpaint.rockstar_names(a.pp)
BINS = ((1e10, 10**10.5), (10**10.5, 1e11), (1e11, 1e12), (1e12, 1e15))
ABBINS = ((10**10.5, 1e11), (1e11, 10**11.5), (10**11.5, 1e12), (1e12, 1e13))
NR = ('R2R200b', 'R4R200b', 'R8R200b')
FX = ('R2Mpch', 'R3Mpch', 'R5Mpch')
rng = np.random.default_rng(5)
log = open(a.out + '.txt', 'w')


def say(*x):
    s = ' '.join(str(v) for v in x)
    print(s, flush=True)
    log.write(s + '\n')


def inv(v, sc):
    l = np.stack([np.asarray(v['lam%d_%s' % (i, sc)], float) for i in (1, 2, 3)])
    e = l.sum(0)
    x = l - e / 3
    q = np.sqrt(1.5 * (x**2).sum(0))
    u3 = (x**3).sum(0)
    with np.errstate(all='ignore'):
        ld = np.where(1 + e > 0, np.log10(1 + e), np.nan)
        return {'ld': ld, 'lq': np.log10(q), 'la': np.log10(q) - ld, 'U': np.cbrt(u3),
                'mu': np.clip(4.5 * u3 / q**3, -1, 1)}


def scaled(E, coef=None):
    """Add U_p and U_ap to E; coefficients fitted on this E unless given (so FastPM uses the pkd coefficients)."""
    lu = np.log10(np.abs(E['U']) + 1e-30)
    if coef is None:
        ok = np.isfinite(lu) & np.isfinite(E['ld']) & np.isfinite(E['lq']) & (np.abs(E['U']) > 0)
        p = np.polyfit(E['ld'][ok], lu[ok], 1)[0]
        X = np.column_stack([np.ones(ok.sum()), E['lq'][ok], E['ld'][ok]])
        w = np.linalg.lstsq(X, lu[ok], rcond=None)[0]
        coef = (p, w[1], w[2])
    p, ca, cp = coef
    s = np.sign(E['U'])
    E['Up'] = s * 10**(lu - p * E['ld'])
    E['Uap'] = s * 10**(lu - ca * E['lq'] - cp * E['ld'])
    return coef


VARS = ('U', 'Up', 'Uap', 'mu')


def load(s):
    k = pd.read_csv(os.path.join(a.pkd, 'out_%d.trees' % s), sep=r'\s+', comment='#', header=None, names=names,
                    usecols=['ID', 'pid', 'x', 'y', 'z', 'mvir', 'rvir', 'rs'], engine='c')
    k = k[(k['pid'] == -1) & (k['rs'] > 0) & (k['mvir'] > 1e10)].reset_index(drop=True)
    vk = pd.DataFrame(hti.read_records(os.path.join(a.pkd, 'out_%d.vahc' % s))).set_index('haloID').reindex(k['ID'].values)
    o = hti.read_records(os.path.join(a.otf, 'out_%d.fofso' % s))
    o = o[cpaint.hosts(o, L)]
    vo = pd.DataFrame(hti.read_records(os.path.join(a.otf, 'out_%d.vahc' % s))).set_index('haloID')
    vo = vo.reindex(o['haloID'].astype(np.int64))
    pos = np.stack([o['x'], o['y'], o['z']], 1).astype(float) % L
    dd, j = cKDTree(pos, boxsize=L).query(np.stack([k['x'], k['y'], k['z']], 1) % L)
    r = o['Mvir'].astype(float)[j] / k['mvir'].values
    m = (dd < 0.5 * k['rvir'].values / 1000) & (r > 0.5) & (r < 2)
    return k, vk, o, vo, j, m


def design(Mlog, b1, E, cols):
    f = {'lm': Mlog - 11, 'lm2': (Mlog - 11)**2, 'b1': b1}
    for sc in NR + FX:
        for v in ('ld', 'la') + VARS:
            f['%s_%s' % (v, sc)] = E[sc][v]
    return np.column_stack([np.ones(len(Mlog))] + [f[c] for c in cols])


def qbias(M, c, b, msk, nboot=200):
    rows = []
    for lo, hi in ABBINS:
        m = msk & (M >= lo) & (M < hi)
        if m.sum() < 80:
            rows.append('%22s' % '-')
            continue
        cc, bb = c[m], b[m]
        qq = np.quantile(cc, [0.25, 0.75])
        x, y = bb[cc <= qq[0]], bb[cc >= qq[1]]
        bs = [rng.choice(y, y.size).mean() - rng.choice(x, x.size).mean() for _ in range(nboot)]
        rows.append('%5d %+.2f+-%.2f' % (m.sum(), y.mean() - x.mean(), np.std(bs)))
    return ' | '.join(rows)


def cols(sc, vs):
    return [v + '_' + s for s in sc for v in vs]


BASE = ['lm', 'lm2']
SETS = [
    ('M + alpha,delta nR200b (current)', BASE + cols(NR, ('la', 'ld'))),
    ('  + mu3 nR200b', BASE + cols(NR, ('la', 'ld', 'mu'))),
    ('  + U nR200b', BASE + cols(NR, ('la', 'ld', 'U'))),
    ('  + U/(1+d)^p nR200b', BASE + cols(NR, ('la', 'ld', 'Up'))),
    ('  + U/(q^a(1+d)^p) nR200b', BASE + cols(NR, ('la', 'ld', 'Uap'))),
    ('  + b1', BASE + ['b1'] + cols(NR, ('la', 'ld'))),
    ('  + b1 + mu3', BASE + ['b1'] + cols(NR, ('la', 'ld', 'mu'))),
    ('M + alpha,delta fixed 2,3,5 Mpc/h', BASE + cols(FX, ('la', 'ld'))),
    ('  + mu3 fixed', BASE + cols(FX, ('la', 'ld', 'mu'))),
    ('  + b1 + mu3 fixed', BASE + ['b1'] + cols(FX, ('la', 'ld', 'mu'))),
]

for s in [int(v) for v in a.snaps.split(',')]:
    k, vk, o, vo, j, m = load(s)
    Ek = {sc: inv(vk, sc) for sc in NR + FX}
    jm = j[m]
    Eo = {sc: inv(vo.iloc[jm], sc) for sc in NR + FX}
    co = {}
    for sc in NR + FX:
        co[sc] = scaled(Ek[sc])
        scaled(Eo[sc], co[sc])
    Mk = np.log10(k['mvir'].values)
    c = np.log10(k['rvir'].values / k['rs'].values)
    b1 = vk['b1'].values
    say('\n== snap %d: %d pkdgrav3 hosts > 1e10, %d matched to FastPM hosts' % (s, len(k), m.sum()))
    say('   scaling coefficients fitted on pkd: p (|U| ~ (1+d)^p alone); a, p (|U| ~ q^a (1+d)^p)')
    for sc in NR + FX:
        say('   %-8s p = %.2f;  a = %.2f, p = %.2f' % ((sc,) + co[sc]))

    # baseline residual for part A
    Xb = design(Mk, b1, Ek, SETS[0][1])
    okb = np.all(np.isfinite(Xb), 1) & np.isfinite(c)
    wb = np.linalg.lstsq(Xb[okb], c[okb], rcond=None)[0]
    res = c - Xb @ wb
    say('\n-- A. pkd hosts: Spearman rho of each variable with log(1+d) / log alpha / residual log c (after M + '
        'alpha,delta nR200b), per Mvir bin')
    say('   bins %s' % ', '.join('[%.1f,%.1f)' % (np.log10(lo), np.log10(hi)) for lo, hi in BINS))
    for sc in NR + FX:
        for v in VARS:
            row = []
            for lo, hi in BINS:
                b = (k['mvir'].values >= lo) & (k['mvir'].values < hi) & okb & np.isfinite(Ek[sc][v])
                if b.sum() < 50:
                    row.append('%17s' % '-')
                    continue
                row.append('%+.2f %+.2f %+.2f' % tuple(spearmanr(Ek[sc][v][b], y[b])[0]
                                                    for y in (Ek[sc]['ld'], Ek[sc]['la'], res)))
            say('  %-12s %-8s %s' % (v, sc, ' | '.join(row)))

    say('\n-- B. matched hosts: FastPM - pkd, mean diff / pkd rms, and corr, per Mvir bin (pkd mass)')
    km = k['mvir'].values[m]
    sel = [(km >= lo) & (km < hi) for lo, hi in BINS]
    for sc in NR + FX:
        for v in ('ld', 'la') + VARS:
            row = []
            for b in sel:
                x, y = Ek[sc][v][m][b], Eo[sc][v][b]
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() < 30:
                    row.append('%13s' % '-')
                    continue
                x, y = x[ok], y[ok]
                row.append('%+.3f %.3f' % ((y - x).mean() / x.std(), np.corrcoef(x, y)[0, 1]))
            say('  %-12s %-8s %s' % (v, sc, ' | '.join(row)))

    say('\n-- C. ceiling (pkd only, 2-fold CV): painted b1 split [top - bottom c quartile] per bin %s;'
        % ', '.join('[%.1f,%.1f)' % (np.log10(lo), np.log10(hi)) for lo, hi in ABBINS))
    say('   then transfer to matched FastPM hosts (own mass): mean / rms of pred(FastPM) - pred(pkd) [dex]')
    allm = np.ones(len(k), bool)
    say('  %-36s %s' % ('true c_NFW', qbias(k['mvir'].values, c, b1, allm)))
    Mo = np.log10(o['Mvir'].astype(float)[jm])
    b1o = vo['b1'].values[jm]
    for nm, cl in SETS:
        X = design(Mk, b1, Ek, cl)
        ok = np.all(np.isfinite(X), 1) & np.isfinite(c)
        half = rng.random(len(k)) < 0.5
        pred = np.full(len(k), np.nan)
        for tr in (half, ~half):
            w = np.linalg.lstsq(X[tr & ok], c[tr & ok], rcond=None)[0]
            pred[~tr & ok] = X[~tr & ok] @ w
        r_ = c - pred
        sig = np.nanstd(r_)
        paint = pred + rng.normal(0, sig, len(k))
        w = np.linalg.lstsq(X[ok], c[ok], rcond=None)[0]
        Xo = design(Mo, b1o, Eo, cl)
        dp = Xo @ w - X[m] @ w
        tr_ = []
        for b in sel:
            g = b & np.isfinite(dp)
            tr_.append('%+.3f/%.3f' % (dp[g].mean(), dp[g].std()) if g.sum() > 30 else '-')
        say('  %-36s %s  cv rms %.4f r %.3f | transfer %s' % (nm, qbias(k['mvir'].values, paint, b1, ok), sig,
                                                              np.corrcoef(pred[ok], c[ok])[0, 1], ' '.join(tr_)))
