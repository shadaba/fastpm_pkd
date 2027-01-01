#!/usr/bin/env python3
"""FastPM's own SO masses (M200b, M200c, M500c, M2500c) against pkdgrav3's at matched ICs, and what predicts
pkdgrav3's at fixed mass: the facts needed to choose their calibration.

  mdelta_check.py --fpm-pq DIR --pkd-pq DIR --snaps 100,82,52,30 --out PREFIX      (PREFIX.json, PREFIX.txt)

Hosts: pid = -1 and Mvir > 0 (FastPM: Mvir calibrated, Mvir_fastpm its own). The SO masses enter as a chain of
log ratios, each <= 0 but the first, so that any model of them keeps M200b > M200c > M500c > M2500c:
  y1 = log10 M200b / Mvir,  y2 = log10 M200c / M200b,  y3 = log10 M500c / M200c,  y4 = log10 M2500c / M500c
(FastPM: its own M_D over Mvir_fastpm). M_D = 0 gives y = -inf (counted, left out of the scores).
Per 0.25-dex bin of log10 Mvir (hosts with >= NMIN in the bin):
  pkdgrav3: quantiles 16/50/84 of each y; normal scores at fixed mass (cpaint.nscores, +-0.1 dex) of log c,
    the y and the environment E (cpaint ENV: alpha, delta at 2, 4, 8 R200b, b1); correlation of each z_y with z_c
    and z_b1; R^2 of z_y regressed on z_c, on z_E, on (z_c, z_E); correlation of the residuals of (z_c, z_E)
    regressions between adjacent y (what a chained model must carry);
  FastPM (bins of its calibrated Mvir): quantiles of its own y;
  pairs (matching of halo_cmp_pq.py: every pkdgrav3 host above 1e10 to the FastPM host among its 8 nearest within
    0.5 Rvir of the pkdgrav3 host, closest in log Mvir, ratio within [1/2, 2]; pkdgrav3 mass bins): quantiles of
    log10 M_D(FastPM) / M_D(pkdgrav3) where both > 0, fraction with FastPM M_D = 0 while pkdgrav3's > 0;
    correlations at fixed mass (normal scores within each code) of z_y(FastPM own) with z_y(pkdgrav3), of
    z_y(FastPM own) with z_c(pkdgrav3), of the painted z_c (FastPM) with z_c(pkdgrav3); R^2 of z_y(pkdgrav3) on
    FastPM's z_E, and on (FastPM's z_E, z_y(FastPM own)): what FastPM's own measurement adds;
  abundance: hosts with M_D above 1e11, 1e12, 1e13, 1e14 Msun/h, FastPM own / pkdgrav3.
"""
import argparse
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpaint  # noqa: E402

DEL = ['M200b', 'M200c', 'M500c', 'M2500c']
YN = ['y1_200b_vir', 'y2_200c_200b', 'y3_500c_200c', 'y4_2500c_500c']
EDGES = np.arange(10.0, 15.01, 0.25)
NMIN = 200
THR = [1e11, 1e12, 1e13, 1e14]
BOX = 200.0


def read(d, snap, fpm):
    import pyarrow.parquet as pq
    cols = ['id', 'pid', 'Mvir', 'Rvir', 'rs', 'x', 'y', 'z', 'b1'] + DEL + (['Mvir_fastpm'] if fpm else [])
    b = pq.read_table(os.path.join(d, 'out_%d_basic.parquet' % snap), columns=cols)
    T = {c: b.column(c).to_numpy() for c in cols}
    v = pq.read_table(os.path.join(d, 'out_%d_vahc.parquet' % snap), columns=['haloID'] + cpaint.VAHC_COLS)
    if v.num_rows != b.num_rows or not np.array_equal(v.column('haloID').to_numpy(), T['id']):
        raise RuntimeError('%s out_%d: vahc rows are not those of basic' % (d, snap))
    for c in cpaint.VAHC_COLS:
        T[c] = v.column(c).to_numpy()
    h = (T['pid'] == -1) & (T['Mvir'] > 0) & (T['rs'] > 0)
    H = {c: np.asarray(T[c][h], np.float64) for c in T if c not in ('id', 'pid')}
    H['pos'] = np.stack([H['x'], H['y'], H['z']], 1)
    H['lm'] = np.log10(H['Mvir'])
    H['logc'] = np.log10(H['Rvir'] / H['rs'])
    mref = H['Mvir_fastpm'] if fpm else H['Mvir']
    with np.errstate(divide='ignore', invalid='ignore'):
        M = [mref] + [H[c] for c in DEL]
        for j in range(4):
            H[YN[j]] = np.where((M[j + 1] > 0) & (M[j] > 0), np.log10(M[j + 1] / M[j]), -np.inf)
    f = cpaint.features(H['Mvir'], {c: H[c] for c in cpaint.VAHC_COLS + ['b1']})
    H['E'] = cpaint.env_matrix(f)
    return H


def zscores(H):
    """normal scores at fixed mass of log c, the y and E, ranked within the code's own hosts"""
    fin = lambda x: np.where(np.isfinite(x), x, np.nan)  # noqa: E731
    X = np.column_stack([H['logc']] + [fin(H[y]) for y in YN] + [H['E'][:, j] for j in range(H['E'].shape[1])])
    return cpaint.nscores(H['lm'], X)


def r2(y, X):
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if ok.sum() < 50:
        return np.nan
    A = np.column_stack([np.ones(ok.sum()), X[ok]])
    co = np.linalg.lstsq(A, y[ok], rcond=None)[0]
    r = y[ok] - A @ co
    return float(1 - r.var() / y[ok].var())


def resid(y, X):
    out = np.full(len(y), np.nan)
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if ok.sum() < 50:
        return out
    A = np.column_stack([np.ones(ok.sum()), X[ok]])
    out[ok] = y[ok] - A @ np.linalg.lstsq(A, y[ok], rcond=None)[0]
    return out


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() >= 50 else np.nan


def q3(x):
    x = x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, [0.16, 0.5, 0.84])] if len(x) >= 20 else [np.nan] * 3


def match(P, F):
    from scipy.spatial import cKDTree
    sel = np.flatnonzero(P['Mvir'] > 1e10)
    dd, jj = cKDTree(F['pos'] % BOX, boxsize=BOX).query(P['pos'][sel] % BOX, k=8)
    rat = F['Mvir'][jj] / P['Mvir'][sel][:, None]
    ok = (dd < 0.5 * P['Rvir'][sel][:, None] / 1000) & (rat > 0.5) & (rat < 2.0)
    dl = np.where(ok, np.abs(np.log10(rat)), np.inf)
    b = np.argmin(dl, axis=1)
    has = np.isfinite(dl[np.arange(len(b)), b])
    return sel[has], jj[np.arange(len(b)), b][has]


def one_snap(fpm, pkd, s):
    t0 = time.time()
    P, F = read(pkd, s, False), read(fpm, s, True)
    zP, zF = zscores(P), zscores(F)
    nE = P['E'].shape[1]
    iP, iF = match(P, F)
    out = {'snap': s, 'hosts_pkd': len(P['lm']), 'hosts_fpm': len(F['lm']), 'pairs': len(iP), 'bins': []}
    ibP = np.digitize(P['lm'], EDGES) - 1
    ibF = np.digitize(F['lm'], EDGES) - 1
    ibM = ibP[iP]
    for b in range(len(EDGES) - 1):
        sp, sf, sm = ibP == b, ibF == b, ibM == b
        if sp.sum() < NMIN:
            continue
        R = {'lm': float(EDGES[b] + 0.125), 'n_pkd': int(sp.sum()), 'n_fpm': int(sf.sum()), 'n_pairs': int(sm.sum())}
        zc, zE = zP[sp, 0], zP[sp, 5:5 + nE]
        res = []
        for j, y in enumerate(YN):
            zy = zP[sp, 1 + j]
            d = {'pkd_q': q3(P[y][sp]), 'pkd_zero': float(np.mean(~np.isfinite(P[y][sp]))),
                 'fpm_q': q3(F[y][sf]) if sf.sum() >= NMIN else [np.nan] * 3,
                 'fpm_zero': float(np.mean(~np.isfinite(F[y][sf]))) if sf.sum() else np.nan,
                 'pkd_corr_c': corr(zy, zc), 'pkd_corr_b1': corr(zy, zE[:, nE - 1]),
                 'pkd_r2_c': r2(zy, zc[:, None]), 'pkd_r2_E': r2(zy, zE), 'pkd_r2_cE': r2(zy, np.column_stack([zc, zE]))}
            res.append(resid(zy, np.column_stack([zc, zE])))
            if sm.sum() >= NMIN:
                a, k = iP[sm], iF[sm]
                mP, mF = P[DEL[j]][a], F[DEL[j]][k]
                both = (mP > 0) & (mF > 0)
                d['pair_dlog_q'] = q3(np.log10(mF[both] / mP[both])) if both.sum() >= 20 else [np.nan] * 3
                d['pair_fpm_zero'] = float(np.mean((mF <= 0) & (mP > 0)))
                zyP, zyF = zP[a, 1 + j], zF[k, 1 + j]
                zEF = zF[k, 5:5 + nE]
                d['pair_corr_own'] = corr(zyF, zyP)
                d['pair_corr_own_cpkd'] = corr(zyF, zP[a, 0])
                d['pair_r2_EF'] = r2(zyP, zEF)
                d['pair_r2_EF_own'] = r2(zyP, np.column_stack([zEF, zyF]))
            R[YN[j]] = d
        R['resid_corr_adjacent'] = [corr(res[j], res[j + 1]) for j in range(3)]
        if sm.sum() >= NMIN:
            R['pair_corr_cpaint_cpkd'] = corr(zF[iF[sm], 0], zP[iP[sm], 0])
        out['bins'].append(R)
    ab = {}
    for c in DEL:
        ab[c] = [float((F[c] > t).sum() / max((P[c] > t).sum(), 1)) if (P[c] > t).sum() >= 20 else np.nan for t in THR]
    out['abundance_fpm_own_over_pkd'] = ab
    out['seconds'] = round(time.time() - t0, 1)
    return out


def text(R):
    L = []
    for o in R:
        L.append('=== snap %d: hosts pkd %d fpm %d, pairs %d (%.0f s)' % (o['snap'], o['hosts_pkd'], o['hosts_fpm'],
                                                                      o['pairs'], o['seconds']))
        L.append('abundance FastPM own / pkdgrav3 above %s: %s' % (
            ', '.join('%.0e' % t for t in THR),
            '; '.join('%s %s' % (c, ' '.join('%.3f' % v for v in o['abundance_fpm_own_over_pkd'][c])) for c in DEL)))
        for j, y in enumerate(YN):
            L.append('-- %s' % y)
            L.append('  lm    pkd q16/50/84            zero  fpm(own) q16/50/84       zero  | pkd: rho_c rho_b1 '
                     'R2_c R2_E R2_cE | pairs: dlog q16/50/84     F0   rho_own rho_own_cP R2_EF R2_EF+own')
            for B in o['bins']:
                d = B[y]
                s = '  %.2f  %6.3f %6.3f %6.3f  %.3f  %6.3f %6.3f %6.3f  %.3f  |  %5.2f %5.2f  %.2f %.2f %.2f' % (
                    B['lm'], *d['pkd_q'], d['pkd_zero'], *d['fpm_q'], d['fpm_zero'], d['pkd_corr_c'], d['pkd_corr_b1'],
                    d['pkd_r2_c'], d['pkd_r2_E'], d['pkd_r2_cE'])
                if 'pair_dlog_q' in d:
                    s += '  |  %6.3f %6.3f %6.3f  %.3f  %5.2f %5.2f  %.2f %.2f' % (
                        *d['pair_dlog_q'], d['pair_fpm_zero'], d['pair_corr_own'], d['pair_corr_own_cpkd'],
                        d['pair_r2_EF'], d['pair_r2_EF_own'])
                L.append(s)
        L.append('-- residual correlation of adjacent y given (z_c, z_E), pkdgrav3; painted c vs pkdgrav3 c (pairs)')
        for B in o['bins']:
            L.append('  %.2f  %s   %s' % (B['lm'], ' '.join('%5.2f' % v for v in B['resid_corr_adjacent']),
                                        '%.2f' % B.get('pair_corr_cpaint_cpkd', np.nan)))
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fpm-pq', required=True)
    ap.add_argument('--pkd-pq', required=True)
    ap.add_argument('--snaps', default='100,82,52,30')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    R = []
    for s in [int(v) for v in a.snaps.split(',')]:
        R.append(one_snap(a.fpm_pq, a.pkd_pq, s))
        print('snap %d done in %.0f s' % (s, R[-1]['seconds']), flush=True)
    with open(a.out + '.json', 'w') as f:
        json.dump(R, f, indent=1, default=lambda x: None if isinstance(x, float) and not np.isfinite(x) else x)
    t = text(R)
    with open(a.out + '.txt', 'w') as f:
        f.write(t + '\n')
    print(t)


if __name__ == '__main__':
    main()
