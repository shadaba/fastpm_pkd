#!/usr/bin/env python3
"""The painted SO masses of FastPM tables (converter 1.2: M200b, M200c, M500c, M2500c painted, FastPM's own in
<name>_fastpm) against pkdgrav3's at matched ICs, hosts only (pid = -1, Mvir > 0, rs > 0):

  mdelta_val.py --fpm-pq DIR --pkd-pq DIR --snaps 100,82,52,30 --out PREFIX            (PREFIX.json, PREFIX.txt)

Per output and SO mass: (1) abundance above 1e11, 1e12, 1e13, 1e14 Msun/h, FastPM painted and own over pkdgrav3;
(2) the mass function in 0.25-dex bins of the SO mass, FastPM painted and own over pkdgrav3; (3) in 0.25-dex bins of
Mvir (calibrated for FastPM), the 16/50/84 percentiles of the chained ratio y (mdpaint.chain: M200b/Mvir, M200c/M200b,
M500c/M200c, M2500c/M500c) and the fraction of zeros, and the correlation at fixed mass of the normal scores of y and
of log c (cpaint.nscores; FastPM: its painted c); (4) the mean b1 (halo-by-halo linear bias of the vahc) of the hosts
in 0.25-dex bins of the SO mass, FastPM painted, FastPM own and pkdgrav3, with its standard error: the large-scale
bias of a sample selected by that mass, the quantity an HOD on it inherits.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpaint  # noqa: E402
import mdpaint  # noqa: E402

MD = mdpaint.MD
THR = [1e11, 1e12, 1e13, 1e14]
EDGES = np.arange(10.0, 15.01, 0.25)
NMIN = 100
BOX = 200.0


def read(d, snap, fpm):
    import pyarrow.parquet as pq
    fn = os.path.join(d, 'out_%d_basic.parquet' % snap)
    cols = ['pid', 'Mvir', 'Rvir', 'rs', 'b1'] + MD
    if fpm:
        cols += [c + '_fastpm' for c in MD] + ['Mvir_fastpm']
    b = pq.read_table(fn, columns=cols)
    T = {c: b.column(c).to_numpy().astype(np.float64) for c in cols}
    h = (T['pid'] == -1) & (T['Mvir'] > 0) & (T['rs'] > 0)
    H = {c: v[h] for c, v in T.items()}
    H['lm'] = np.log10(H['Mvir'])
    H['logc'] = np.log10(H['Rvir'] / H['rs'])
    H['Y'] = mdpaint.chain(H['Mvir'], *(H[c] for c in MD))
    if fpm:
        H['Yown'] = mdpaint.chain(H['Mvir_fastpm'], *(H[c + '_fastpm'] for c in MD))
    return H


def mf(m):
    lm = np.log10(np.where(m > 0, m, np.nan))
    return np.histogram(lm[np.isfinite(lm)], EDGES)[0]


def b1_bins(m, b1):
    lm = np.log10(np.where(m > 0, m, np.nan))
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        s = (lm >= lo) & (lm < hi) & np.isfinite(b1)
        n = int(s.sum())
        out.append([float(np.mean(b1[s])) if n >= NMIN else np.nan,
                    float(np.std(b1[s]) / np.sqrt(n)) if n >= NMIN else np.nan, n])
    return out


def cond(H, key):
    """per Mvir bin and ratio: q16, q50, q84, zero fraction, corr(z_y, z_c)"""
    Y = H[key]
    Yr = np.where(np.isfinite(Y), Y, mdpaint.ZLOW)
    Z = cpaint.nscores(H['lm'], np.column_stack([H['logc'], Yr]))
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        s = (H['lm'] >= lo) & (H['lm'] < hi)
        row = []
        for i in range(4):
            y = Y[s, i]
            f = np.isfinite(y)
            if s.sum() < NMIN or f.sum() < NMIN:
                row.append([np.nan] * 5)
                continue
            zz = Z[s][:, [0, 1 + i]]
            ok = np.all(np.isfinite(zz), axis=1)
            row.append([float(v) for v in np.quantile(y[f], [0.16, 0.5, 0.84])] + [float(1 - f.mean()),
                        float(np.corrcoef(zz[ok].T)[0, 1]) if ok.sum() > 10 else np.nan])
        out.append(row)
    return out


def one(fpm_dir, pkd_dir, s):
    F, P = read(fpm_dir, s, True), read(pkd_dir, s, False)
    R = {'snap': s, 'hosts_fpm': len(F['lm']), 'hosts_pkd': len(P['lm'])}
    for c in MD:
        nP = [max(int((P[c] > t).sum()), 1) for t in THR]
        R['abund_' + c] = [[int((F[c] > t).sum()) / n for t, n in zip(THR, nP)],
                           [int((F[c + '_fastpm'] > t).sum()) / n for t, n in zip(THR, nP)]]
        hp = mf(P[c])
        R['mf_' + c] = [(mf(F[c]) / np.maximum(hp, 1)).tolist(), (mf(F[c + '_fastpm']) / np.maximum(hp, 1)).tolist(),
                        hp.tolist()]
        R['b1_' + c] = [b1_bins(F[c], F['b1']), b1_bins(F[c + '_fastpm'], F['b1']), b1_bins(P[c], P['b1'])]
    R['cond_fpm'], R['cond_pkd'], R['cond_own'] = cond(F, 'Y'), cond(P, 'Y'), cond(F, 'Yown')
    return R


def text(R):
    L = []
    for r in R:
        s = r['snap']
        L.append('=== snap %d: hosts FastPM %d, pkdgrav3 %d' % (s, r['hosts_fpm'], r['hosts_pkd']))
        for c in MD:
            a, o = r['abund_' + c]
            L.append('abundance %-6s above 1e11..1e14, painted / pkd: %s   own / pkd: %s' % (
                c, ' '.join('%.3f' % v for v in a), ' '.join('%.3f' % v for v in o)))
        L.append('-- mass function FastPM / pkdgrav3 in bins of the SO mass (painted | own), bins with >= %d pkd hosts'
                 % NMIN)
        for c in MD:
            fp, fo, hp = r['mf_' + c]
            L.append('%-6s ' % c + ' '.join('%.2f:%.3f|%.3f' % (0.5 * (EDGES[j] + EDGES[j + 1]), fp[j], fo[j])
                                            for j in range(len(hp)) if hp[j] >= NMIN))
        L.append('-- mean b1 in bins of the SO mass: painted / own / pkdgrav3 (+- standard error of pkd)')
        for c in MD:
            bp, bo, bk = r['b1_' + c]
            L.append('%-6s ' % c + ' '.join('%.2f:%.3f/%.3f/%.3f(%.3f)' % (0.5 * (EDGES[j] + EDGES[j + 1]), bp[j][0],
                                                                         bo[j][0], bk[j][0], bk[j][1])
                                            for j in range(len(bk)) if np.isfinite(bk[j][0]) and bk[j][2] >= NMIN))
        L.append('-- chained ratios in bins of Mvir: pkd q16/q50/q84 zero corr_c | FastPM painted | FastPM own')
        for i, yn in enumerate(mdpaint.YN):
            L.append('  %s' % yn)
            for j in range(len(EDGES) - 1):
                k, f, o = r['cond_pkd'][j][i], r['cond_fpm'][j][i], r['cond_own'][j][i]
                if not np.isfinite(k[1]):
                    continue
                L.append('  %5.2f  %s | %s | %s' % (0.5 * (EDGES[j] + EDGES[j + 1]), *(
                    '%7.3f %7.3f %7.3f %.4f %5.2f' % tuple(x) for x in (k, f, o))))
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fpm-pq', required=True)
    ap.add_argument('--pkd-pq', required=True)
    ap.add_argument('--snaps', default='100,82,52,30')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    R = [one(a.fpm_pq, a.pkd_pq, int(s)) for s in a.snaps.split(',')]
    with open(a.out + '.json', 'w') as f:
        json.dump(R, f)
    t = text(R)
    with open(a.out + '.txt', 'w') as f:
        f.write(t + '\n')
    print(t)


if __name__ == '__main__':
    main()
