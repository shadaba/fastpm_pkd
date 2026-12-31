#!/usr/bin/env python3
"""LaTeX tables of the galaxy-level tests for the report (from gal_tests.py results; the numbers of plot_galtests.py).

  galtests_tables.py RESULTS.json OUT.tex [--pairs fpm:pkd,pkdtab:pkd] [--label direct]
Every entry is a full-box value with the octant-jackknife error of the ratio (or difference) formed per row.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_galtests import jk, band, centres, bisp_sets  # noqa: E402

NAMES = {'fpm': 'FastPM', 'pkdtab': 'pkdgrav3, M200b recipe', 'pkdpart': 'pkdgrav3, particle satellites',
         'fpmfit': 'FastPM, refitted HOD', 'pkdfit': 'pkdgrav3, refitted HOD'}
HODN = {'v5': 'v5', 'v01': 'v0.1'}


def fmt(v, e, nd=3):
    if not np.isfinite(v):
        return '--'
    return ('%.' + str(nd) + 'f') % v + r'\,{\scriptsize(%d)}' % int(round(e * 10 ** nd))


def fmtd(v, e, nd=3):
    if not np.isfinite(v):
        return '--'
    return '$' + ('%+.' + str(nd) + 'f') % v + r'$\,{\scriptsize(%d)}' % int(round(e * 10 ** nd))


def br(A, P, key, x, lo, hi, w=None):
    a = band(np.asarray(A[key], float), x, lo, hi, w)
    p = band(np.asarray(P[key], float), x, lo, hi, w)
    return jk(a / p)


def bd(A, P, key, norm, x, lo, hi, w=None):
    a = band(np.asarray(A[key], float) - np.asarray(P[key], float), x, lo, hi, w)
    p = band(np.asarray(P[norm], float), x, lo, hi, w)
    return jk(a / p)


def tables(R, pairs, label, note=''):
    S = R['stats']
    ths = ['%g' % t for t in R['thresholds']]
    k, nm = np.asarray(R['k']), np.asarray(R['nmodes'])
    rp, s = centres(R['RP_EDGES']), centres(R['S_EDGES'])
    tri, kc, eq, sq = bisp_sets(R)
    out = []
    w = out.append
    # abundance
    w(r'\begin{table}[h]\centering\small')
    w(r'\caption{Galaxy numbers at $z=0.2013$: pkdgrav3 counts and satellite fractions, and the ratios to them.%s}'
      r'\label{tab:gabund%s}' % (note, label))
    cols = ' & '.join(r'\multicolumn{2}{c}{%s}' % NAMES[a] for a, _ in pairs)
    w(r'\fitwidth{\begin{tabular}{ll rr ' + 'cc' * len(pairs) + '}')
    w(r'\toprule')
    w(r'HOD & $M_r<$ & $N_P$ & $f_{\rm sat,P}$ & ' + cols + r'\\')
    w(' & & & & ' + ' & '.join(r'$N/N_P$ & $f_{\rm sat}/f_{\rm sat,P}$' for _ in pairs) + r'\\')
    w(r'\midrule')
    for h in ('v5', 'v01'):
        for t in ths:
            P = S['pkd_' + h][t]
            row = [HODN[h] if t == ths[0] else '', '$%s$' % t, '{:,}'.format(P['N']).replace(',', r'\,'),
                   '%.3f' % P['fsat']]
            for a, _ in pairs:
                A = S['%s_%s' % (a, h)][t]
                row += ['%.3f' % (A['N'] / P['N']), '%.3f' % (A['fsat'] / P['fsat'])]
            w(' & '.join(row) + r'\\')
    w(r'\bottomrule\end{tabular}}\end{table}')
    # two-point
    kb = ((0.0, 0.1), (0.3, 0.6), (0.6, 1.01))
    for h in ('v5', 'v01'):
        w(r'\begin{table}[h]\centering\small')
        w(r'\caption{Two-point statistics, HOD %s: ratios to pkdgrav3 in bands of $k$ [$\hMpc$], $r_p$ and $s$ '
          r'[$\Mpch$] (jackknife error of the last digits in brackets). $\Delta P_2/P_0=(P_2-P_{2,P})/P_{0,P}$ '
          r'at $0.2<k<0.4$.%s}\label{tab:g2pt%s%s}' % (HODN[h], note, h, label))
        w(r'\fitwidth{\begin{tabular}{ll ccc cc ccc c c}')
        w(r'\toprule')
        w(r' & & \multicolumn{3}{c}{$P_0$, real space} & \multicolumn{2}{c}{$P_0$, redshift space} & '
          r'\multicolumn{3}{c}{$w_p(r_p)$} & $\xi_0(s)$ & $\Delta P_2/P_0$\\')
        w(r'mock & $M_r<$ & $k<0.1$ & 0.3--0.6 & 0.6--1 & $k<0.1$ & 0.3--0.6 & 0.05--0.5 & 0.5--2 & 10--25 & '
          r'5--20 & 0.2--0.4\\')
        w(r'\midrule')
        for a, _ in pairs:
            for t in ths:
                A, P = S['%s_%s' % (a, h)][t], S['pkd_' + h][t]
                row = [NAMES[a] if t == ths[0] else '', '$%s$' % t]
                row += [fmt(*br(A, P, 'P0_real', k, lo, hi, nm)) for lo, hi in kb]
                row += [fmt(*br(A, P, 'P0_rsd', k, lo, hi, nm)) for lo, hi in kb[:2]]
                row += [fmt(*br(A, P, 'wp_real', rp, lo, hi)) for lo, hi in ((0.05, 0.5), (0.5, 2.0), (10.0, 25.1))]
                row += [fmt(*br(A, P, 'xi0_rsd', s, 5.0, 20.0))]
                row += [fmtd(*bd(A, P, 'P2_rsd', 'P0_rsd', k, 0.2, 0.4, nm))]
                w(' & '.join(row) + r'\\')
            if a != pairs[-1][0]:
                w(r'\midrule')
        w(r'\bottomrule\end{tabular}}\end{table}')
    # higher order and response
    radii = np.asarray(R['RADII'], float)
    for h in ('v5', 'v01'):
        w(r'\begin{table}[h]\centering\small')
        w(r'\caption{Higher-order statistics and the response, HOD %s: ratios to pkdgrav3. $Q$: mean over the '
          r'equilateral triangles and over all 131; counts in spheres of radius $R$ [$\Mpch$]; response '
          r'$d\ln P/d\delta_L$ in $4^3$ sub-boxes of $50\Mpch$.%s}\label{tab:gho%s%s}' % (HODN[h], note, h, label))
        w(r'\fitwidth{\begin{tabular}{ll cc ccc cc cc}')
        w(r'\toprule')
        w(r' & & \multicolumn{2}{c}{$Q$} & $\bar\xi_2$ & \multicolumn{2}{c}{$S_3$} & \multicolumn{2}{c}{$S_4$} & '
          r'\multicolumn{2}{c}{response}\\')
        w(r'mock & $M_r<$ & equil. & all & $R=8$ & $R=4$ & $R=8$ & $R=4$ & $R=8$ & $k<0.3$ & 0.3--1\\')
        w(r'\midrule')
        for a, _ in pairs:
            for t in ths:
                A, P = S['%s_%s' % (a, h)][t], S['pkd_' + h][t]
                QA, QP = np.asarray(A['Q'], float), np.asarray(P['Q'], float)
                row = [NAMES[a] if t == ths[0] else '', '$%s$' % t, fmt(*jk(QA[:, eq].mean(1) / QP[:, eq].mean(1))),
                       fmt(*jk(QA.mean(1) / QP.mean(1)))]
                for R_, col in ((8.0, 1), (4.0, 4), (8.0, 4), (4.0, 5), (8.0, 5)):
                    ca, cp = np.asarray(A['cic']['%.1f' % R_], float), np.asarray(P['cic']['%.1f' % R_], float)
                    row.append(fmt(*jk(ca[:, col] / cp[:, col])))
                kk = np.asarray(A['resp']['4']['k'])
                for lo, hi in ((0.0, 0.3), (0.3, 1.01)):
                    row.append(fmt(*jk(band(A['resp']['4']['R'], kk, lo, hi) / band(P['resp']['4']['R'], kk, lo, hi))))
                w(' & '.join(row) + r'\\')
            if a != pairs[-1][0]:
                w(r'\midrule')
        w(r'\bottomrule\end{tabular}}\end{table}')
    # correlation
    X = R['cross']
    w(r'\begin{table}[h]\centering\small')
    w(r"\caption{Mode-by-mode correlation with pkdgrav3's galaxies (noise included) of the mocks of %s: $r$ in bands of "
      r'$k$ [$\hMpc$], and the correlation of the counts in spheres of radius $R$ [$\Mpch$].}\label{tab:gcorr%s}'
      % (NAMES[pairs[0][0]], label))
    w(r'\fitwidth{\begin{tabular}{ll cccc cccc cc}')
    w(r'\toprule')
    w(r' & & \multicolumn{4}{c}{real space} & \multicolumn{4}{c}{redshift space} & \multicolumn{2}{c}{counts}\\')
    w(r'HOD & $M_r<$ & $<0.1$ & 0.1--0.3 & 0.3--0.6 & 0.6--1 & $<0.1$ & 0.1--0.3 & 0.3--0.6 & 0.6--1 & $R=2$ & '
      r'$R=8$\\')
    w(r'\midrule')
    a = pairs[0][0]
    for h in ('v5', 'v01'):
        XX = X['%s_%s:pkd_%s' % (a, h, h)]
        F, P = S['%s_%s' % (a, h)], S['pkd_' + h]
        for t in ths:
            row = [HODN[h] if t == ths[0] else '', '$%s$' % t]
            for sp in ('real', 'rsd'):
                for lo, hi in ((0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)):
                    num = band(XX[t]['X_' + sp], k, lo, hi, nm)
                    den = np.sqrt(band(F[t]['raw_' + sp], k, lo, hi, nm) * band(P[t]['raw_' + sp], k, lo, hi, nm))
                    row.append('%.4f' % jk(num / den)[0])
            for R_ in (2.0, 8.0):
                row.append('%.4f' % jk(XX[t]['cell_corr']['%.1f' % R_])[0])
            w(' & '.join(row) + r'\\')
    w(r'\bottomrule\end{tabular}}\end{table}')
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    ap.add_argument('out')
    ap.add_argument('--pairs', default='fpm:pkd,pkdtab:pkd')
    ap.add_argument('--label', default='')
    ap.add_argument('--note', default='', help='sentence appended to every caption')
    a = ap.parse_args()
    R = json.load(open(a.results))
    pairs = [tuple(p.split(':')) for p in a.pairs.split(',')]
    with open(a.out, 'w') as f:
        f.write(tables(R, pairs, a.label, (' ' + a.note) if a.note else ''))


if __name__ == '__main__':
    main()
