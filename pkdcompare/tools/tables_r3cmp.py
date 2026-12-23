#!/usr/bin/env python3
"""LaTeX tables for the notes from the r3 comparison (job cmp2048): FastPM L200N2048 r3 against pkdgrav3 r3.

Writes notes/tab_r3cmp.tex (input by notes.tex) with the tables
  matter      P_F / P_P and r(k) of the 0.8 % subsample (same IDs), particle velocities (pk.json);
  hmf         host count ratios per 0.5 dex, calibrated and FastPM's own Mvir (halo.json);
  props       median FastPM / pkdgrav3 ratio of halo properties per mass bin (cmp.json of cmp_otf_parquet.py);
  match       matched hosts: fractions, mass and c agreement, offsets (halo.json);
  bias        large-scale bias ratio per Mvir bin and for abundance-matched samples (halo.json);
  split       secondary bias: mean b1 top minus bottom quartile of c and of alpha (halo.json).
usage: python3 tables_r3cmp.py [results/prod2048] [notes/tab_r3cmp.tex]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'results', 'prod2048')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'notes', 'tab_r3cmp.tex')


def at(o, key, k0):
    k = np.asarray(o['k'], float)
    i = int(np.argmin(np.abs(np.log(k / k0))))
    return np.asarray(o[key], float)[i]


def f3(x, f='%.3f'):
    return (f % x) if x is not None and np.isfinite(x) else '--'


def matter(P):
    rows = []
    for o in sorted([s for s in P['steps'] if 'error' not in s], key=lambda s: -s['z']):
        v = o['vel']
        r = [f3(o['z'], '%.2f')] + [f3(at(o, 'ratio', k)) for k in (0.1, 0.3, 1.0, 2.0, 5.0)]
        r += [f3(at(o, 'r', k), '%.4f') for k in (1.0, 5.0)]
        r += [f3(v['rms_vF'] / v['rms_vP']), f3(v['corr']), f3(v['rms_dx_kpc'], '%.0f')]
        rows.append(' & '.join(r) + r' \\')
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{Matter: FastPM against pkdgrav3 for the same 0.8\% of the particles (68.7 million), CIC on $1024^3$,'
        r' Poisson noise removed. Velocities: rms $|v|$ ratio and correlation of the particle velocities; $|\Delta x|$:'
        r' rms position difference. Tool \code{pk_pkc.py}.}\label{tab:r3matter}',
        r'\fitwidth{\begin{tabular}{lccccccccccc}\toprule',
        r'$z$ & \multicolumn{5}{c}{$P_F/P_P$ at $k$ [$h$/Mpc]} & \multicolumn{2}{c}{$r(k)$} & '
        r'$v_F/v_P$ & corr($v$) & $|\Delta x|$ \\',
        r' & 0.1 & 0.3 & 1 & 2 & 5 & $k=1$ & $k=5$ & & & [kpc/$h$] \\\midrule'] + rows + [
        r'\bottomrule\end{tabular}}', r'\end{table}'])


HB = [(10.0, 10.5), (10.5, 11.0), (11.0, 11.5), (11.5, 12.0), (12.0, 13.0), (13.0, 14.0), (14.0, 15.0)]


def counts(r, key, lo, hi):
    e = np.asarray(r['hmf']['edges'])
    s = (e[:-1] >= lo - 1e-9) & (e[:-1] < hi - 1e-9)
    return float(np.sum(np.asarray(r['hmf'][key])[s]))


def hmf(H):
    rows = []
    for r in sorted([s for s in H['snaps'] if 'error' not in s], key=lambda s: s['z']):
        for key, lab in (('F', 'calibrated'), ('F_own', 'own')):
            cells = []
            for lo, hi in HB:
                nP = counts(r, 'P', lo, hi)
                cells.append('--' if nP < 20 else '%.3f' % (counts(r, key, lo, hi) / nP))
            rows.append(('%.2f' % r['z'] if key == 'F' else '') + ' & ' + lab + ' & ' + ' & '.join(cells) + r' \\')
    head = ' & '.join(r'$[%g,%g)$' % b for b in HB)
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{Host counts, FastPM over pkdgrav3, in bins of $\log_{10}M_\mathrm{vir}$ ($M_\odot/h$): the'
        r' calibrated mass of the tables and FastPM\textquotesingle s own. Poisson errors: 0.1\% at $10^{10}$, 2\% at'
        r' $10^{13}$, 7\% above $10^{14}$ ($z=0$). Tool \code{halo_cmp_pq.py}.}\label{tab:r3hmf}',
        r'\fitwidth{\begin{tabular}{ll' + 'c' * len(HB) + r'}\toprule',
        r'$z$ & $M_\mathrm{vir}$ & ' + head + r' \\\midrule'] + rows + [r'\bottomrule\end{tabular}}', r'\end{table}'])


PROPS = [('vmax', r'$V_\mathrm{max}$'), ('vrms', r'$v_\mathrm{rms}$'), ('Vpeak', r'$V_\mathrm{peak}$'),
         ('M200b', r'$M_\mathrm{200b}$'), ('M200c', r'$M_\mathrm{200c}$'), ('M500c', r'$M_\mathrm{500c}$'),
         ('Mpeak', r'$M_\mathrm{peak}$'), ('Spin_Bullock', r'$\lambda_\mathrm{B}$'),
         ('Xoff_Rvir', r'$X_\mathrm{off}/R_\mathrm{vir}$'), ('Voff', r'$V_\mathrm{off}$'),
         ('rhalf_Rvir', r'$r_{1/2}/R_\mathrm{vir}$')]
PB = [10.5, 12.0, 13.5]


def props(C):
    idx = {(r['snap'], r['col'], r['lo']): r for r in C}
    snaps = (100, 52, 20)
    rows = []
    for c, lab in PROPS:
        cells = []
        for s in snaps:
            for lo in PB:
                r = idx.get((s, c, lo))
                cells.append('%.2f' % r['ratio'] if r and r.get('ratio') is not None else '--')
        rows.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    zz = {100: '0', 52: '0.79', 20: '2.82'}
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{Median FastPM over median pkdgrav3 per $\log_{10}M_\mathrm{vir}$ bin (0.5 dex wide, starting at the'
        r' value given), hosts only. FastPM\textquotesingle s $M_\mathrm{vir}$, $R_\mathrm{vir}$, $r_s$ are calibrated'
        r' and agree by construction (within 2\%); these are not. Tool \code{cmp_otf_parquet.py} (job 2539705),'
        r' \code{results/prod2048/cmp.log}.}\label{tab:r3props}',
        r'\fitwidth{\begin{tabular}{l' + 'c' * 9 + r'}\toprule',
        ' & ' + ' & '.join(r'\multicolumn{3}{c}{$z=%s$}' % zz[s] for s in snaps) + r' \\',
        r'$\log_{10}M_\mathrm{vir}$ & ' + ' & '.join(['10.5', '12', '13.5'] * 3) + r' \\\midrule'] + rows + [
        r'\bottomrule\end{tabular}}', r'\end{table}'])


def match(H, snaps=(100, 52, 20)):
    rows = []
    for r in [s for s in H['snaps'] if 'error' not in s and s['snap'] in snaps]:
        first = True
        for m in r['match']:
            if m is None or m['n_P'] < 100:
                continue
            g = lambda k, i=1: (('%.3f' % m[k][i]) if m.get(k) else '--')  # noqa: E731
            rows.append(' & '.join([('%.2f' % r['z']) if first else '', '%.1f' % m['lo'], '%.2f' % m['matched'],
                                    '%.2f' % m['matched_1R'], '%.2f' % m['matched_F'],
                                    '%+.3f' % m['Mvir'][0], g('Mvir'), '%+.3f' % m['Mvir_own'][0],
                                    f3(m['sp_c'], '%.2f'), f3(m['sp_c_own'], '%.2f'), '%+.3f' % m['vmax'][0],
                                    '%.2f' % m['off_Rvir'][0], '%.2f' % m['dv_rel']]) + r' \\')
            first = False
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{Hosts matched halo by halo. Per pkdgrav3 $\log_{10}M_\mathrm{vir}$ bin (from the value given):'
        r' fraction of pkdgrav3 hosts with a FastPM host within $0.5R_\mathrm{vir}$ (and $1R_\mathrm{vir}$) and mass'
        r' ratio in $[1/2,2]$, the same for FastPM hosts; median and 16--84\% half-width of'
        r' $\log_{10}M_F/M_P$ (calibrated), median for FastPM\textquotesingle s own mass; Spearman correlation at fixed'
        r' mass of $\log c$ (painted, own) with pkdgrav3; median $\log_{10}V_{\max,F}/V_{\max,P}$; median centre'
        r' offset in $R_\mathrm{vir}$; rms $|v_F-v_P|/$rms$|v_P|$ of the bulk (core) velocities.}\label{tab:r3match}',
        r'\fitwidth{\begin{tabular}{llccccccccccc}\toprule',
        r'$z$ & $\log M$ & $f_P$ & $f_P(1R)$ & $f_F$ & $\Delta\log M$ & width & own & $\rho_s(c)$ & $\rho_s(c_\mathrm{own})$'
        r' & $\Delta\log V_{\max}$ & offset & $\Delta v$ \\\midrule'] + rows + [r'\bottomrule\end{tabular}}',
        r'\end{table}'])


def bias(H, snaps=(100, 52, 20)):
    rows = []
    for r in [s for s in H['snaps'] if 'error' not in s and s['snap'] in snaps]:
        first = True
        am = {m['thr']: m for m in r['abundance']}
        for c in r['clustering']:
            s = c['summary']
            if s is None or c['spec']['nP'] < 100:
                continue
            a = am.get(c['lo'])
            sa = a['summary'] if a else None
            si = c.get('summary_iso')
            rows.append(' & '.join([('%.2f' % r['z']) if first else '', '%.1f' % c['lo'], '%d' % c['spec']['nP'],
                                    '%.3f' % s['bP_0.1'], '%.3f' % s['bratio_0.1'], '%.3f' % s['bratio_0.2'],
                                    f3(si['bratio_0.1'] if si else None), f3(sa['bratio_0.1'] if sa else None),
                                    '%.3f' % s['autoratio_0.2'], '%.4f' % s['rFP_0.2'], '%.3f' % s['s0ratio_0.2'],
                                    '%.3f' % s['s2ratio_0.2']]) + r' \\')
            first = False
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{Halo clustering per calibrated $\log_{10}M_\mathrm{vir}$ bin (0.5 dex from the value given; last:'
        r' 14--15): pkdgrav3 hosts and bias $b_P=\sum P_{hm}/\sum P_{mm}$ over $k<0.1\,h$/Mpc; ratio $b_F/b_P$ over'
        r' $k<0.1$ and $k<0.2$, for hosts not inside a larger host\textquotesingle s $R_\mathrm{vir}$, and for the'
        r' $N$ most massive FastPM hosts with $N$ the pkdgrav3 count above the bin edge (abundance matched);'
        r' $P_{hh}$ ratio ($k<0.2$, noise removed); raw cross-correlation of the two catalogues ($k<0.2$; 1 for'
        r' identical catalogues); redshift-space monopole and quadrupole ratios ($k<0.2$).}\label{tab:r3bias}',
        r'\fitwidth{\begin{tabular}{llcccccccccc}\toprule',
        r'$z$ & $\log M$ & $N_P$ & $b_P$ & $b_F/b_P$ & ($k<0.2$) & not nested & ab.\ matched & $P_{hh}$ & $r_{FP}$'
        r' & $P_0^s$ & $P_2^s$ \\\midrule'] + rows + [r'\bottomrule\end{tabular}}', r'\end{table}'])


def decomp(H, snaps=(100, 52, 20)):
    """Mean per-halo b1 of all hosts = matched part + unmatched part, in each code; 'share' is the fraction of
    the FastPM excess that goes away if FastPM had pkdgrav3's unmatched fraction (its own b1 means kept)."""
    rows = []
    for r in [s for s in H['snaps'] if 'error' not in s and s['snap'] in snaps]:
        first = True
        for m, b in zip(r['match'], r['b1_bins']):
            if not m or m['n_P'] < 1000:
                continue
            bF, nF = b['F'][0], b['F'][2]
            bP, nP = b['P'][0], b['P'][2]
            buF, fuF = m['b1_unmatched_F'][0], m['b1_unmatched_F'][2] / nF
            buP, fuP = m['b1_unmatched_P'][0], m['b1_unmatched_P'][2] / nP
            bmF = (bF - fuF * buF) / (1 - fuF)
            bmP = (bP - fuP * buP) / (1 - fuP)
            bFsame = (1 - fuP) * bmF + fuP * buF
            share = (bF - bFsame) / (bF - bP) if abs(bF - bP) > 0.01 * bP else float('nan')
            rows.append(' & '.join([('%.2f' % r['z']) if first else '', '%.1f' % m['lo'], '%.3f' % (bF / bP),
                                    '%.4f' % (b['pairs_F'][0] / b['pairs_P'][0]), '%.3f' % fuF, '%.3f' % fuP,
                                    '%.2f' % buF, '%.2f' % buP, '%.3f' % (bmF / bmP), '%.3f' % (bFsame / bP),
                                    f3(share, '%.2f')]) + r' \\')
            first = False
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{Where the bias excess sits. Per calibrated $\log_{10}M_\mathrm{vir}$ bin (0.5 dex from the value'
        r' given; each code binned by its own mass): ratio of mean per-halo $b_1$ of all hosts; the same for matched'
        r' pairs (both binned by pkdgrav3 mass); fraction $f_u$ of hosts without a counterpart within'
        r' $0.5R_\mathrm{vir}$ and their mean $b_1$; ratio of the matched hosts\textquotesingle\ mean $b_1$;'
        r' the all-host ratio if FastPM had pkdgrav3\textquotesingle s $f_u$; share of the excess that this removes.}'
        r'\label{tab:r3decomp}',
        r'\fitwidth{\begin{tabular}{llccccccccc}\toprule',
        r'$z$ & $\log M$ & $\bar b_F/\bar b_P$ & pairs & $f_{u,F}$ & $f_{u,P}$ & $\bar b_{u,F}$ & $\bar b_{u,P}$ &'
        r' matched & same $f_u$ & share \\\midrule'] + rows + [r'\bottomrule\end{tabular}}', r'\end{table}'])


SPL = [('P_c', r'pkdgrav3, $c$'), ('F_c', r'FastPM, painted $c$'), ('F_c_own', r'FastPM, own $c$'),
       ('pair_P_c', r'pairs: pkdgrav3 $c$'), ('pair_F_c', r'pairs: FastPM painted $c$'),
       ('unmatched_P_c', r'pkdgrav3 hosts without a FastPM match, $c$'),
       ('P_alpha', r'pkdgrav3, $\alpha$'), ('F_alpha', r'FastPM, $\alpha$')]


def split(H, snaps=(100, 52, 30)):
    out = []
    for r in [s for s in H['snaps'] if 'error' not in s and s['snap'] in snaps]:
        sec = r['secondary']
        rows = []
        for key, lab in SPL:
            rows.append(lab + ' & ' + ' & '.join(('$%+.3f\\pm%.3f$' % (x['d'], x['err'])) if x else '--'
                                                 for x in sec[key]) + r' \\')
        out.append(r'\multicolumn{%d}{l}{$z=%.2f$ (output %d)} \\\midrule' % (1 + len(sec['bins']), r['z'], r['snap']))
        out += rows
        out.append(r'\midrule')
    bins = ' & '.join(r'$[%g,%g)$' % tuple(b) for b in H['ABB'])
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{Secondary bias: mean per-halo $b_1$ (production estimator, $k<0.1\,h$/Mpc) of the top minus the'
        r' bottom quartile of $c$ or of $\alpha$ (at $4R_\mathrm{200b}/\sqrt5$) in each $\log_{10}M_\mathrm{vir}$ bin;'
        r' errors from 200 bootstrap resamples of the halos (they omit the shared large-scale modes). Pairs:'
        r' matched hosts, binned by pkdgrav3 mass, with pkdgrav3\textquotesingle s $b_1$.}\label{tab:r3split}',
        r'\fitwidth{\begin{tabular}{l' + 'c' * len(H['ABB']) + r'}\toprule',
        r'catalogue & ' + bins + r' \\\midrule'] + out[:-1] + [r'\bottomrule\end{tabular}}', r'\end{table}'])


def main():
    parts = []
    pk = os.path.join(RES, 'cmp2048', 'pk.json')
    if os.path.exists(pk):
        parts.append(matter(json.load(open(pk))))
    hj = os.path.join(RES, 'cmp2048', 'halo.json')
    H = json.load(open(hj)) if os.path.exists(hj) else None
    if H:
        parts.append(hmf(H))
    cj = os.path.join(RES, 'cmp.json')
    if os.path.exists(cj):
        parts.append(props(json.load(open(cj))))
    if H:
        parts += [match(H), bias(H), decomp(H), split(H)]
    open(OUT, 'w').write('% generated by tools/tables_r3cmp.py from results/prod2048 -- do not edit\n'
                         + '\n\n'.join(parts) + '\n')
    print('wrote', OUT, len(parts), 'tables')


if __name__ == '__main__':
    main()
