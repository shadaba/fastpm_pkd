#!/usr/bin/env python3
"""LaTeX tables for the notes from the r3 comparison (job cmp2048): FastPM L200N2048 r3 against pkdgrav3 r3.

Writes notes/tab_r3cmp.tex (input by notes.tex) with the tables
  matter      P_F / P_P and r(k) of the 0.8 % subsample (same IDs), particle velocities (pk.json);
  hmf         host count ratios per 0.5 dex, calibrated and FastPM's own Mvir (halo.json);
  props       median FastPM / pkdgrav3 ratio of halo properties per mass bin (cmp.json of cmp_otf_parquet.py);
  match       matched hosts: fractions, mass and c agreement, offsets (halo.json);
  bias        large-scale bias ratio per Mvir bin and for abundance-matched samples (halo.json);
  split       secondary bias: mean b1 top minus bottom quartile of c and of alpha (halo.json);
  cam         mean b1 ratio for environment-conditional mass maps and host rules (cam/<tag>/cam.json);
  camk        bias ratio in two k bands for FastPM mass variants (cam/cmp2048_<tag>/halo.json);
  camsplit    c and alpha splits for those variants;
  twin        L50N512 twins, maps fitted on the other seed (cam/twin_8/twin.json);
  twinhost    L50N512 twins, host rule at f x calibrated Rvir (cam/twin_host/twin.json).
The last five go to notes/tab_r3cam.tex (sec:r3cam).
usage: python3 tables_r3cmp.py [results/prod2048] [notes/tab_r3cmp.tex]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'results', 'prod2048')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'notes', 'tab_r3cmp.tex')



def jload(path):
    with open(path) as f:
        return json.load(f)


def wtext(path, text):
    with open(path, 'w') as f:
        f.write(text)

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


# ---------------------------------------------------------------- environment-conditional mass maps (sec:r3cam)
CAMV = [(r'$b_1$ map', os.path.join(RES, 'cam', 'cmp2048_camb1', 'halo.json')),
        (r'$\delta_R$ map, $R=4\Mpch$', os.path.join(RES, 'cam', 'cmp2048_camf4', 'halo.json')),
        (r'host rule at $1.25R_\mathrm{vir}$, mass only', os.path.join(RES, 'cam', 'cmp2048_h125am', 'halo.json'))]
CAM_MB = [(10.5, 11.0), (11.0, 11.5), (11.5, 12.0), (12.0, 12.5), (12.5, 13.0)]


def _row(rows, lo):
    for x in rows:
        if abs(x['lo'] - lo) < 1e-6 and 'bratio' in x:
            return x
    return None


def _halves(ch):
    """inverse-variance mean of the two out-of-sample halves, per mass bin"""
    a, b = (ch[k]['cam'] for k in ch if k != 'all')
    out = []
    for x, y in zip(a, b):
        if 'bratio' not in x or 'bratio' not in y:
            out.append(dict(lo=x['lo']))
            continue
        w1, w2 = x['berr'] ** -2, y['berr'] ** -2
        out.append(dict(lo=x['lo'], bratio=(w1 * x['bratio'] + w2 * y['bratio']) / (w1 + w2),
                        berr=(w1 + w2) ** -0.5))
    return out


def cam_env(C, snaps=(100, 52, 20)):
    """mean per-halo b1 F/P per mass bin for the mass maps of cam_mass.py (C: TAG -> cam.json)"""
    T = C['test2']
    var = [(r'mass only, L50 twin map (tables)', lambda s: s['envs']['b1']['checks']['all']['tables']),
           (r'mass only, fitted on r3', lambda s: s['envs']['b1']['checks']['all']['am']),
           (r'$\delta$ at $4R_\mathrm{200b}$', lambda s: s['envs']['e4']['checks']['all']['cam']),
           (r'$\delta$ at $8R_\mathrm{200b}$', lambda s: s['envs']['e8']['checks']['all']['cam']),
           (r'$\delta_R$, $R=2\Mpch$', lambda s: s['envs']['f2']['checks']['all']['cam']),
           (r'$\delta_R$, $R=4\Mpch$', lambda s: s['envs']['f4']['checks']['all']['cam']),
           (r'$\delta_R$, $R=8\Mpch$', lambda s: s['envs']['f8']['checks']['all']['cam']),
           (r'$b_1$ ($k<0.1$)', lambda s: s['envs']['b1']['checks']['all']['cam']),
           (r'$b_1$, out of sample (halves)', lambda s: _halves(s['envs']['b1']['checks']))]
    hr = [(r'host rule at $R_\mathrm{vir}$, mass only', 'hostcal'),
          (r'host rule at $1.25R_\mathrm{vir}$, mass only', 'hostcal125')]
    out = []
    for snap in snaps:
        st = [x for x in T['snaps'] if x['snap'] == snap][0]
        z = {100: 0.0, 52: 0.794, 20: 2.823}.get(snap)
        out.append(r'\multicolumn{%d}{l}{$z=%.2f$ (output %d; error of the mass-only row: %s)} \\\midrule'
                   % (1 + len(CAM_MB), z, snap, ', '.join(f3(_row(var[1][1](st), lo)['berr'], '%.3f')
                                                          if _row(var[1][1](st), lo) else '--' for lo, _ in CAM_MB)))
        for lab, f in var:
            rows = f(st)
            out.append(lab + ' & ' + ' & '.join(f3(_row(rows, lo)['bratio']) if _row(rows, lo) else '--'
                                               for lo, _ in CAM_MB) + r' \\')
        for lab, tag in hr:
            if tag in C:
                sh = [x for x in C[tag]['snaps'] if x['snap'] == snap][0]
                rows = sh['envs']['b1']['checks']['all']['am']
                n = sh['host_rule']
                out.append(lab + r' (%.1f\%% fewer hosts)' % (100 * (1 - n['hosts_rule'] / n['hosts_table'])) + ' & '
                           + ' & '.join(f3(_row(rows, lo)['bratio']) if _row(rows, lo) else '--' for lo, _ in CAM_MB)
                           + r' \\')
        out.append(r'\midrule')
    bins = ' & '.join(r'$[%g,%g)$' % b for b in CAM_MB)
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{Mean per-halo $b_1$ of FastPM hosts over that of pkdgrav3 hosts in bins of FastPM\textquotesingle s'
        r' mapped mass, for host mass maps conditional on an environment variable (\code{tools/cam_mass.py}: abundance'
        r' matching in 8 quantile bins of the variable). $\delta$ at $nR_\mathrm{200b}$ from the vahc tables;'
        r' $\delta_R$ in a Gaussian of $R$ from each code\textquotesingle s particles; $b_1$ the per-halo'
        r' large-scale bias ($k<0.1\,h$/Mpc). Out of sample: fitted on one half of the box, checked on the other.'
        r' Host rule: FastPM hosts re-selected with the calibrated $R_\mathrm{vir}$ (times 1.25), then a'
        r' mass-only map. All but the first row are fitted on r3 itself.}\label{tab:r3cam}',
        r'\fitwidth{\begin{tabular}{l' + 'c' * len(CAM_MB) + r'}\toprule',
        r'FastPM mass & ' + bins + r' \\\midrule'] + out[:-1] + [r'\bottomrule\end{tabular}}', r'\end{table}'])


KB = [(0.0, 0.1), (0.1, 0.3), (0.3, 1.0)]


def _kband(s, c, lo, hi):
    k, n = np.asarray(s['k']), np.asarray(s['nmodes'])
    bF = np.asarray(c['spec']['P_Fm']) / np.asarray(s['matter']['FF'])
    bP = np.asarray(c['spec']['P_Pm']) / np.asarray(s['matter']['PP'])
    m = (k >= lo) & (k < hi)
    return (bF[m] * n[m]).sum() / (bP[m] * n[m]).sum()


def cam_k(HV, snaps=(100, 52, 20), nmb=4):
    """bias ratio from the halo-matter cross power in two k bands for FastPM mass variants (HV: [(label, halo.json)])"""
    out = []
    for snap in snaps:
        first = True
        S = [[x for x in H['snaps'] if x['snap'] == snap][0] for _, H in HV]
        for i in range(nmb):
            cells = []
            for lo, hi in KB:
                cells += [f3(_kband(s, s['clustering'][i], lo, hi)) for s in S]
            c = S[0]['clustering'][i]
            out.append(' & '.join([('%.2f' % S[0]['z']) if first else '', '%.1f' % c['lo']] + cells) + r' \\')
            first = False
        out.append(r'\midrule')
    labs = [l for l, _ in HV]
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{Bias ratio $b_F/b_P$ with $b=P_{hm}/P_{mm}$ of each code, mode-weighted over three $k$ bands'
        r' ($h$/Mpc), per 0.5-dex bin of mapped mass, for the FastPM mass variants: ' +
        '; '.join('(%s) %s' % (chr(97 + j), l) for j, l in enumerate(labs)) + r'.}\label{tab:r3camk}',
        r'\fitwidth{\begin{tabular}{ll' + 'c' * (len(HV) * len(KB)) + r'}\toprule',
        r' & & ' + ' & '.join(r'\multicolumn{%d}{c}{$%s$}' % (len(HV), t)
                              for t in ('k<0.1', r'0.1\le k<0.3', r'0.3\le k<1'))
        + r' \\',
        r'$z$ & $\log M$ & ' + ' & '.join('(%s)' % chr(97 + j) for _ in KB for j in range(len(HV)))
        + r' \\\midrule'] + out[:-1] + [r'\bottomrule\end{tabular}}', r'\end{table}'])


def cam_split(HV, snaps=(100, 52)):
    """c and alpha splits (mean b1 top minus bottom quartile) for the FastPM mass variants and pkdgrav3"""
    out = []
    for snap in snaps:
        S = [[x for x in H['snaps'] if x['snap'] == snap][0] for _, H in HV]
        sec0 = S[0]['secondary']
        out.append(r'\multicolumn{%d}{l}{$z=%.2f$ (output %d)} \\\midrule' % (1 + len(sec0['bins']), S[0]['z'], snap))
        for key, lab in (('c', 'c'), ('alpha', r'\alpha')):
            out.append(r'$%s$, pkdgrav3 & ' % lab + ' & '.join(r'$%+.3f\pm%.3f$' % (x['d'], x['err'])
                                                         for x in sec0['P_' + key]) + r' \\')
            for (l, _), s in zip(HV, S):
                out.append(r'$%s$, %s & ' % (lab, l) + ' & '.join('$%+.3f$' % x['d'] for x in s['secondary']['F_' + key])
                           + r' \\')
        out.append(r'\midrule')
    bins = ' & '.join(r'$[%g,%g)$' % tuple(b) for b in HV[0][1]['ABB'])
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{Secondary bias (mean $b_1$ of the top minus the bottom quartile of painted $c$ or of $\alpha$) for'
        r' the FastPM mass variants of Table~\ref{tab:r3camk}; FastPM errors as pkdgrav3\textquotesingle s.}'
        r'\label{tab:r3camsplit}',
        r'\fitwidth{\begin{tabular}{l' + 'c' * len(HV[0][1]['ABB']) + r'}\toprule',
        r'split, catalogue & ' + bins + r' \\\midrule'] + out[:-1] + [r'\bottomrule\end{tabular}}', r'\end{table}'])


def cam_twin(T):
    """L50N512 twins: mass maps fitted on one seed, applied to the other (cam_twin.py)"""
    lab = dict(am='mass only', cam=r'$b_1$ map', cam_in=r'$b_1$ map, in sample')
    out = []
    for t, tl in (('seed 2 (fit on 1)', 'seed 2, maps from seed 1'), ('seed 1 (fit on 2)', 'seed 1, maps from seed 2')):
        for v in ('am', 'cam', 'cam_in'):
            cells = []
            for s in T['snaps'] + [None]:
                ss = T['snaps'] if s is None else [s]
                r = np.array([[x['bratio'], x['berr']] for q in ss for x in q['envs']['b1'][t][v][1:4]])
                w = r[:, 1] ** -2
                cells.append(r'$%.3f\pm%.3f$' % ((r[:, 0] * w).sum() / w.sum(), w.sum() ** -0.5))
            out.append('%s, %s & ' % (tl, lab[v]) + ' & '.join(cells) + r' \\')
        out.append(r'\midrule')
    zs = {100: 0.0, 52: 0.79, 20: 2.82}
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{L50N512 twins (seeds 63048 and 114160): mean per-halo $b_1$ ratio FastPM/pkdgrav3 over'
        r' $10^{10.5}$--$10^{12}$ (inverse-variance mean of three 0.5-dex bins), with maps fitted on the other seed'
        r' (\code{tools/cam_twin.py}, 8 bins of $b_1$).}\label{tab:r3twin}',
        r'\fitwidth{\begin{tabular}{lcccc}\toprule',
        r'seed, FastPM mass & ' + ' & '.join('$z=%.2f$' % zs[s['snap']] for s in T['snaps']) + r' & all \\\midrule']
        + out[:-1] + [r'\bottomrule\end{tabular}}', r'\end{table}'])


def twin_host(T):
    """L50N512 twins, host rule at f x calibrated Rvir with maps from the other seed (cam_twin.py --host-rfac)"""
    fs = sorted({float(f) for s in T['snaps'] for f in s['rule']})
    zs = {100: 0.0, 52: 0.79, 20: 2.82}
    out = []
    for f in fs:
        cells = []
        for s in T['snaps']:
            r = s['rule'].get(str(f)) or s['rule'].get('%g' % f) or s['rule'].get(repr(f))
            for t in ('seed 2 (fit on 1)', 'seed 1 (fit on 2)'):
                x = np.array([[q['bratio'], q['berr']] for q in r[t]['check'][1:4] if 'bratio' in q])
                w = x[:, 1] ** -2
                cells.append('%.3f' % ((x[:, 0] * w).sum() / w.sum()))
        out.append('%.2f & ' % f + ' & '.join(cells) + r' \\')
    head = ' & '.join(r'\multicolumn{2}{c}{$z=%.2f$}' % zs[s['snap']] for s in T['snaps'])
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{L50N512 twins, host rule at $f$ times the calibrated $R_\mathrm{vir}$, with the mass map fitted on'
        r' the other seed under the same rule (\code{cam_twin.py --host-rfac}): mean per-halo $b_1$ ratio FastPM/pkdgrav3'
        r' over $10^{10.5}$--$10^{12}$ (inverse-variance mean of three 0.5-dex bins; error about 0.02) for seed'
        r' 114160 (maps from seed 63048) and seed 63048 (maps from seed 114160).}\label{tab:r3twinhost}',
        r'\fitwidth{\begin{tabular}{l' + 'cc' * len(T['snaps']) + r'}\toprule',
        r' & ' + head + r' \\',
        r'$f$ & ' + ' & '.join(['seed 2', 'seed 1'] * len(T['snaps'])) + r' \\\midrule']
        + out + [r'\bottomrule\end{tabular}}', r'\end{table}'])


PKBV = [('tables', 'tables'), ('cal rule', 'hc'), ('cap 1.25', 'cap125')]   # (label, results/prod2048/pkbins/<dir>)
# of halo_pk_bins.py runs; the first gets all tables

CAPV = [('no cap', 'hcnocap'), ('$K=1$', 'cap100'), ('$K=1.25$', 'cap125'), ('$K=1.5$', 'cap150'), ('$K=2$', 'cap200'),
        ('$K=3$', 'cap300')]
ZOUT = {100: 0.0, 90: 0.10, 80: 0.22, 70: 0.38, 60: 0.59, 52: 0.79, 40: 1.24, 30: 1.83, 20: 2.82, 10: 4.91}  # r3 outputs

HOSTF = [(1.0, 'camb1cal'), (1.1, 'h110am'), (1.15, 'h115am'), (1.2, 'h120am'), (1.25, 'h125camb1')]
HOSTF_MB = [(10.0, 10.5), (10.5, 11.0), (11.0, 11.5), (11.5, 12.0), (12.0, 12.5), (12.5, 13.0)]


def host_f(cd):
    """r3: the host-rule factor f at which mean b1 F/P = 1, per output and mass bin (linear between the scanned f)"""
    J = {f: {s['snap']: s for s in jload(os.path.join(cd, t, 'cam.json'))['snaps']} for f, t in HOSTF}
    fs = np.array([f for f, _ in HOSTF])
    rows = []
    for snap in sorted(J[fs[0]], reverse=True):
        cells = []
        for i, _ in enumerate(HOSTF_MB):
            r = np.array([J[f][snap]['envs']['b1']['checks']['all']['am'][i].get('bratio', np.nan) for f in fs])
            if not np.all(np.isfinite(r)):
                cells.append('--')
            elif r[0] < 1:
                cells.append(r'$<1$ (%.2f)' % r[0])
            elif r[-1] > 1:
                cells.append(r'$>1.25$ (%.2f)' % r[-1])
            else:
                j = int(np.where(r < 1)[0][0])
                cells.append('%.2f' % (fs[j - 1] + (1 - r[j - 1]) * (fs[j] - fs[j - 1]) / (r[j] - r[j - 1])))
        rows.append('%d & ' % snap + ' & '.join(cells) + r' \\')
    bins = ' & '.join(r'$[%g,%g)$' % b for b in HOSTF_MB)
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{r3: host-rule factor $f$ (hosts re-selected at $f$ times the calibrated $R_\mathrm{vir}$, then a'
        r' mass-only map) at which the mean per-halo $b_1$ ratio FastPM/pkdgrav3 is 1, interpolated linearly over the'
        r' scanned $f=1$, 1.1, 1.15, 1.2, 1.25. Outside that range the ratio at the end is given. Outputs 100, 90,'
        r' 80, 70, 60, 52, 40, 30, 20 and 10 are at $z=0$, 0.10, 0.22, 0.38, 0.59, 0.79, 1.24, 1.83, 2.82 and'
        r' 4.91.}\label{tab:r3hostf}',
        r'\fitwidth{\begin{tabular}{l' + 'c' * len(HOSTF_MB) + r'}\toprule',
        r'output & ' + bins + r' \\\midrule'] + rows + [r'\bottomrule\end{tabular}}', r'\end{table}'])


def cap_b1(cd):
    """r3, tables pq_hc: mean per-halo b1 ratio F/P (mass-only map in sample) over 10^10.5-10^12, own mass capped
    at K Mfof (cam_mass.py --mass-cap), host rule recomputed at the calibrated radius; and the lowest bin"""
    J = [(lab, {s['snap']: s for s in jload(os.path.join(cd, t, 'cam.json'))['snaps']}) for lab, t in CAPV]
    env = jload(os.path.join(cd, CAPV[0][1], 'cam.json'))['env'][0]

    def ratio(S, snap, lo):
        rr = [r for r in S[snap]['envs'][env]['checks']['all']['am'] if abs(r['lo'] - lo) < 1e-6]
        v = rr[0].get('bratio') if rr else None
        return v if v is not None and np.isfinite(v) else np.nan

    rows = []
    for snap in sorted(J[0][1], reverse=True):
        mid = [np.mean([ratio(S, snap, lo) for lo in (10.5, 11.0, 11.5)]) - 1 for _, S in J]
        low = [ratio(S, snap, 10.0) - 1 for _, S in J]
        f = lambda v: '--' if not np.isfinite(v) else '$%+.3f$' % (0.0 if abs(v) < 5e-4 else v)   # no -0.000
        rows.append('%.2f & ' % ZOUT[snap] + ' & '.join(f(v) for v in mid) + ' & ' + ' & '.join(f(v) for v in low)
                    + r' \\')
    labs = ' & '.join(lab for lab, _ in J)
    n = len(J)
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{r3, tables \code{pq\_hc}: per-halo $b_1$ ratio FastPM/pkdgrav3 minus 1, mean over the three bins'
        r' $10^{10.5}$--$10^{12}$ and for $10^{10}$--$10^{10.5}$, with FastPM\textquotesingle s own mass capped at'
        r' $K M_\mathrm{FOF}$ (its own FOF or split-host particles). The host rule is recomputed at the calibrated'
        r' radius of the capped mass and the masses are abundance matched to pkdgrav3 in sample (\code{cam_mass.py'
        r' --mass-cap}). Standard errors per bin 0.006 ($10^{10}$) to 0.023 ($10^{11.5}$).}\label{tab:r3cap}',
        r'\fitwidth{\begin{tabular}{l' + 'c' * (2 * n) + r'}\toprule',
        r' & \multicolumn{%d}{c}{$10^{10.5}$--$10^{12}$} & \multicolumn{%d}{c}{$10^{10}$--$10^{10.5}$} \\' % (n, n),
        r'$z$ & ' + labs + ' & ' + labs + r' \\\midrule'] + rows + [r'\bottomrule\end{tabular}}', r'\end{table}'])


def pe(v, e):
    """value(error) in units of the last digit, 3 decimals: 1.043(12)"""
    if v is None or not np.isfinite(v):
        return '--'
    return '%.3f(%d)' % (v, int(round(e * 1000))) if np.isfinite(e) else '%.3f' % v


PKB_BANDS = ['0-0.1', '0.1-0.3', '0.3-0.6', '0.6-1']
PKB_SNAPS = (100, 90, 80, 70, 60, 52, 40, 30, 20, 10)


def pk_auto(J, band, label, binning='mass', lmax=13.5):
    """auto P_ii F/P (noise removed) per mass bin and output, one k band"""
    S = {s['snap']: s for s in J['snaps']}
    snaps = [x for x in PKB_SNAPS if x in S]
    keys = []
    for x in snaps:
        for k in S[x]['binnings'][binning]['keys']:
            if k not in keys and float(k.split('-')[1]) <= lmax + 1e-6:
                keys.append(k)
    keys.sort(key=lambda k: float(k.split('-')[0]))
    rows = []
    for k in keys:
        cells = []
        for x in snaps:
            B = S[x]['binnings'][binning]
            cells.append(pe(*B['summary'][band]['auto_ratio'][k]) if k in B['keys'] else '--')
        rows.append(r'$[%s,%s)$ & ' % tuple(k.split('-')) + ' & '.join(cells) + r' \\')
    lo, hi = band.split('-')
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{r3, %s: host auto power ratio $P_{ii}^\mathrm{FastPM}/P_{ii}^\mathrm{pkdgrav3}$ (Poisson noise'
        r' removed), mode weighted over $%s\le k<%s\,h$/Mpc, per bin of $\log_{10}M_\mathrm{vir}$ (%s); value and'
        r' octant-jackknife error in the last digits. Bins with fewer than %d hosts in either code: --.}'
        r'\label{tab:r3pkauto%s}' % (label, lo, hi, 'calibrated FastPM mass' if binning == 'mass' else
                                      'abundance-matched bins', J.get('NMIN', 100), band.replace('.', '').replace('-', '')),
        r'\fitwidth{\begin{tabular}{l' + 'c' * len(snaps) + r'}\toprule',
        r'$\log M$ \textbackslash{} $z$ & ' + ' & '.join('%.2f' % S[x]['z'] for x in snaps) + r' \\\midrule'] +
        rows + [r'\bottomrule\end{tabular}}', r'\end{table}'])


def pk_auto_cmp(JV, band, snaps=(100, 52, 20), binning='mass', lmax=13.5):
    """auto P_ii F/P (noise removed) of several table variants side by side, one k band, a few outputs"""
    SV = [(lab, {s['snap']: s for s in J['snaps']}) for lab, J in JV]
    snaps = [x for x in snaps if all(x in S for _, S in SV)]
    keys = []
    for x in snaps:
        for k in SV[0][1][x]['binnings'][binning]['keys']:
            if k not in keys and float(k.split('-')[1]) <= lmax + 1e-6:
                keys.append(k)
    keys.sort(key=lambda k: float(k.split('-')[0]))
    rows = []
    for k in keys:
        cells = []
        for x in snaps:
            for _, S in SV:
                B = S[x]['binnings'][binning]
                cells.append(pe(*B['summary'][band]['auto_ratio'][k]) if k in B['keys'] else '--')
        rows.append(r'$[%s,%s)$ & ' % tuple(k.split('-')) + ' & '.join(cells) + r' \\')
    lo, hi = band.split('-')
    nv = len(SV)
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{r3: host auto power ratio $P_{ii}^\mathrm{FastPM}/P_{ii}^\mathrm{pkdgrav3}$ (Poisson noise removed),'
        r' $%s\le k<%s\,h$/Mpc, for the FastPM table variants %s. Octant-jackknife errors; the variants share the'
        r' particles and most hosts, so their difference is more precise than the errors suggest.}'
        r'\label{tab:r3pkvar%s}' % (lo, hi, ', '.join(lab for lab, _ in SV), band.replace('.', '').replace('-', '')),
        r'\fitwidth{\begin{tabular}{l' + 'c' * (nv * len(snaps)) + r'}\toprule',
        r' & ' + ' & '.join(r'\multicolumn{%d}{c}{$z=%.2f$}' % (nv, SV[0][1][x]['z']) for x in snaps) + r' \\',
        r'$\log M$ & ' + ' & '.join(lab for x in snaps for lab, _ in SV) + r' \\\midrule'] +
        rows + [r'\bottomrule\end{tabular}}', r'\end{table}'])


def pk_cross(J, label, band='0.1-0.3', snaps=(100, 52, 20), binning='mass', lmax=13.5):
    """cross P_ij F/P of adjacent bins and with the lowest bin, det = cross / sqrt(auto_i auto_j), r_FP"""
    S = {s['snap']: s for s in J['snaps']}
    snaps = [x for x in snaps if x in S]
    rows = []
    for x in snaps:
        B = S[x]['binnings'][binning]
        sm = B['summary'][band]
        ks = [k for k in B['keys'] if float(k.split('-')[1]) <= lmax + 1e-6]
        pairs = [(ks[i], ks[i + 1]) for i in range(len(ks) - 1)] + [(ks[0], ks[j]) for j in range(2, len(ks))]
        first = True
        for a, b in pairs:
            key = '%s|%s' % (a, b)
            v, e = sm['cross_ratio'][key]
            d, de = sm['det'][key]
            rows.append(('%.2f' % S[x]['z'] if first else '') + r' & $[%s,%s)\times[%s,%s)$ & ' % (
                *a.split('-'), *b.split('-')) + '%s & %s & %s & %s' % (
                pe(v, e), pe(d, de), pe(*sm['r_in']['F'][key]), pe(*sm['r_in']['P'][key])) + r' \\')
            first = False
        rows.append(r'\midrule')
    rows = rows[:-1]
    lo, hi = band.split('-')
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{r3, %s, $%s\le k<%s\,h$/Mpc: cross power of two host mass bins,'
        r' $P_{ij}^\mathrm{FastPM}/P_{ij}^\mathrm{pkdgrav3}$ (disjoint samples, no noise term);'
        r' $d_{ij}$ = that ratio over $\sqrt{R_{ii}R_{jj}}$ ($R$: auto ratios, Table~\ref{tab:r3pkauto%s}),'
        r' 1 if the bins differ between the codes by bias factors only; $r_{ij}=P_{ij}/\sqrt{P_{ii}P_{jj}}$ within'
        r' each code. Octant-jackknife errors.}\label{tab:r3pkcross}' % (label, lo, hi, band.replace('.', '').replace('-', '')),
        r'\fitwidth{\begin{tabular}{llcccc}\toprule',
        r'$z$ & bins ($\log M$) & $P_{ij}$ F/P & $d_{ij}$ & $r_{ij}$ FastPM & $r_{ij}$ pkdgrav3 \\\midrule'] +
        rows + [r'\bottomrule\end{tabular}}', r'\end{table}'])


def pk_am(J, label, band='0.1-0.3'):
    """abundance-matched bins: FastPM mass at the pkdgrav3 edges, auto (noise removed and raw), bias, r_FP"""
    S = {s['snap']: s for s in J['snaps']}
    rows = []
    for x in (100, 52, 20):
        if x not in S:
            continue
        B = S[x]['binnings']['am']
        sm = B['summary'][band]
        ed = dict(zip(['%.1f' % v for v in B['edges']['P']], B['edges']['F']))
        first = True
        for k in B['keys']:
            if float(k.split('-')[1]) > 13.5 + 1e-6:
                continue
            rows.append(('%.2f' % S[x]['z'] if first else '') + r' & $[%s,%s)$ & %.3f & %s & %s & %s & %s \\' % (
                *k.split('-'), ed[k.split('-')[0]], pe(*sm['auto_ratio'][k]), pe(*sm['raw_ratio'][k]),
                pe(*sm['bias_ratio'][k]), pe(*sm['r_FP'][k])))
            first = False
        rows.append(r'\midrule')
    rows = rows[:-1]
    lo, hi = band.split('-')
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{r3, %s, abundance-matched bins (FastPM bins hold as many hosts as pkdgrav3\textquotesingle s), $%s\le'
        r' k<%s\,h$/Mpc: FastPM $\log M_\mathrm{vir}$ at the lower edge, auto power ratio with the Poisson noise'
        r' removed and kept (equal number densities: the same noise), bias ratio $(P_{hm}/P_{mm})$ F/P, and the'
        r' correlation coefficient of the two codes\textquotesingle{} host fields (noise kept).}\label{tab:r3pkam}'
        % (label, lo, hi),
        r'\fitwidth{\begin{tabular}{llccccc}\toprule',
        r'$z$ & bin & FastPM edge & auto & auto (raw) & bias & $r_{FP}$ \\\midrule'] +
        rows + [r'\bottomrule\end{tabular}}', r'\end{table}'])


def main():
    parts = []
    pk = os.path.join(RES, 'cmp2048', 'pk.json')
    if os.path.exists(pk):
        parts.append(matter(jload(pk)))
    hj = os.path.join(RES, 'cmp2048', 'halo.json')
    H = jload(hj) if os.path.exists(hj) else None
    if H:
        parts.append(hmf(H))
    cj = os.path.join(RES, 'cmp.json')
    if os.path.exists(cj):
        parts.append(props(jload(cj)))
    if H:
        parts += [match(H), bias(H), decomp(H), split(H)]
    cd = os.path.join(RES, 'cam')
    C = {t: jload(os.path.join(cd, t, 'cam.json')) for t in ('test2', 'hostcal', 'hostcal125')
         if os.path.exists(os.path.join(cd, t, 'cam.json'))}
    cparts = []
    if 'test2' in C:
        cparts.append(cam_env(C))
    HV = [(l, jload(p)) for l, p in CAMV if os.path.exists(p)] if H else []
    if H and len(HV) == len(CAMV):
        HV = [('mass only', H)] + HV
        cparts += [cam_k(HV), cam_split(HV)]
    tw = os.path.join(cd, 'twin_8', 'twin.json')
    if os.path.exists(tw):
        cparts.append(cam_twin(jload(tw)))
    if all(os.path.exists(os.path.join(cd, t, 'cam.json')) for _, t in HOSTF):
        cparts.append(host_f(cd))
    th = os.path.join(cd, 'twin_host', 'twin.json')
    if os.path.exists(th):
        cparts.append(twin_host(jload(th)))
    if all(os.path.exists(os.path.join(cd, t, 'cam.json')) for _, t in CAPV):
        ko = os.path.join(os.path.dirname(OUT), 'tab_r3cap.tex')
        wtext(ko, '% generated by tools/tables_r3cmp.py from results/prod2048/cam -- do not edit\n' + cap_b1(cd) + '\n')
        print('wrote', ko)
    if cparts:
        co = os.path.join(os.path.dirname(OUT), 'tab_r3cam.tex')
        wtext(co, '% generated by tools/tables_r3cmp.py from results/prod2048/cam -- do not edit\n'
                            + '\n\n'.join(cparts) + '\n')
        print('wrote', co, len(cparts), 'tables')
    pkv = [(lab, os.path.join(RES, 'pkbins', d, 'pkbins.json')) for lab, d in PKBV]
    pkv = [(lab, jload(p)) for lab, p in pkv if os.path.exists(p)]
    if pkv:
        lab, J = pkv[0]
        pparts = [pk_auto(J, '0-0.1', lab), pk_auto(J, '0.1-0.3', lab), pk_cross(J, lab), pk_am(J, lab)]
        if len(pkv) > 1:
            pparts += [pk_auto_cmp(pkv, '0-0.1'), pk_auto_cmp(pkv, '0.1-0.3'), pk_auto_cmp(pkv, '0.6-1')]
        po = os.path.join(os.path.dirname(OUT), 'tab_r3pk.tex')
        wtext(po, '% generated by tools/tables_r3cmp.py from results/prod2048/pkbins -- do not edit\n'
                            + '\n\n'.join(pparts) + '\n')
        print('wrote', po, len(pparts), 'tables')
    wtext(OUT, '% generated by tools/tables_r3cmp.py from results/prod2048 -- do not edit\n'
                         + '\n\n'.join(parts) + '\n')
    print('wrote', OUT, len(parts), 'tables')


if __name__ == '__main__':
    main()
