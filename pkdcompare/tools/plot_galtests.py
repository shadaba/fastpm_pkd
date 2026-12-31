#!/usr/bin/env python3
"""Figures and a summary table of the galaxy-level tests (gal_tests.py): FastPM r3 against pkdgrav3 r3, BGS box mocks
of the sahyadri_mocks tool at snapshot 82 (z = 0.2013).

Every ratio and difference is formed in each delete-one-octant jackknife row; its error is the jackknife error
sqrt((NJ-1)/NJ sum_j (x_j - <x>)^2) over the NJ = 8 rows, and the plotted value is the full-box one.

  galt_real.pdf   real space: P0 (noise removed), wp(rp) (pimax 40), xi(r): FastPM / pkdgrav3 per threshold, HODs in rows;
                  grey: the controls at M_r < -18 (pkd_tab / pkd: the M200b recipe; pkdpart / pkd: particle satellites)
  galt_rsd.pdf    redshift space: P0 ratio, (P2_F - P2_P) / P0_P, xi0 ratio, (xi2_F - xi2_P) / xi0_P
  galt_ho.pdf     bispectrum Q (equilateral; squeezed k1 = k2, k3 = 2 k_f) and counts in spheres (xi2bar, S3, S4),
                  FastPM / pkdgrav3; HOD v5
  galt_resp.pdf   response of the sub-box power to the sub-box matter overdensity, d ln P / d delta_L: galaxies
                  (FastPM solid, pkdgrav3 dashed) and matter; ratio
  galt_corr.pdf   correlation of FastPM's and pkdgrav3's galaxies mode by mode (noise included), real and redshift
                  space, and of their counts in spheres; and the precision of a variance ratio from 9 matched pairs
  galtests.txt    the numbers quoted in the report
  galt_refit.pdf, galt_refit_ho.pdf   (results of job_galrefit.pbs) FastPM with the refitted HOD / pkdgrav3

usage: python3 plot_galtests.py RESULTS.json OUTDIR
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'
SEQ = ['#8ab8ef', '#5c9ce9', '#257de0', '#1b62b2', '#124884', '#0a2f58']
CTRL = ['#8c8c8c', '#5a5a5a']
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'lines.linewidth': 2, 'legend.frameon': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6})
HODS = (('v5', 'HOD v5 (production)'), ('v01', 'HOD v0.1 spectroscopic'))
NJ = 8


def seq(n):
    i = np.round(np.linspace(0, len(SEQ) - 1, n)).astype(int)
    return [SEQ[j] for j in i]


def ticks(ax, vals, axis='x'):
    """plain labels at vals on a log axis, no minor labels"""
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
    a = ax.xaxis if axis == 'x' else ax.yaxis
    a.set_major_locator(FixedLocator(vals))
    a.set_major_formatter(FixedFormatter(['%g' % v for v in vals]))
    a.set_minor_formatter(NullFormatter())


def shared_legend(fig, ax, ncol):
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc='outside upper center', ncol=ncol, fontsize=7.5, handlelength=2.2)


def jk(x):
    """value (full-box row) and jackknife error of rows x[0], x[1:]"""
    x = np.asarray(x, float)
    j = x[1:]
    return x[0], np.sqrt((NJ - 1) / NJ * ((j - j.mean(0)) ** 2).sum(0))


def ratio(a, b):
    return np.asarray(a, float) / np.asarray(b, float)


def centres(e):
    e = np.asarray(e, float)
    return np.sqrt(e[1:] * e[:-1])


def band(rows, x, lo, hi, w=None):
    """mean over lo <= x < hi in each row"""
    rows = np.asarray(rows, float)
    s = (x >= lo) & (x < hi)
    w = np.ones(s.sum()) if w is None else np.asarray(w, float)[s]
    return (rows[..., s] * w).sum(-1) / w.sum()


def plot_ratio(ax, x, num, den, c, label=None, ls='-', lw=2, fill=True, sel=None):
    v, e = jk(ratio(num, den))
    sel = np.isfinite(v) if sel is None else sel & np.isfinite(v)
    ax.plot(x[sel], v[sel], color=c, ls=ls, lw=lw, label=label)
    if fill:
        ax.fill_between(x[sel], (v - e)[sel], (v + e)[sel], color=c, alpha=0.18, lw=0)


def plot_diff(ax, x, a, b, norm, c, label=None, ls='-', lw=2, sel=None):
    v, e = jk((np.asarray(a, float) - np.asarray(b, float)) / np.asarray(norm, float))
    sel = np.isfinite(v) if sel is None else sel & np.isfinite(v)
    ax.plot(x[sel], v[sel], color=c, ls=ls, lw=lw, label=label)
    ax.fill_between(x[sel], (v - e)[sel], (v + e)[sel], color=c, alpha=0.18, lw=0)


def real(R, out):
    S, ths = R['stats'], ['%g' % t for t in R['thresholds']]
    k = np.asarray(R['k'])
    rp, r = centres(R['RP_EDGES']), centres(R['R_EDGES'])
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.1), layout='constrained', sharex='col')
    rs = r < 30
    for row, (h, title) in enumerate(HODS):
        F, P, T, Q = S['fpm_' + h], S['pkd_' + h], S['pkdtab_' + h], S['pkdpart_' + h]
        for t, c in zip(ths, seq(len(ths))):
            lab = r'$M_r<%s$' % t
            plot_ratio(axs[row, 0], k, F[t]['P0_real'], P[t]['P0_real'], c, lab)
            plot_ratio(axs[row, 1], rp, F[t]['wp_real'], P[t]['wp_real'], c, lab)
            plot_ratio(axs[row, 2], r, F[t]['xi_r'], P[t]['xi_r'], c, lab, sel=rs)
        t = ths[0]
        for ax, key, x, sl in ((axs[row, 0], 'P0_real', k, None), (axs[row, 1], 'wp_real', rp, None),
                               (axs[row, 2], 'xi_r', r, rs)):
            plot_ratio(ax, x, T[t][key], P[t][key], CTRL[0], 'pkdgrav3 hosts, M200b recipe (%s)' % r'$M_r<-18$'
                       if ax is axs[row, 0] else None, ls='--', lw=1.4, fill=False, sel=sl)
            plot_ratio(ax, x, Q[t][key], P[t][key], CTRL[1], 'pkdgrav3, satellites on particles (%s)' % r'$M_r<-18$'
                       if ax is axs[row, 0] else None, ls=':', lw=1.6, fill=False, sel=sl)
            ax.axhspan(0.98, 1.02, color=GRID, lw=0, zorder=0)
            ax.set(xscale='log', ylim=(0.7, 1.3))
        axs[row, 0].set_ylabel('FastPM / pkdgrav3')
        axs[row, 0].set_title('(%s) %s: $P_0(k)$' % ('ad'[row], title), loc='left', fontsize=8.5)
        axs[row, 1].set_title('(%s) $w_p(r_p)$' % 'be'[row], loc='left', fontsize=8.5)
        axs[row, 2].set_title(r'(%s) $\xi(r)$' % 'cf'[row], loc='left', fontsize=8.5)
    axs[1, 0].set_xlabel(r'$k$ [$h$/Mpc]')
    axs[1, 1].set_xlabel(r'$r_p$ [Mpc/$h$]')
    axs[1, 2].set_xlabel(r'$r$ [Mpc/$h$]')
    for j in (1, 2):
        ticks(axs[1, j], [0.1, 1, 10])
    shared_legend(fig, axs[0, 0], 3)
    fig.savefig(os.path.join(out, 'galt_real.pdf'))
    plt.close(fig)


def rsd(R, out):
    S, ths = R['stats'], ['%g' % t for t in R['thresholds']]
    k, s = np.asarray(R['k']), centres(R['S_EDGES'])
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.6), layout='constrained', sharex='col')
    ss = s < 30
    for row, (h, title) in enumerate(HODS):
        F, P, T = S['fpm_' + h], S['pkd_' + h], S['pkdtab_' + h]
        for t, c in zip(ths, seq(len(ths))):
            lab = r'$M_r<%s$' % t
            plot_ratio(axs[row, 0], k, F[t]['P0_rsd'], P[t]['P0_rsd'], c, lab)
            plot_diff(axs[row, 1], k, F[t]['P2_rsd'], P[t]['P2_rsd'], P[t]['P0_rsd'], c, lab)
            plot_ratio(axs[row, 2], s, F[t]['xi0_rsd'], P[t]['xi0_rsd'], c, lab, sel=ss)
            plot_diff(axs[row, 3], s, F[t]['xi2_rsd'], P[t]['xi2_rsd'], P[t]['xi0_rsd'], c, lab, sel=ss)
        t = ths[0]
        plot_ratio(axs[row, 0], k, T[t]['P0_rsd'], P[t]['P0_rsd'], CTRL[0], 'pkdgrav3 hosts, M200b recipe (%s)'
                   % r'$M_r<-18$', '--', 1.4, False)
        plot_ratio(axs[row, 2], s, T[t]['xi0_rsd'], P[t]['xi0_rsd'], CTRL[0], None, '--', 1.4, False, sel=ss)
        for j in (0, 2):
            axs[row, j].axhspan(0.98, 1.02, color=GRID, lw=0, zorder=0)
            axs[row, j].set(xscale='log', ylim=(0.7, 1.3))
        for j in (1, 3):
            axs[row, j].axhspan(-0.02, 0.02, color=GRID, lw=0, zorder=0)
            axs[row, j].set(xscale='log', ylim=(-0.25, 0.25))
        axs[row, 0].set_title('(%s) $P_0$ ratio' % 'ae'[row], loc='left', fontsize=8)
        axs[row, 0].set_ylabel('%s\nFastPM / pkdgrav3' % title, fontsize=8)
        axs[row, 1].set_title(r'(%s) $\Delta P_2/P_0$' % 'bf'[row], loc='left', fontsize=8)
        axs[row, 2].set_title(r'(%s) $\xi_0$ ratio' % 'cg'[row], loc='left', fontsize=8)
        axs[row, 3].set_title(r'(%s) $\Delta\xi_2/\xi_0$' % 'dh'[row], loc='left', fontsize=8)
    for j, xl in enumerate([r'$k$ [$h$/Mpc]', r'$k$ [$h$/Mpc]', r'$s$ [Mpc/$h$]', r'$s$ [Mpc/$h$]']):
        axs[1, j].set_xlabel(xl)
    for j in (2, 3):
        ticks(axs[1, j], [1, 3, 10, 30])
    shared_legend(fig, axs[0, 0], 5)
    fig.savefig(os.path.join(out, 'galt_rsd.pdf'))
    plt.close(fig)


def bisp_sets(R):
    tri = np.asarray(R['bisp']['tri'])
    kc = np.asarray(R['bisp']['kc'])
    eq = np.flatnonzero((tri[:, 0] == tri[:, 1]) & (tri[:, 1] == tri[:, 2]))
    sq = np.flatnonzero((tri[:, 0] == 0) & (tri[:, 1] == tri[:, 2]) & (tri[:, 1] > 0))
    return tri, kc, eq, sq


def higher(R, out, h='v5'):
    S, ths = R['stats'], ['%g' % t for t in R['thresholds']]
    tri, kc, eq, sq = bisp_sets(R)
    radii = np.asarray(R['RADII'], float)
    F, P = S['fpm_' + h], S['pkd_' + h]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.8), layout='constrained')
    for t, c in zip(ths, seq(len(ths))):
        lab = r'$M_r<%s$' % t
        QF, QP = np.asarray(F[t]['Q'], float), np.asarray(P[t]['Q'], float)
        plot_ratio(axs[0, 0], kc[tri[eq, 0]], QF[:, eq], QP[:, eq], c, lab)
        plot_ratio(axs[0, 1], kc[tri[sq, 1]], QF[:, sq], QP[:, sq], c, lab)
        mom = {}
        for nm, col in (('xi2', 1), ('S3', 4), ('S4', 5)):
            mom[nm] = (np.stack([np.asarray(F[t]['cic']['%.1f' % R_][:], float)[:, col] for R_ in radii], -1),
                       np.stack([np.asarray(P[t]['cic']['%.1f' % R_][:], float)[:, col] for R_ in radii], -1))
        plot_ratio(axs[0, 2], kc[tri[eq, 0]], np.asarray(F[t]['B'], float)[:, eq], np.asarray(P[t]['B'], float)[:, eq], c, lab)
        plot_ratio(axs[1, 0], radii, *mom['xi2'], c, lab)
        plot_ratio(axs[1, 1], radii, *mom['S3'], c, lab)
        plot_ratio(axs[1, 2], radii, *mom['S4'], c, lab)
    T, t = S['pkdtab_' + h], ths[0]
    QT, QP = np.asarray(T[t]['Q'], float), np.asarray(P[t]['Q'], float)
    lab = 'pkdgrav3 hosts, M200b recipe (%s)' % r'$M_r<-18$'
    plot_ratio(axs[0, 0], kc[tri[eq, 0]], QT[:, eq], QP[:, eq], CTRL[0], lab, '--', 1.4, False)
    plot_ratio(axs[0, 1], kc[tri[sq, 1]], QT[:, sq], QP[:, sq], CTRL[0], None, '--', 1.4, False)
    plot_ratio(axs[0, 2], kc[tri[eq, 0]], np.asarray(T[t]['B'], float)[:, eq], np.asarray(P[t]['B'], float)[:, eq], CTRL[0],
               None, '--', 1.4, False)
    for ax, col in ((axs[1, 0], 1), (axs[1, 1], 4), (axs[1, 2], 5)):
        ct = np.stack([np.asarray(T[t]['cic']['%.1f' % R_], float)[:, col] for R_ in radii], -1)
        cp = np.stack([np.asarray(P[t]['cic']['%.1f' % R_], float)[:, col] for R_ in radii], -1)
        plot_ratio(ax, radii, ct, cp, CTRL[0], None, '--', 1.4, False)
    m = R['matter']
    plot_ratio(axs[0, 0], kc[tri[eq, 0]], np.asarray(m['QF'])[:, eq], np.asarray(m['QP'])[:, eq], CTRL[1], 'matter', ':', 1.6, False)
    plot_ratio(axs[0, 1], kc[tri[sq, 1]], np.asarray(m['QF'])[:, sq], np.asarray(m['QP'])[:, sq], CTRL[1], 'matter', ':', 1.6, False)
    for a, ttl in zip(axs.flat, [r'(a) $Q$, equilateral', r'(b) $Q$, $k_3 = 2k_f$, $k_1=k_2$', r'(c) $B$, equilateral',
                                 r'(d) $\bar\xi_2(R)$, counts in spheres', r'(e) $S_3(R)$', r'(f) $S_4(R)$']):
        a.set_title(ttl, loc='left', fontsize=8.5)
        a.axhspan(0.98, 1.02, color=GRID, lw=0, zorder=0)
        a.set(xscale='log', ylim=(0.6, 1.4))
    axs[0, 2].set(ylim=(0.6, 2.2))
    for a in axs[0]:
        a.set_xlabel(r'$k$ [$h$/Mpc]')
        ticks(a, [0.1, 0.2, 0.3, 0.5])
    for a in axs[1]:
        a.set_xlabel(r'$R$ [Mpc/$h$]')
        ticks(a, [2, 4, 8, 16])
    axs[0, 0].set_ylabel('FastPM / pkdgrav3')
    axs[1, 0].set_ylabel('FastPM / pkdgrav3')
    shared_legend(fig, axs[0, 0], 3)
    fig.savefig(os.path.join(out, 'galt_ho.pdf'))
    plt.close(fig)


def response(R, out, h='v5'):
    S, ths = R['stats'], ['%g' % t for t in R['thresholds']]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), layout='constrained')
    m = R['matter']['resp']
    F, P = S['fpm_' + h], S['pkd_' + h]
    for ns, ax0 in (('4', axs[0]), ('8', axs[1])):
        kk = np.asarray(m[ns]['k'])
        v, e = jk(m[ns]['RF'])
        ax0.plot(kk, v, color=CTRL[1], lw=1.6, label='matter, FastPM')
        v, e = jk(m[ns]['RP'])
        ax0.plot(kk, v, color=CTRL[1], lw=1.6, ls='--', label='matter, pkdgrav3')
        for t, c in zip(ths[::2], seq(len(ths))[::2]):
            v, e = jk(F[t]['resp'][ns]['R'])
            ax0.plot(kk, v, color=c, label=r'$M_r<%s$, FastPM' % t)
            ax0.fill_between(kk, v - e, v + e, color=c, alpha=0.18, lw=0)
            v, e = jk(P[t]['resp'][ns]['R'])
            ax0.plot(kk, v, color=c, ls='--', label=r'pkdgrav3' if t == ths[0] else None)
        ax0.set(xscale='log', xlabel=r'$k$ [$h$/Mpc]')
        ticks(ax0, [0.3, 0.5, 0.8] if ns == '4' else [0.4, 0.5, 0.6, 0.8])
        ax0.set_title(r'(%s) $d\ln P/d\delta_L$, %s$^3$ sub-boxes (%g Mpc/$h$)' % ('ab'[ns == '8'], ns, R['box'] / int(ns)),
                      loc='left', fontsize=7.5)
    axs[0].legend(loc='lower right', fontsize=6.0)
    for t, c in zip(ths, seq(len(ths))):
        kk = np.asarray(F[t]['resp']['4']['k'])
        num, den = np.asarray(F[t]['resp']['4']['R']), np.asarray(P[t]['resp']['4']['R'])
        plot_ratio(axs[2], kk, num, den, c, r'$M_r<%s$' % t)
    kk = np.asarray(m['4']['k'])
    plot_ratio(axs[2], kk, m['4']['RF'], m['4']['RP'], CTRL[1], 'matter', ':', 1.6, False)
    axs[2].axhspan(0.95, 1.05, color=GRID, lw=0, zorder=0)
    axs[2].set(xscale='log', xlabel=r'$k$ [$h$/Mpc]', ylim=(0.7, 1.3))
    ticks(axs[2], [0.2, 0.3, 0.5, 0.8])
    axs[2].set_title('(c) FastPM / pkdgrav3, 4$^3$ sub-boxes', loc='left', fontsize=7.5)
    axs[2].legend(loc='lower left', fontsize=6.0, ncol=2)
    fig.savefig(os.path.join(out, 'galt_resp.pdf'))
    plt.close(fig)


def corr(R, out, h='v5'):
    S, X, ths = R['stats'], R['cross'], ['%g' % t for t in R['thresholds']]
    k = np.asarray(R['k'])
    radii = np.asarray(R['RADII'], float)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), layout='constrained')
    F, P, XX = S['fpm_' + h], S['pkd_' + h], X['fpm_%s:pkd_%s' % (h, h)]
    for t, c in zip(ths, seq(len(ths))):
        for j, sp in ((0, 'real'), (1, 'rsd')):
            rr = np.asarray(XX[t]['X_' + sp], float) / np.sqrt(np.asarray(F[t]['raw_' + sp], float) *
                                                              np.asarray(P[t]['raw_' + sp], float))
            v, e = jk(rr)
            axs[j].plot(k, 1 - v, color=c, label=r'$M_r<%s$' % t)
        cc = np.array([jk(XX[t]['cell_corr']['%.1f' % R_])[0] for R_ in radii])
        axs[2].plot(radii, 1 - cc, color=c, marker='o', ms=4, label=r'$M_r<%s$' % t)
    mm = np.asarray(R['matter']['FP_raw'], float)
    for j in (0, 1):
        axs[j].set(xscale='log', yscale='log', xlabel=r'$k$ [$h$/Mpc]', ylim=(1e-4, 1))
    axs[0].set_ylabel(r'$1-r$ (noise included)')
    axs[0].set_title('(a) real space', loc='left', fontsize=8.5)
    axs[1].set_title('(b) redshift space', loc='left', fontsize=8.5)
    axs[2].set(xscale='log', yscale='log', xlabel=r'$R$ [Mpc/$h$]', ylim=(1e-4, 1))
    ticks(axs[2], [2, 4, 8, 16])
    axs[2].set_title('(c) counts in spheres', loc='left', fontsize=8.5)
    axs[0].legend(loc='upper left', fontsize=6.5)
    fig.savefig(os.path.join(out, 'galt_corr.pdf'))
    plt.close(fig)


def summary(R, out):
    S, X, ths = R['stats'], R['cross'], ['%g' % t for t in R['thresholds']]
    k, nm = np.asarray(R['k']), np.asarray(R['nmodes'])
    rp, r, s = centres(R['RP_EDGES']), centres(R['R_EDGES']), centres(R['S_EDGES'])
    radii = np.asarray(R['RADII'], float)
    tri, kc, eq, sq = bisp_sets(R)
    L = []
    w = L.append
    w('galaxy tests at snapshot %d (z = %.4f), box %g Mpc/h, %d matter particles per code' % (R['snap'], R['z'], R['box'],
                                                                                         R['npart']))
    w('values: full box; [jackknife error] of the ratio (difference) formed per row')
    w('\nabundance: N, f_sat; F/P and the controls (pkd_tab = M200b recipe on pkdgrav3, pkdpart = particle satellites)')
    for h, _ in HODS:
        for t in ths:
            n = {lab: S[lab + '_' + h][t]['N'] for lab in ('pkd', 'fpm', 'pkdtab', 'pkdpart')}
            fs = {lab: S[lab + '_' + h][t]['fsat'] for lab in ('pkd', 'fpm', 'pkdtab', 'pkdpart')}
            w('  %-4s %-4s N_P %7d fsat_P %.4f | F/P N %.4f fsat %.4f | tab/P N %.4f fsat %.4f | part/P N %.4f' % (
                h, t, n['pkd'], fs['pkd'], n['fpm'] / n['pkd'], fs['fpm'] / fs['pkd'], n['pkdtab'] / n['pkd'],
                fs['pkdtab'] / fs['pkd'], n['pkdpart'] / n['pkd']))
    kb = ((0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01))
    rb = ((0.05, 0.5), (0.5, 2.0), (2.0, 10.0), (10.0, 25.1))
    xb = ((0.05, 0.5), (0.5, 2.0), (2.0, 10.0), (10.0, 50.1))
    sb = ((0.5, 5.0), (5.0, 20.0), (20.0, 50.1))
    for h, _ in HODS:
        for a, lab in (('fpm', 'F/P'), ('pkdtab', 'tab/P'), ('pkdpart', 'part/P')):
            A, P = S[a + '_' + h], S['pkd_' + h]
            w('\n%s %s' % (h, lab))
            for t in ths:
                def br(key, x, bands, wts=None, rows_a=None, rows_p=None):
                    ra = np.asarray(A[t][key] if rows_a is None else rows_a, float)
                    rp_ = np.asarray(P[t][key] if rows_p is None else rows_p, float)
                    o = []
                    for lo, hi in bands:
                        v, e = jk(band(ra, x, lo, hi, wts) / band(rp_, x, lo, hi, wts))
                        o.append('%.3f[%.3f]' % (v, e))
                    return ' '.join(o)
                w('  %s P0real(k<.1,.1-.3,.3-.6,.6-1) %s' % (t, br('P0_real', k, kb, nm)))
                w('       P0rsd                      %s' % br('P0_rsd', k, kb, nm))
                w('       wp_real(rp .05-.5,.5-2,2-10,10-25) %s' % br('wp_real', rp, rb))
                w('       wp_rsd                              %s' % br('wp_rsd', rp, rb))
                w('       xi_r(.05-.5,.5-2,2-10,10-50) %s' % br('xi_r', r, xb))
                w('       xi0_rsd(s .5-5,5-20,20-50) %s' % br('xi0_rsd', s, sb))
                o = []
                for lo, hi in ((0.0, 0.1), (0.1, 0.2), (0.2, 0.4)):
                    v, e = jk(band((np.asarray(A[t]['P2_rsd']) - np.asarray(P[t]['P2_rsd'])), k, lo, hi, nm)
                              / band(np.asarray(P[t]['P0_rsd']), k, lo, hi, nm))
                    o.append('%+.4f[%.4f]' % (v, e))
                w('       dP2/P0 (k<.1,.1-.2,.2-.4) %s' % ' '.join(o))
                o = []
                for lo, hi in ((5.0, 20.0), (20.0, 50.1)):
                    v, e = jk(band(np.asarray(A[t]['xi2_rsd']) - np.asarray(P[t]['xi2_rsd']), s, lo, hi)
                              / band(np.asarray(P[t]['xi0_rsd']), s, lo, hi))
                    o.append('%+.4f[%.4f]' % (v, e))
                w('       dxi2/xi0 (s 5-20,20-50) %s' % ' '.join(o))
                QA, QP = np.asarray(A[t]['Q'], float), np.asarray(P[t]['Q'], float)
                v, e = jk(QA[:, eq].mean(1) / QP[:, eq].mean(1))
                v2, e2 = jk(QA.mean(1) / QP.mean(1))
                w('       Q ratio of means: equilateral %.3f[%.3f], all %d triangles %.3f[%.3f]' % (v, e, len(tri), v2, e2))
                o = []
                for R_ in radii:
                    ca, cp = np.asarray(A[t]['cic']['%.1f' % R_], float), np.asarray(P[t]['cic']['%.1f' % R_], float)
                    vv = [jk(ca[:, col] / cp[:, col]) for col in (1, 4, 5)]
                    o.append('R%g xi2 %.3f[%.3f] S3 %.3f[%.3f] S4 %.3f[%.3f]' % (R_, *[x for p in vv for x in p]))
                w('       cic ' + '; '.join(o))
                o = []
                for ns in ('4', '8'):
                    kk = np.asarray(A[t]['resp'][ns]['k'])
                    for lo, hi in ((0.0, 0.3), (0.3, 1.01)):
                        v, e = jk(band(A[t]['resp'][ns]['R'], kk, lo, hi) / band(P[t]['resp'][ns]['R'], kk, lo, hi))
                        vp, ep = jk(band(P[t]['resp'][ns]['R'], kk, lo, hi))
                        o.append('ns%s k%.1f-%.1f %.3f[%.3f] (R_P %.2f[%.2f])' % (ns, lo, hi, v, e, vp, ep))
                w('       response ' + '; '.join(o))
    w('\ncorrelation of FastPM and pkdgrav3 galaxies, noise included: r in k bands; counts in spheres')
    for h, _ in HODS:
        XX = X['fpm_%s:pkd_%s' % (h, h)]
        F, P = S['fpm_' + h], S['pkd_' + h]
        for t in ths:
            o = []
            for sp in ('real', 'rsd'):
                for lo, hi in kb:
                    num = band(XX[t]['X_' + sp], k, lo, hi, nm)
                    den = np.sqrt(band(F[t]['raw_' + sp], k, lo, hi, nm) * band(P[t]['raw_' + sp], k, lo, hi, nm))
                    o.append('%.4f' % jk(num / den)[0])
            cc = ' '.join('%.4f' % jk(XX[t]['cell_corr']['%.1f' % R_])[0] for R_ in radii)
            w('  %s %s real %s | rsd %s | cells R=%s: %s' % (h, t, ' '.join(o[:4]), ' '.join(o[4:]),
                                                            ','.join('%g' % x for x in radii), cc))
    m = R['matter']
    w('\nmatter: P_F/P_P (bands), Q equilateral ratio, response ratio')
    o = []
    for lo, hi in kb:
        v, e = jk(band(m['PF'], k, lo, hi, nm) / band(m['PP'], k, lo, hi, nm))
        o.append('%.4f[%.4f]' % (v, e))
    w('  P ' + ' '.join(o))
    v, e = jk(np.asarray(m['QF'])[:, eq].mean(1) / np.asarray(m['QP'])[:, eq].mean(1))
    w('  Q equilateral %.4f[%.4f]' % (v, e))
    for ns in ('4', '8'):
        kk = np.asarray(m['resp'][ns]['k'])
        for lo, hi in ((0.0, 0.3), (0.3, 1.01)):
            v, e = jk(band(m['resp'][ns]['RF'], kk, lo, hi) / band(m['resp'][ns]['RP'], kk, lo, hi))
            vp, ep = jk(band(m['resp'][ns]['RP'], kk, lo, hi))
            w('  response ns %s k %.1f-%.1f F/P %.4f[%.4f]  R_P %.3f[%.3f]; corr of delta_L %.5f' % (
                ns, lo, hi, v, e, vp, ep, m['resp'][ns]['dL_corr']))
    for R_ in radii:
        a, b = np.asarray(m['tophat_F']['%.1f' % R_]), np.asarray(m['tophat_P']['%.1f' % R_])
        w('  top-hat R %g: variance F/P %.4f, S3 F/P %.4f, corr %.5f' % (R_, a[0][0] / b[0][0], a[0][1] / b[0][1],
                                                                  jk(m['tophat_corr']['%.1f' % R_])[0]))
    with open(os.path.join(out, 'galtests.txt'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


def refit(R, out):
    """refitted HODs: FastPM (refit) / pkdgrav3 per threshold; grey: pkdgrav3 refitted to its own target (the
    fitter's closure) and FastPM with the production HOD, at M_r < -18"""
    S, ths = R['stats'], ['%g' % t for t in R['thresholds']]
    RHODS = (('v5', 'HOD v5 form, refitted'), ('v01', 'HOD v0.1 form, refitted'))
    k, rp, s = np.asarray(R['k']), centres(R['RP_EDGES']), centres(R['S_EDGES'])
    tri, kc, eq, sq = bisp_sets(R)
    radii = np.asarray(R['RADII'], float)
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.7), layout='constrained', sharex='col')
    for row, (h, title) in enumerate(RHODS):
        F, P, C, D = S['fpmfit_' + h], S['pkd_' + h], S['pkdfit_' + h], S['fpm_' + h]
        for t, c in zip(ths, seq(len(ths))):
            lab = r'$M_r<%s$' % t
            plot_ratio(axs[row, 0], k, F[t]['P0_real'], P[t]['P0_real'], c, lab)
            plot_ratio(axs[row, 1], rp, F[t]['wp_real'], P[t]['wp_real'], c, lab)
            plot_ratio(axs[row, 2], k, F[t]['P0_rsd'], P[t]['P0_rsd'], c, lab)
            plot_diff(axs[row, 3], k, F[t]['P2_rsd'], P[t]['P2_rsd'], P[t]['P0_rsd'], c, lab)
        t = ths[0]
        for j, (key, x) in enumerate((('P0_real', k), ('wp_real', rp), ('P0_rsd', k))):
            plot_ratio(axs[row, j], x, C[t][key], P[t][key], CTRL[0], 'pkdgrav3, refitted HOD (%s)' % r'$M_r<-18$'
                       if j == 0 else None, '--', 1.4, False)
            plot_ratio(axs[row, j], x, D[t][key], P[t][key], CTRL[1], 'FastPM, production HOD (%s)' % r'$M_r<-18$'
                       if j == 0 else None, ':', 1.6, False)
            axs[row, j].axhspan(0.98, 1.02, color=GRID, lw=0, zorder=0)
            axs[row, j].set(xscale='log', ylim=(0.8, 1.3))
        plot_diff(axs[row, 3], k, C[t]['P2_rsd'], P[t]['P2_rsd'], P[t]['P0_rsd'], CTRL[0], None, '--', 1.4)
        axs[row, 3].axhspan(-0.02, 0.02, color=GRID, lw=0, zorder=0)
        axs[row, 3].set(xscale='log', ylim=(-0.25, 0.25))
        axs[row, 0].set_ylabel('%s\nratio to pkdgrav3' % title, fontsize=8)
        for j, ttl in enumerate([r'$P_0$, real space', r'$w_p(r_p)$', r'$P_0$, redshift space', r'$\Delta P_2/P_0$']):
            axs[row, j].set_title('(%s) %s' % ('abcdefgh'[4 * row + j], ttl), loc='left', fontsize=8)
    for j, xl in enumerate([r'$k$ [$h$/Mpc]', r'$r_p$ [Mpc/$h$]', r'$k$ [$h$/Mpc]', r'$k$ [$h$/Mpc]']):
        axs[1, j].set_xlabel(xl)
    ticks(axs[1, 1], [0.1, 1, 10])
    shared_legend(fig, axs[0, 0], 3)
    fig.savefig(os.path.join(out, 'galt_refit.pdf'))
    plt.close(fig)
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.5), layout='constrained', sharex='col')
    for row, (h, title) in enumerate(RHODS):
        F, P, C, D = S['fpmfit_' + h], S['pkd_' + h], S['pkdfit_' + h], S['fpm_' + h]
        for t, c in zip(ths, seq(len(ths))):
            lab = r'$M_r<%s$' % t
            plot_ratio(axs[row, 0], kc[tri[eq, 0]], np.asarray(F[t]['Q'], float)[:, eq],
                       np.asarray(P[t]['Q'], float)[:, eq], c, lab)
            s3 = [np.stack([np.asarray(X[t]['cic']['%.1f' % R_], float)[:, 4] for R_ in radii], -1) for X in (F, P)]
            plot_ratio(axs[row, 1], radii, s3[0], s3[1], c, lab)
            kk = np.asarray(F[t]['resp']['4']['k'])
            plot_ratio(axs[row, 2], kk, F[t]['resp']['4']['R'], P[t]['resp']['4']['R'], c, lab)
        t = ths[0]
        for X, cc, ls, lab in ((C, CTRL[0], '--', 'pkdgrav3, refitted HOD (%s)' % r'$M_r<-18$'),
                               (D, CTRL[1], ':', 'FastPM, production HOD (%s)' % r'$M_r<-18$')):
            plot_ratio(axs[row, 0], kc[tri[eq, 0]], np.asarray(X[t]['Q'], float)[:, eq],
                       np.asarray(P[t]['Q'], float)[:, eq], cc, lab, ls, 1.4, False)
            s3 = [np.stack([np.asarray(Y[t]['cic']['%.1f' % R_], float)[:, 4] for R_ in radii], -1) for Y in (X, P)]
            plot_ratio(axs[row, 1], radii, s3[0], s3[1], cc, None, ls, 1.4, False)
            kk = np.asarray(X[t]['resp']['4']['k'])
            plot_ratio(axs[row, 2], kk, X[t]['resp']['4']['R'], P[t]['resp']['4']['R'], cc, None, ls, 1.4, False)
        for j in range(3):
            axs[row, j].axhspan(0.98, 1.02, color=GRID, lw=0, zorder=0)
            axs[row, j].set(xscale='log', ylim=(0.7, 1.4))
        axs[row, 0].set_ylabel('%s\nratio to pkdgrav3' % title, fontsize=8)
        for j, ttl in enumerate([r'$Q$, equilateral', r'$S_3(R)$', r'response, $4^3$ sub-boxes']):
            axs[row, j].set_title('(%s) %s' % ('abcdef'[3 * row + j], ttl), loc='left', fontsize=8)
    axs[1, 0].set_xlabel(r'$k$ [$h$/Mpc]')
    axs[1, 1].set_xlabel(r'$R$ [Mpc/$h$]')
    axs[1, 2].set_xlabel(r'$k$ [$h$/Mpc]')
    ticks(axs[1, 0], [0.1, 0.2, 0.3, 0.5])
    ticks(axs[1, 1], [2, 4, 8, 16])
    ticks(axs[1, 2], [0.3, 0.5, 0.8])
    shared_legend(fig, axs[0, 0], 3)
    fig.savefig(os.path.join(out, 'galt_refit_ho.pdf'))
    plt.close(fig)


def main():
    R = json.load(open(sys.argv[1]))
    out = sys.argv[2] if len(sys.argv) > 2 else '.'
    os.makedirs(out, exist_ok=True)
    if 'fpmfit_v5' in R['stats']:
        refit(R, out)
        return
    real(R, out)
    rsd(R, out)
    higher(R, out)
    response(R, out)
    corr(R, out)
    summary(R, out)


if __name__ == '__main__':
    main()
