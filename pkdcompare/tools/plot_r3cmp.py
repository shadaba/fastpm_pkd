#!/usr/bin/env python3
"""Figures for the notes: FastPM L200N2048 r3 against the pkdgrav3 production r3 run (job cmp2048).

  r3cmp_matter.pdf  (a) P_F / P_P of the 0.8 % subsample (same IDs in both codes), (b) 1 - r(k), per redshift;
  r3cmp_hmf.pdf     host mass function ratio, (a) calibrated Mvir, (b) FastPM's own Mvir;
  r3cmp_bias.pdf    (a) large-scale bias ratio b_F / b_P per Mvir bin, (b) matched fraction of pkdgrav3 hosts,
                    (c) scatter of log10 Mvir_F / Mvir_P of matched pairs;
  r3cmp_split.pdf   mean b1 of the top minus the bottom quartile of c (a: z = 0, b: z = 0.79) and of alpha (c: z = 0).

Inputs: pk.json and halo.json of pk_pkc.py and halo_cmp_pq.py (results/prod2048/cmp2048).
usage: python3 plot_r3cmp.py [results/prod2048/cmp2048] [notes/fig]
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'results', 'prod2048', 'cmp2048')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'notes', 'fig')

INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'
CAT = ['#257de0', '#f47230', '#00b894', '#f2a600']                    # categorical slots 1-4 (as plot_sweep.py)
SEQ = ['#8ab8ef', '#5c9ce9', '#257de0', '#1b62b2', '#124884', '#0a2f58']  # one hue, light (high z) -> dark (z = 0)
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'lines.linewidth': 2, 'legend.frameon': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6})


def seq(n):
    """n steps of the ramp, spread over its whole range (darkest last)"""
    i = np.round(np.linspace(0, len(SEQ) - 1, n)).astype(int)
    return [SEQ[j] for j in i]


def matter(P):
    steps = [s for s in P['steps'] if 'error' not in s]
    want = [124, 525, 928, 1524, 2126]
    steps = sorted([s for s in steps if s['step'] in want], key=lambda s: -s['z'])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    for s, c in zip(steps, seq(len(steps))):
        k = np.asarray(s['k'])
        ok = k <= 0.5 * np.pi * s['ng'] / s['L'] * 1.001
        a1.plot(k[ok], np.asarray(s['ratio'], float)[ok], color=c, label='z = %.2f' % s['z'])
        a2.plot(k[ok], 1 - np.asarray(s['r'], float)[ok], color=c, label='z = %.2f' % s['z'])
    a1.axhspan(0.99, 1.01, color=GRID, lw=0, zorder=0)
    a1.set(xscale='log', xlabel=r'$k$ [$h$/Mpc]', ylabel=r'$P_\mathrm{FastPM}/P_\mathrm{pkdgrav3}$', ylim=(0.4, 1.1))
    a1.set_title('(a) matter power, same particles', loc='left', fontsize=9)
    a2.set(xscale='log', yscale='log', xlabel=r'$k$ [$h$/Mpc]', ylabel=r'$1-r(k)$', ylim=(1e-6, 1))
    a2.set_title('(b) cross-correlation', loc='left', fontsize=9)
    a1.legend(loc='lower left', fontsize=8)
    fig.savefig(os.path.join(OUT, 'r3cmp_matter.pdf'))
    plt.close(fig)


def merged(e, nf, npk, nmin=400):
    """merge 0.1 dex bins from the high-mass end until pkdgrav3 has >= nmin hosts; returns centre, ratio, error"""
    out = []
    i = len(npk) - 1
    while i >= 0:
        j, sP, sF = i, 0, 0
        while j >= 0 and sP < nmin:
            sP += npk[j]
            sF += nf[j]
            j -= 1
        if sP >= nmin:
            lo, hi = e[j + 1], e[i + 1]
            out.append((0.5 * (lo + hi), sF / sP, np.sqrt(sF) / sP))
        i = j
    out.sort()
    return np.array(out).T if out else np.zeros((3, 0))


def hmf(H):
    snaps = {s['snap']: s for s in H['snaps'] if 'error' not in s}
    show = [s for s in (20, 52, 100) if s in snaps]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True, sharey=True)
    for key, ax, ttl in (('F', axes[0], '(a) calibrated $M_\\mathrm{vir}$'),
                         ('F_own', axes[1], "(b) FastPM's own $M_\\mathrm{vir}$")):
        for s, c in zip(show, seq(len(show))):
            r = snaps[s]
            e = np.asarray(r['hmf']['edges'])
            x, y, dy = merged(e, np.asarray(r['hmf'][key]), np.asarray(r['hmf']['P']))
            m = x >= 10.0
            ax.fill_between(x[m], (y - dy)[m], (y + dy)[m], color=c, alpha=0.18, lw=0)
            ax.plot(x[m], y[m], color=c, label='z = %.2f' % r['z'])
        ax.axhspan(0.98, 1.02, color=GRID, lw=0, zorder=0)
        ax.set(xlabel=r'$\log_{10} M_\mathrm{vir}$ [$M_\odot/h$]', ylim=(0.5, 1.3))
        ax.set_title(ttl, loc='left', fontsize=9)
    axes[0].set_ylabel(r'$N_\mathrm{FastPM}/N_\mathrm{pkdgrav3}$ (hosts)')
    axes[1].legend(loc='lower left', fontsize=8)
    fig.savefig(os.path.join(OUT, 'r3cmp_hmf.pdf'))
    plt.close(fig)


def bias(H):
    snaps = sorted([s for s in H['snaps'] if 'error' not in s and s['snap'] in (20, 40, 52, 70, 100)],
                   key=lambda s: -s['z'])
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.2, 2.7), constrained_layout=True)
    for r, c in zip(snaps, seq(len(snaps))):
        x, b, n = [], [], []
        for cl in r['clustering']:
            if cl['summary'] is None or cl['spec']['nP'] < 200:
                continue
            x.append(0.5 * (cl['lo'] + cl['hi']))
            b.append(cl['summary']['bratio_0.1'])
        a1.plot(x, b, color=c, marker='o', ms=4, label='z = %.2f' % r['z'])
        mx = [0.5 * (m['lo'] + m['hi']) for m in r['match'] if m and m['n_P'] >= 200]
        a2.plot(mx, [m['matched'] for m in r['match'] if m and m['n_P'] >= 200], color=c, marker='o', ms=4,
                label='z = %.2f' % r['z'])
        a3.plot(mx, [m['Mvir'][1] for m in r['match'] if m and m['n_P'] >= 200 and m['Mvir']], color=c, marker='o',
                ms=4)
    a1.axhspan(0.98, 1.02, color=GRID, lw=0, zorder=0)
    a1.set(xlabel=r'$\log_{10} M_\mathrm{vir}$', ylabel=r'$b_\mathrm{FastPM}/b_\mathrm{pkdgrav3}$ ($k<0.1\,h$/Mpc)', ylim=(0.85, 1.15))
    a1.set_title('(a) halo bias', loc='left', fontsize=9)
    a2.set(xlabel=r'$\log_{10} M_\mathrm{vir}$ (pkdgrav3)', ylabel='matched fraction',
           ylim=(0, 1.02))
    a2.set_title('(b) pkdgrav3 hosts matched', loc='left', fontsize=9)
    a3.set(xlabel=r'$\log_{10} M_\mathrm{vir}$ (pkdgrav3)', ylabel=r'half-width of $\log_{10} M_F/M_P$', ylim=(0, None))
    a3.set_title('(c) mass scatter, pairs', loc='left', fontsize=9)
    a2.legend(loc='lower right', fontsize=7)
    fig.savefig(os.path.join(OUT, 'r3cmp_bias.pdf'))
    plt.close(fig)


def split(H):
    snaps = {s['snap']: s for s in H['snaps'] if 'error' not in s}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), constrained_layout=True, sharey=True)
    panels = [(100, (('P_c', 'pkdgrav3', INK), ('F_c', 'FastPM, painted $c$', CAT[0]),
                     ('F_c_own', "FastPM, own $c$", CAT[1])), '(a) split by $c$'),
              (52, (('P_c', 'pkdgrav3', INK), ('F_c', 'FastPM, painted $c$', CAT[0]),
                    ('F_c_own', "FastPM, own $c$", CAT[1])), '(b) split by $c$'),
              (100, (('P_alpha', 'pkdgrav3', INK), ('F_alpha', r'FastPM', CAT[0])), r'(c) split by $\alpha$')]
    for ax, (s, series, ttl) in zip(axes, panels):
        if s not in snaps:
            continue
        r = snaps[s]
        bins = r['secondary']['bins']
        xc = np.array([0.5 * (lo + hi) for lo, hi in bins])
        for j, (key, lab, c) in enumerate(series):
            rows = r['secondary'][key]
            ok = [i for i, v in enumerate(rows) if v is not None]
            dx = (j - 0.5 * (len(series) - 1)) * 0.06
            ax.errorbar(xc[ok] + dx, [rows[i]['d'] for i in ok], [rows[i]['err'] for i in ok], color=c, marker='o',
                        ms=4, lw=1.5, capsize=0, label=lab)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set(xlabel=r'$\log_{10} M_\mathrm{vir}$')
        ax.set_title('%s, z = %.2f' % (ttl, r['z']), loc='left', fontsize=9)
    axes[0].set_ylabel(r'$\langle b_1\rangle_\mathrm{top\,25\%} - \langle b_1\rangle_\mathrm{bottom\,25\%}$')
    axes[0].legend(loc='upper right', fontsize=7)
    axes[2].legend(loc='upper left', fontsize=7)
    fig.savefig(os.path.join(OUT, 'r3cmp_split.pdf'))
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    pk = os.path.join(RES, 'pk.json')
    if os.path.exists(pk):
        matter(json.load(open(pk)))
    hj = os.path.join(RES, 'halo.json')
    if os.path.exists(hj):
        H = json.load(open(hj))
        hmf(H)
        bias(H)
        split(H)


if __name__ == '__main__':
    main()
