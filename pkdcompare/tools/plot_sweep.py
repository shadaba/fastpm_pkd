#!/usr/bin/env python3
"""Figures for the notes from the analysis files (ana/<run>_o<i>.npz of compare_snap.py).

usage: plot_sweep.py <ana dir> <out dir>
Writes pk_steps.pdf (P ratio and r(k) vs k for several step counts, B = 2) and hmf_B.pdf (halo count ratio vs
particle number for several B, 80 steps).
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ANA, OUT = sys.argv[1], sys.argv[2]
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'
BLUE_RAMP = ['#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#0e3d7e']    # ordinal: few -> many steps
CAT = ['#257de0', '#f47230', '#00b894', '#f2a600']                    # categorical slots 1-4
MARK = ['o', 's', '^', 'D']
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'lines.linewidth': 2, 'legend.frameon': False})


def load(run, o):
    f = os.path.join(ANA, '%s_o%d.npz' % (run, o))
    return np.load(f) if os.path.exists(f) else None


def pk_steps():
    runs = [(10, 'lin_s10_B2_ns'), (20, 'lin_s20_B2_ns'), (40, 'lin_s40_B2'), (80, 'lin_s80_B2_ns'),
            (160, 'lin_s160_B2_ns')]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    for col, (o, z) in enumerate([(46, 1.0), (100, 0.0)]):
        a1, a2 = axs[0, col], axs[1, col]
        for (S, run), c in zip(runs, BLUE_RAMP):
            d = load(run, o)
            if d is None:
                continue
            ok = d['nmodes'] > 0
            k = d['k'][ok]
            a1.plot(k, (d['Pff'] / d['Ppp'])[ok], color=c, label='%d steps' % S)
            a2.plot(k, d['r'][ok], color=c)
            a1.annotate('%d' % S, (k[-1], (d['Pff'] / d['Ppp'])[ok][-1]), xytext=(3, 0),
                        textcoords='offset points', color=INK2, fontsize=8, va='center')
        for a in (a1, a2):
            a.set_xscale('log')
            a.axhline(1, color=INK2, lw=0.8)
            a.grid(True, color=GRID, lw=0.6)
        a1.axhspan(0.99, 1.01, color=GRID, lw=0)
        a1.set_ylim(0, 1.1)
        a2.set_ylim(0.5, 1.02)
        a1.set_title('z = %.0f' % z, color=INK, fontsize=10)
        a2.set_xlabel(r'$k$ [$h\,$Mpc$^{-1}$]')
    axs[0, 0].set_ylabel(r'$P_\mathrm{FastPM}/P_\mathrm{pkdgrav3}$')
    axs[1, 0].set_ylabel(r'$r(k)$')
    axs[0, 0].legend(loc='lower left', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'pk_steps.pdf'))


def hmf_B():
    runs = [('1', 'lin_s80_B1'), ('1.5', 'lin_s80_B1.5_ns'), ('2', 'lin_s80_B2_ns'), ('3', 'lin_s80_B3')]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for col, (o, z) in enumerate([(46, 1.0), (100, 0.0)]):
        a = axs[col]
        for (B, run), c, m in zip(runs, CAT, MARK):
            d = load(run, o)
            if d is None or len(d['hp']) == 0:
                continue
            e, hf, hp = d['nedges'], d['hf'], d['hp']
            ok = hp >= 30
            nc = np.sqrt(e[:-1] * e[1:])[ok]
            a.plot(nc, (hf / np.maximum(hp, 1))[ok], color=c, marker=m, ms=5, label='B = %s' % B)
        a.set_xscale('log')
        a.axhline(1, color=INK2, lw=0.8)
        a.grid(True, color=GRID, lw=0.6)
        a.set_ylim(0, 1.3)
        a.set_xlabel('FOF halo particles (b = 0.2)')
        a.set_title('z = %.0f, 80 steps' % z, color=INK, fontsize=10)
    axs[0].set_ylabel(r'$N_\mathrm{halo}^\mathrm{FastPM}/N_\mathrm{halo}^\mathrm{pkdgrav3}$')
    axs[0].legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'hmf_B.pdf'))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    pk_steps()
    hmf_B()
