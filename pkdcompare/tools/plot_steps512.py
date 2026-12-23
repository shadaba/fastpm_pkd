#!/usr/bin/env python3
"""Figure of the L50N512 time-step test (tools/step_test.py; notes sec:steps512).

  plot_steps512.py [--res results/steps512] [--rule cal] [--out notes/fig/steps512_b1.pdf]

One panel per 0.5-dex bin of log10 Mvir (10 to 12): the mean per-halo b1 ratio FastPM/pkdgrav3 against 1+z, seeds
63048 and 114160 combined (inverse-variance mean), one line per schedule (s40, s60, s100: one hue, darker = more steps;
e40 and s40B3, if present: their own hues, dashed). Shaded: the standard error of s40. The schedules share ICs and
seeds, so their differences are much better measured than that band: see the notes for the seed-to-seed scatter.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

import tables_steps512 as T

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'
CAT = ['#257de0', '#f47230', '#00b894', '#f2a600']                    # categorical slots 1-4 (as plot_sweep.py)
STYLE = {'s40': ('40 linear in $a$ (production)', '#8ab8ef', '-'),
         's60': ('60 linear', '#257de0', '-'),
         's100': ('100 linear', '#0a2f58', '-'),
         'e40': (r'40, uniform in $\ln a$ after $a=0.2$', CAT[1], '--'),
         's40B3': ('40 linear, $B=3$', CAT[2], '--')}
SNAPS = (10, 20, 30, 40, 52, 60, 70, 80, 90, 100)
Z = {100: 0.0, 90: 0.10, 80: 0.22, 70: 0.38, 60: 0.59, 52: 0.79, 40: 1.24, 30: 1.83, 20: 2.82, 10: 4.91}
BINS = (10.0, 10.5, 11.0, 11.5)
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'lines.linewidth': 2, 'legend.frameon': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--res', default=os.path.join(HERE, '..', 'results', 'steps512'))
    ap.add_argument('--rule', default='cal', choices=('otf', 'cal'))
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'notes', 'fig', 'steps512_b1.pdf'))
    a = ap.parse_args()
    R = T.load(a.res)
    scheds = [s for s in STYLE if all('%s_s%d' % (s, sd) in R for sd in T.SEEDS)]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True, sharex=True, sharey=True)
    x = np.array([1 + Z[s] for s in SNAPS])
    for ax, lo in zip(axs.ravel(), BINS):
        for s in scheds:
            lab, c, ls = STYLE[s]
            c2 = [T.cell(R, s, snap, a.rule, lo) for snap in SNAPS]
            v = np.array([c[0] if c else np.nan for c in c2])
            e = np.array([c[1] if c else np.nan for c in c2])
            ok = np.isfinite(v)
            if s == 's40':
                ax.fill_between(x[ok], (v - e)[ok], (v + e)[ok], color=GRID, alpha=0.9, lw=0, zorder=0)
            ax.plot(x[ok], v[ok], color=c, ls=ls, marker='o', ms=3.5, label=lab, zorder=3)
        ax.axhspan(0.98, 1.02, color=GRID, lw=0, zorder=0, alpha=0.6)
        ax.axhline(1, color=INK2, lw=0.8, zorder=1)
        ax.set(ylim=(0.8, 1.2), title=r'$10^{%g}\leq M_\mathrm{vir}<10^{%g}\,h^{-1}M_\odot$' % (lo, lo + 0.5))
    axs[0, 0].set_xscale('log')                 # shared: once, then the locators (a scale change resets them)
    for ax in axs.ravel():
        ax.xaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3, 4, 6]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks([1, 1.5, 2, 3, 4, 6], ['0', '0.5', '1', '2', '3', '5'])
        ax.grid(False, which='minor')
    for ax in axs[-1]:
        ax.set_xlabel('$z$')
    for ax in axs[:, 0]:
        ax.set_ylabel(r'$b_1^\mathrm{FastPM}/b_1^\mathrm{pkdgrav3}$')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside upper center', ncol=3)
    fig.savefig(a.out)
    print('wrote', a.out, 'schedules', scheds)


if __name__ == '__main__':
    main()
