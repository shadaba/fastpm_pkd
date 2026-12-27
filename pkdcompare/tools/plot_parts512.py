#!/usr/bin/env python3
"""Figure for the 512^3 test of ysl15's parts (v23, two seeds; steptest_parts.py and steptest_rms.py outputs).

(a) What moves the mean b1 ratio of the 10^10-10^10.5 hosts, step by step: the change per step (per seed on the same
    particles, mean of the seeds; bars = half the seed-to-seed difference).
(b) Accuracy score: rms over 10^10-10^11.5 of (b1 ratio - 1), per seed, mean of the seeds, against z.

Usage: plot_parts512.py PARTS_CAL.json RMS.json --out notes/fig/parts512_v23.pdf
"""
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'
CAT = ['#257de0', '#f47230', '#00b894', '#f2a600']                    # categorical slots 1-4 (as plot_sweep.py)
Z_OF = {10: 4.91, 20: 2.82, 30: 1.83, 40: 1.24, 52: 0.79, 60: 0.59, 70: 0.38, 80: 0.22, 90: 0.10, 100: 0.00}
STEPS = [('v23base-s40', 'bug fix, old finder', INK2, 'o'),
         ('v23y15-v23base', r'+ so\_excl, rout 1.5, rsym', CAT[0], 's'),
         ('v23ysl15-v23y15', r'+ split\_so, split\_ll2', CAT[3], 'D'),
         ('v23ysl15-ysl15', 'bug fix, ysl15', CAT[1], '^')]
RUNS = [('v23base', 'cal', 'old finder (v23)', INK2, 'o', '-'),
        ('v23ysl15', 'cal', 'ysl15 (v23), host rule at $R_\\mathrm{vir}$', CAT[0], 's', '-'),
        ('v23ysl15', 'law', 'ysl15 (v23), at $[1+0.4(1-a)]R_\\mathrm{vir}$', CAT[2], 'D', '-'),
        ('ysl15', 'cal', 'ysl15 (v22, with the bug)', CAT[1], '^', '--')]


def style(ax):
    ax.set_xscale('log')
    ax.set_xticks([1, 1.5, 2, 3, 4, 6])
    ax.set_xticklabels(['0', '0.5', '1', '2', '3', '5'])
    ax.minorticks_off()
    ax.set_xlim(0.95, 6.3)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('parts')
    ap.add_argument('rms')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    P = json.load(open(a.parts))
    R = json.load(open(a.rms))
    plt.rcParams.update({'font.size': 8, 'text.usetex': False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for i, (key, lab, col, mk) in enumerate(STEPS):
        d = P['diffs'][key]
        sn = sorted(int(s) for s in d)
        z = [(1 + Z_OF[s]) * 10 ** (0.006 * (i - 1.5)) for s in sn]
        y = [d[str(s)]['10.0'][0] for s in sn]
        e = [d[str(s)]['10.0'][1] for s in sn]
        ax1.errorbar(z, y, yerr=e, color=col, marker=mk, ms=4, lw=1.4, elinewidth=0.9, capsize=0,
                     label=lab.replace('\\_', '_'), mec='white', mew=0.6)
    ax1.axhline(0, color=INK2, lw=0.8)
    ax1.set_xlabel('$z$ (axis in $1+z$, log)', color=INK)
    ax1.set_ylabel(r'change of $b_F/b_P$, $10^{10}$-$10^{10.5}$ hosts', color=INK)
    ax1.set_title('(a) what moves the lowest bin', fontsize=8.5, color=INK, loc='left')
    ax1.legend(frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, labelcolor=INK)
    style(ax1)
    for key, rule, lab, col, mk, ls in RUNS:
        ps = R['runs'][key]['per_snap']
        sn = sorted(int(s) for s in ps)
        ax2.plot([1 + Z_OF[s] for s in sn], [ps[str(s)][rule] for s in sn], color=col, marker=mk, ms=4, lw=1.4, ls=ls,
                 label=lab, mec='white', mew=0.6)
    ax2.set_xlabel('$z$ (axis in $1+z$, log)', color=INK)
    ax2.set_ylabel(r'rms of $b_F/b_P-1$, $10^{10}$-$10^{11.5}$', color=INK)
    ax2.set_ylim(0, None)
    ax2.set_title('(b) accuracy of the mean $b_1$ per bin', fontsize=8.5, color=INK, loc='left')
    ax2.legend(frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1, labelcolor=INK)
    style(ax2)
    fig.tight_layout()
    fig.savefig(a.out)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
