#!/usr/bin/env python3
"""Figure for the neural-correction test (notes sec:emu): (left) host counts of FastPM, corrected and variant particles
over pkdgrav3's, per bin of log10 Mvir (own masses, raw Rockstar with Rockstar's parent rule); (right) on the
Lagrangian grid, the correlation of the predicted with the true correction and their power ratio, per k_q.

    plot_emu.py [--halos results/emu/halos_S14k_var_s2_z0.json] [--diag results/emu/diag_S_z0_it14000.json]
                [--out notes/fig/emu_S14k.pdf]
"""
import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'
CAT = ['#257de0', '#f47230', '#00b894', '#f2a600']                    # categorical slots 1-4 (as plot_sweep.py)
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'lines.linewidth': 2, 'legend.frameon': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6})
SERIES = [('fpm', 'FastPM', INK2, '-'), ('full', 'corrected', CAT[0], '-'), ('pos', 'positions only', CAT[1], '-'),
          ('vel', 'velocities only', CAT[2], '-'), ('lp4', r'low-passed, $\sigma_q=4$', CAT[3], '--')]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    R = os.path.join(HERE, '..', 'results', 'emu')
    ap.add_argument('--halos', default=os.path.join(R, 'halos_S14k_var_s2_z0.json'))
    ap.add_argument('--diag', default=os.path.join(R, 'diag_S_z0_it14000.json'))
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'notes', 'fig', 'emu_S14k.pdf'))
    a = ap.parse_args()
    H = json.load(open(a.halos))['cats']
    D = json.load(open(a.diag))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    for key, lab, c, ls in SERIES:
        if key not in H:
            continue
        co = H[key]['counts_own']
        m = np.array(sorted(float(b) for b in co)) + 0.25
        nf = np.array([co['%.1f' % (x - 0.25)][0] for x in m], float)
        npk = np.array([co['%.1f' % (x - 0.25)][1] for x in m], float)
        ax.plot(m, nf / npk, color=c, ls=ls, marker='o', ms=3.5, label=lab, zorder=3 if key != 'fpm' else 4)
    ax.axhline(1, color=INK2, lw=0.8, zorder=1)
    ax.set_xlabel(r'$\log_{10} M_\mathrm{vir}$ [$M_\odot/h$], bins of 0.5')
    ax.set_ylabel(r'hosts $N_F/N_P$')
    ax.set_ylim(0.5, 1.05)
    ax.legend(loc='lower right', fontsize=8)
    ax.set_title('Hosts, seed 114160, $z=0$', fontsize=9, color=INK)
    u = D['L'] / D['N']
    for q, lab, c in (('dpsi', 'displacement', CAT[0]), ('dv', 'velocity', CAT[1])):
        S = D['spectra'][q]
        k = np.array(S['k'])
        ok = k > 0.35  # the shells below hold a few modes
        bx.plot(k[ok], np.array(S['r'])[ok], color=c, ls='-', label=r'%s: $r$' % lab)
        bx.plot(k[ok], np.array(S['Ppred_over_Ptrue'])[ok], color=c, ls='--', label=r'%s: $P_\mathrm{pred}/P_\mathrm{true}$' % lab)
    bx.axvline(np.pi / u, color=INK2, lw=0.8, ls=':')
    bx.text(np.pi / u * 0.93, 0.80, 'lattice\nNyquist', ha='right', va='top', fontsize=7.5, color=INK2)
    bx.axvspan(1, 23, color=GRID, alpha=0.5, lw=0, zorder=0)
    bx.set_xscale('log')
    bx.set_xlim(0.35, 60)
    bx.set_ylim(0, 1.2)
    bx.set_xlabel(r'Lagrangian $k_q$ [$h$/Mpc]')
    bx.set_ylabel('predicted against true correction')
    bx.legend(loc='upper left', fontsize=7.5, ncol=2, columnspacing=1.0, handlelength=1.8)
    bx.set_title('Model S after 14,000 steps', fontsize=9, color=INK)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out)
    fig.savefig(a.out.replace('.pdf', '.png'), dpi=150)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
