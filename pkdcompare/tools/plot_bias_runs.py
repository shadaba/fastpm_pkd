#!/usr/bin/env python3
"""Figure for the notes: host bias ratio FastPM/pkdgrav3 of two FastPM runs, from tools/halo_pk_bins.py output.

(a) b_F/b_P (P_hm/P_mm, first k band) against the Mvir bin, one colour per output; solid: RUN, dashed: REF;
    error bars: octant jackknife (RUN only);
(b) rms of b_F/b_P - 1 over the bins 10^10 - 10^13.5 present at both runs, against z, for every output.

usage: python3 plot_bias_runs.py RUN.json REF.json [--labels v23,old] [--snaps 100,52,30,20] [--binning mass]
                                 [--out notes/fig/r3_bias_runs.pdf]
"""
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'
LINES4 = ['#0a2f58', '#1b62b2', '#3d8be6', '#7fb0ee']     # as plot_pkbins.py: one hue, dark (low z) -> light
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'lines.linewidth': 2, 'legend.frameon': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6})


def bias(d, binning, band):
    """{snap: (z, {bin: (value, err)})} of bias_ratio in the given k band."""
    out = {}
    for s in d['snaps']:
        b = s['binnings'][binning]['summary'][band]['bias_ratio']
        out[s['snap']] = (s['z'], {k: tuple(v) for k, v in b.items()})
    return out


def centre(key):
    lo, hi = (float(x) for x in key.split('-'))
    return 0.5 * (lo + hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('ref')
    ap.add_argument('--labels', default='v23,old')
    ap.add_argument('--snaps', default='100,52,30,20')
    ap.add_argument('--binning', default='mass')
    ap.add_argument('--out', default='r3_bias_runs.pdf')
    a = ap.parse_args()
    lrun, lref = a.labels.split(',')
    d_run, d_ref = json.load(open(a.run)), json.load(open(a.ref))
    band = '0-0.1'
    run, ref = bias(d_run, a.binning, band), bias(d_ref, a.binning, band)
    snaps = [int(x) for x in a.snaps.split(',')]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={'width_ratios': [1.35, 1]})
    ax.axhspan(0.98, 1.02, color='#d9d9d9', alpha=0.6, lw=0, zorder=0)
    for i, s in enumerate(snaps):
        z, bv = run[s]
        _, br = ref[s]
        keys = [k for k in bv if k in br and float(k.split('-')[0]) < 13.5]
        x = np.array([centre(k) for k in keys])
        c = LINES4[i % 4]
        ax.errorbar(x, [bv[k][0] for k in keys], yerr=[bv[k][1] for k in keys], color=c, marker='o', ms=4,
                    lw=1.6, capsize=0, label=f'z = {z:.2f}')
        ax.plot(x, [br[k][0] for k in keys], color=c, lw=1.2, ls='--')
    ax.plot([], [], color=INK2, lw=1.6, label=lrun)
    ax.plot([], [], color=INK2, lw=1.2, ls='--', label=lref)
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_xlabel(r'$\log_{10} M_{\rm vir}$ [$h^{-1}M_\odot$] (bin centre)')
    ax.set_ylabel(r'$b_F/b_P$, $k<0.1\,h$/Mpc')
    ax.set_ylim(0.88, 1.165)
    ax.legend(fontsize=7, ncol=3, loc='upper right', handlelength=2.2, columnspacing=1.0)
    ax.text(0.0, 1.02, '(a)', transform=ax.transAxes, fontsize=9, color=INK)

    zs, rr, rf = [], [], []
    for s in sorted(run, key=lambda s: run[s][0]):
        z, bv = run[s]
        _, br = ref[s]
        keys = [k for k in bv if k in br and float(k.split('-')[0]) < 13.5]
        zs.append(z)
        rr.append(np.sqrt(np.mean([(bv[k][0] - 1) ** 2 for k in keys])))
        rf.append(np.sqrt(np.mean([(br[k][0] - 1) ** 2 for k in keys])))
    bx.plot(zs, rr, color=LINES4[0], marker='o', ms=4, lw=1.6, label=lrun)
    bx.plot(zs, rf, color=LINES4[0], marker='o', ms=4, lw=1.2, ls='--', mfc='white', label=lref)
    bx.set_xlabel('$z$')
    bx.set_ylabel(r'rms of $b_F/b_P-1$ over the bins')
    bx.set_ylim(0, None)
    bx.legend(fontsize=7.5, loc='lower right')
    bx.text(0.0, 1.02, '(b)', transform=bx.transAxes, fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(a.out)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
