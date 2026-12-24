#!/usr/bin/env python3
"""Figures for the notes: host auto and cross power spectra in mass bins on the L50N512 twins (tools/halo_pk512.py),
a FastPM in-run halo finder variant (seeds combined) against pkdgrav3 + Rockstar, with Rockstar run on the FastPM
particles (fpm512, seed 63048 only) as the reference that separates the finder from the particles.

  <out>_auto.pdf, .png   P_ii^F / P_ii^P (Poisson noise removed) against k (geometric centres of the k bands), one
                         row per output, one column per M_vir bin (masses abundance matched in sample); shaded: the
                         jackknife error of the variant; dashed: Rockstar on the FastPM particles
  <out>_cross.pdf, .png  P_ij^F / P_ij^P of every pair of bins (diagonal: the autos), mode weighted over a k band,
                         one matrix per output and band; last row: Rockstar on the FastPM particles, first band
Values outside the auto panels' range are drawn as arrows at the edge.

usage: python3 plot_pk512.py PK512.json [--var x15] [--rule otf] [--snaps 20,52,70,100] [--lmax 12.5]
                             [--bands 0.1-0.3,0.3-0.6] [--out notes/fig/pk512_x15]
"""
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'
MAIN = '#1b62b2'
DIV = LinearSegmentedColormap.from_list('div', ['#1b62b2', '#8ab8ef', '#efefef', '#f5a77f', '#c4501b'])
ZOUT = {10: 4.909, 20: 2.823, 30: 1.827, 40: 1.239, 52: 0.794, 60: 0.588, 70: 0.384, 80: 0.224, 90: 0.100,
        100: 0.0}   # sahyadri output -> redshift
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'lines.linewidth': 2, 'legend.frameon': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6})


def band_k(band):
    lo, hi = (float(x) for x in band.split('-'))
    return np.sqrt(lo * hi)


def keys_upto(B, lmax):
    return [k for k in B['keys'] if float(k.split('-')[1]) <= lmax + 1e-6]


YLIM = (0.6, 1.35)


def clipped(ax, k, v, color):
    """arrows at the panel edge for values outside YLIM"""
    lo, hi = YLIM
    d = 0.025 * (hi - lo)
    for kk, vv in zip(k, v):
        if np.isfinite(vv) and vv < lo:
            ax.plot(kk, lo + d, marker='v', color=color, ms=4, clip_on=False, zorder=5)
        elif np.isfinite(vv) and vv > hi:
            ax.plot(kk, hi - d, marker='^', color=color, ms=4, clip_on=False, zorder=5)


def auto(C, var, rule, snaps, lmax, label, out):
    snaps = sorted([s for s in snaps if str(s) in C[var]], key=lambda s: -ZOUT[s])   # high z on top
    B0 = C[var][str(snaps[0])][rule]
    keys = keys_upto(B0, lmax)
    bands = list(B0['summary'].keys())
    kc = np.array([band_k(b) for b in bands])
    fig, axs = plt.subplots(len(snaps), len(keys), figsize=(7.2, 1.45 * len(snaps) + 0.7), constrained_layout=True,
                            squeeze=False, sharex=True, sharey=True)
    for r, snap in enumerate(snaps):
        B = C[var][str(snap)][rule]
        Rk = C.get('rock', {}).get(str(snap), {}).get('rock')
        for c, key in enumerate(keys):
            ax = axs[r, c]
            ax.axhspan(0.98, 1.02, color=GRID, lw=0, zorder=0)
            ax.axhline(1, color=INK2, lw=0.8, zorder=1)
            if Rk and key in Rk['summary'][bands[0]]['auto_ratio']:
                vr = np.array([Rk['summary'][b]['auto_ratio'][key][0] for b in bands])
                ax.plot(kc, vr, color=INK2, lw=1.2, ls='--', zorder=2)
                clipped(ax, kc, vr, INK2)
            if key in B['summary'][bands[0]]['auto_ratio']:
                v = np.array([B['summary'][b]['auto_ratio'][key][0] for b in bands])
                e = np.array([B['summary'][b]['auto_ratio'][key][1] for b in bands])
                ax.fill_between(kc, v - e, v + e, color=MAIN, alpha=0.2, lw=0, zorder=3)
                ax.plot(kc, v, color=MAIN, marker='o', ms=3.5, zorder=4)
                clipped(ax, kc, v, MAIN)
            ax.set(xscale='log', ylim=YLIM)
            ax.set_xticks([0.2, 0.5, 1.0], ['0.2', '0.5', '1'])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            if r == 0:
                lo, hi = key.split('-')
                ax.set_title(r'$10^{%s}$–$10^{%s}$' % (lo, hi), fontsize=8)
            if c == len(keys) - 1:
                ax.text(1.04, 0.5, 'z = %.2f' % ZOUT[snap], transform=ax.transAxes, rotation=270, va='center',
                        ha='left', fontsize=8, color=INK)
    for ax in axs[-1]:
        ax.set_xlabel(r'$k$ [$h$/Mpc]')
    for ax in axs[:, 0]:
        ax.set_ylabel(r'$P_{hh}^\mathrm{F}/P_{hh}^\mathrm{pkd}$')
    h = [plt.Line2D([], [], color=MAIN, marker='o', ms=3.5), plt.Line2D([], [], color=INK2, lw=1.2, ls='--')]
    l = [label, 'Rockstar on the same FastPM particles (seed 63048)']
    fig.legend(h, l, loc='outside upper center', ncol=2, fontsize=7.5,
               title=r'host auto power, FastPM / pkdgrav3, $M_\mathrm{vir}$ bins [$M_\odot/h$]', title_fontsize=8)
    for ext in ('pdf', 'png'):
        fig.savefig(out + '_auto.' + ext, dpi=200)
    plt.close(fig)


def matrix(B, band, keys):
    sm = B['summary'][band]
    n = len(keys)
    M = np.full((n, n), np.nan)
    for i, a in enumerate(keys):
        M[i, i] = sm['auto_ratio'][a][0]
        for j in range(i + 1, n):
            pair = '%s|%s' % (a, keys[j])
            if pair in sm['cross_ratio']:
                M[j, i] = sm['cross_ratio'][pair][0]
    return M


def cross(C, var, rule, snaps, lmax, bands, label, out):
    snaps = sorted([s for s in snaps if str(s) in C[var]], key=lambda s: -ZOUT[s])
    rows = [(var, rule, b) for b in bands]
    if 'rock' in C:
        rows.append(('rock', 'rock', bands[0]))
    fig, axs = plt.subplots(len(rows), len(snaps), figsize=(1.75 * len(snaps) + 0.9, 1.9 * len(rows) + 0.55),
                            constrained_layout=True, squeeze=False)
    im = None
    for r, (v_, rule_, band) in enumerate(rows):
        for c, snap in enumerate(snaps):
            ax = axs[r, c]
            B = C[v_][str(snap)][rule_]
            keys = keys_upto(B, lmax)
            M = matrix(B, band, keys)
            im = ax.imshow(M, cmap=DIV, vmin=0.75, vmax=1.25, origin='upper')
            for i in range(len(keys)):
                for j in range(len(keys)):
                    if np.isfinite(M[i, j]):
                        dark = abs(M[i, j] - 1) > 0.13
                        ax.text(j, i, '%.2f' % M[i, j], ha='center', va='center', fontsize=5.5,
                                color='white' if dark else INK)
            lab = [k.split('-')[0] for k in keys]
            ax.set_xticks(range(len(keys)), lab, fontsize=6, rotation=90)
            ax.set_yticks(range(len(keys)), lab, fontsize=6)
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.tick_params(length=0)
            if r == 0:
                ax.set_title('z = %.2f' % ZOUT[snap], fontsize=8)
            if c == 0:
                lo, hi = band.split('-')
                who = 'Rockstar on FastPM (seed 63048)\n' if v_ == 'rock' else ''
                ax.set_ylabel(who + r'$%s\leq k<%s\,h$/Mpc' % (lo, hi) + '\n' + r'$\log M_\mathrm{vir}$ (lower edge)',
                              fontsize=7)
    cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.02)
    cb.set_label(r'$P_{ij}^\mathrm{F}/P_{ij}^\mathrm{pkd}$', fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle('host power between mass bins, FastPM / pkdgrav3 (diagonal: auto). Top rows: %s' % label, fontsize=8)
    for ext in ('pdf', 'png'):
        fig.savefig(out + '_cross.' + ext, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('json')
    ap.add_argument('--var', default='x15')
    ap.add_argument('--rule', default='otf')
    ap.add_argument('--label', default='FastPM, current best (x15: so_excl, split_rout 1.5), 2 seeds')
    ap.add_argument('--snaps', default='20,52,70,100')
    ap.add_argument('--lmax', type=float, default=12.5)
    ap.add_argument('--bands', default='0.1-0.3,0.3-0.6')
    ap.add_argument('--out', default='pk512')
    a = ap.parse_args()
    with open(a.json) as f:
        C = json.load(f)['combined']
    snaps = [int(x) for x in a.snaps.split(',')]
    auto(C, a.var, a.rule, snaps, a.lmax, a.label, a.out)
    cross(C, a.var, a.rule, snaps, a.lmax, a.bands.split(','), a.label, a.out)
    print('wrote', a.out + '_auto.{pdf,png}', a.out + '_cross.{pdf,png}')


if __name__ == '__main__':
    main()
