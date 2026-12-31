#!/usr/bin/env python3
"""Figures for the notes: halo auto and cross power spectra in mass bins, FastPM r3 against pkdgrav3 r3
(tools/halo_pk_bins.py).

  <prefix>_auto.pdf   P_ii^F / P_ii^P (Poisson noise removed) against k, one panel per Mvir bin, one line per output,
                      shaded: octant-jackknife error; with --ref, the reference variant as thin dashed lines
  <prefix>_cross.pdf  P_ij^F / P_ij^P of every pair of bins (diagonal: the autos), mode weighted over a k band, one
                      matrix per output and band

usage: python3 plot_pkbins.py PKBINS.json [--ref OTHER.json] [--out notes/fig/r3pk] [--binning mass|am]
                              [--snaps 100,52,30,20] [--lmax 13.0] [--ref-label 'old run']
"""
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'
SEQ = ['#8ab8ef', '#5c9ce9', '#257de0', '#1b62b2', '#124884', '#0a2f58']   # one hue, light (low mass) -> dark (high)
LINES = {1: ['#1b62b2'], 2: ['#0a2f58', '#5c9ce9'], 3: ['#0a2f58', '#1b62b2', '#5c9ce9'],
         4: ['#0a2f58', '#1b62b2', '#3d8be6', '#7fb0ee']}   # lines: evenly spaced lightness, lightest still visible
DIV = LinearSegmentedColormap.from_list('div', ['#1b62b2', '#8ab8ef', '#efefef', '#f5a77f', '#c4501b'])
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'lines.linewidth': 2, 'legend.frameon': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6})


def seq(n):
    i = np.round(np.linspace(0, len(SEQ) - 1, n)).astype(int)
    return [SEQ[j] for j in i]


def ratio_k(B, a, b=None):
    """P^F / P^P per k bin for the pair (a, b) (auto if b is None): value and jackknife error"""
    na = '%s:%s' % (a, a if b is None else b)
    F, P = np.asarray(B['spectra']['F:' + na]), np.asarray(B['spectra']['P:' + na])
    with np.errstate(invalid='ignore', divide='ignore'):
        R = F / P
    nj = R.shape[0] - 1
    err = np.sqrt((nj - 1) / nj * np.sum((R[1:] - R[1:].mean(0)) ** 2, axis=0))
    return R[0], err


def keys_upto(B, lmax):
    return [k for k in B['keys'] if float(k.split('-')[1]) <= lmax + 1e-6]


def auto(J, ref, snaps, binning, lmax, out):
    S = {s['snap']: s for s in J['snaps']}
    R = {s['snap']: s for s in ref['snaps']} if ref else {}
    snaps = [s for s in snaps if s in S]
    snaps.sort(key=lambda s: S[s]['z'])                     # low z first: darkest
    cols = LINES[len(snaps)] if len(snaps) in LINES else seq(len(snaps))[::-1]   # dark (low z) -> light
    keys = keys_upto(S[snaps[0]]['binnings'][binning], lmax)
    nc = 3 if len(keys) > 4 else 2
    nr = int(np.ceil(len(keys) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(7.2, 2.15 * nr + 0.45), constrained_layout=True, squeeze=False,
                            sharex=True, sharey=True)
    for ax, key in zip(axs.ravel(), keys):
        for snap, c in zip(snaps, cols):
            s = S[snap]
            B = s['binnings'][binning]
            if key not in B['keys']:
                continue
            k = np.asarray(s['k'])
            v, e = ratio_k(B, key)
            ok = np.isfinite(v)
            ax.fill_between(k[ok], (v - e)[ok], (v + e)[ok], color=c, alpha=0.2, lw=0)
            ax.plot(k[ok], v[ok], color=c, label='z = %.2f' % s['z'])
            if snap in R and key in R[snap]['binnings'][binning]['keys']:
                vr, _ = ratio_k(R[snap]['binnings'][binning], key)
                ax.plot(k[ok], vr[ok], color=c, lw=1, ls='--')
        ax.axhspan(0.98, 1.02, color=GRID, lw=0, zorder=0)
        ax.axhline(1, color=INK2, lw=0.8, zorder=1)
        ax.set(xscale='log', ylim=(0.8, 1.5))
        lo, hi = key.split('-')
        ax.set_title(r'$10^{%s}\leq M_\mathrm{vir}<10^{%s}\,M_\odot/h$' % (lo, hi), loc='left', fontsize=8)
    for ax in axs[-1]:
        ax.set_xlabel(r'$k$ [$h$/Mpc]')
    for ax in axs[:, 0]:
        ax.set_ylabel(r'$P_{hh}^\mathrm{FastPM}/P_{hh}^\mathrm{pkdgrav3}$')
    for ax in axs.ravel()[len(keys):]:
        ax.set_visible(False)
    h, l = axs[0, 0].get_legend_handles_labels()
    if ref:
        h.append(plt.Line2D([], [], color=INK2, lw=1, ls='--'))
        l.append(ref.get('label', 'reference'))
    fig.legend(h, l, loc='outside upper center', ncol=len(l), fontsize=7.5)
    fig.savefig(out + '_auto.pdf')
    plt.close(fig)


def matrix(B, band, keys):
    sm = B['summary'][band]
    n = len(keys)
    M = np.full((n, n), np.nan)
    E = np.full((n, n), np.nan)
    for i, a in enumerate(keys):
        M[i, i], E[i, i] = sm['auto_ratio'][a]
        for j in range(i + 1, n):
            v, e = sm['cross_ratio']['%s|%s' % (a, keys[j])]
            M[j, i], E[j, i] = v, e
    return M, E


def cross(J, snaps, binning, lmax, bands, out):
    S = {s['snap']: s for s in J['snaps']}
    snaps = [s for s in snaps if s in S]
    fig, axs = plt.subplots(len(bands), len(snaps), figsize=(1.85 * len(snaps) + 0.8, 1.95 * len(bands) + 0.4),
                            constrained_layout=True, squeeze=False)
    im = None
    for r, band in enumerate(bands):
        for c, snap in enumerate(snaps):
            ax = axs[r, c]
            B = S[snap]['binnings'][binning]
            keys = keys_upto(B, lmax)
            M, E = matrix(B, band, keys)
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
                ax.set_title('z = %.2f' % S[snap]['z'], fontsize=8)
            if c == 0:
                lo, hi = band.split('-')
                ax.set_ylabel(r'$%s\leq k<%s$' % (lo, hi) + '\n' + r'$\log M_\mathrm{vir}$ (lower edge)', fontsize=7)
    cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.02)
    cb.set_label(r'$P_{ij}^\mathrm{FastPM}/P_{ij}^\mathrm{pkdgrav3}$', fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(out + '_cross.pdf')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('json')
    ap.add_argument('--ref')
    ap.add_argument('--ref-label', help='legend name of --ref (default: its label, or "reference")')
    ap.add_argument('--out', default='r3pk')
    ap.add_argument('--binning', default='mass')
    ap.add_argument('--snaps', default='100,52,30,20')
    ap.add_argument('--lmax', type=float, default=13.0)
    ap.add_argument('--bands', default='0-0.1,0.1-0.3')
    a = ap.parse_args()
    with open(a.json) as f:
        J = json.load(f)
    ref = None
    if a.ref:
        with open(a.ref) as f:
            ref = json.load(f)
        if a.ref_label:
            ref['label'] = a.ref_label
    snaps = [int(x) for x in a.snaps.split(',')]
    auto(J, ref, snaps, a.binning, a.lmax, a.out)
    cross(J, snaps, a.binning, a.lmax, a.bands.split(','), a.out)
    print('wrote', a.out + '_auto.pdf', a.out + '_cross.pdf')


if __name__ == '__main__':
    main()
