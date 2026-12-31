#!/usr/bin/env python3
"""Occupation of the refitted HODs (gal_hosts.py output): <N_cen>(M), <N_sat>(M) and the host-mass distribution of
satellites at one threshold, for pkdgrav3 with the production HOD, FastPM with the production HOD (same <N>(M), so
only in the distribution), and both codes refitted to pkdgrav3's n and wp.

  plot_galhosts.py gal_hosts.json OUTDIR [--threshold -18]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_galtests as pg  # noqa: E402  (style, palette, helpers)
plt = pg.plt

LINES = (('pkd', 'pkdgrav3, production HOD', pg.INK, '-', 2.0),
         ('fpm', 'FastPM, production HOD', pg.SEQ[1], ':', 2.0),
         ('fpmfit', 'FastPM, refitted HOD', pg.SEQ[3], '-', 2.0),
         ('pkdfit', 'pkdgrav3, refitted HOD', pg.CTRL[0], '--', 1.6))


def main():
    H = json.load(open(sys.argv[1]))
    out = sys.argv[2] if len(sys.argv) > 2 else '.'
    th = sys.argv[sys.argv.index('--threshold') + 1] if '--threshold' in sys.argv else '-18'
    e = np.asarray(H['edges'])
    lc = 0.5 * (e[1:] + e[:-1])
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), layout='constrained', sharex=True)
    for row, (h, title) in enumerate(pg.HODS):
        for lab, name, col, ls, lw in LINES:
            S = H['mocks']['%s_%s' % (lab, h)]['stats'][th]
            nh = np.asarray(H['mocks']['%s_%s' % (lab, h)]['nhalo'], float)
            nc, ns = np.asarray(S['Ncen'], float), np.asarray(S['Nsat'], float)
            ok = nh >= 20
            if lab != 'fpm':
                axs[row, 0].plot(lc[ok], nc[ok], color=col, ls=ls, lw=lw)
                axs[row, 1].plot(lc[ok], ns[ok], color=col, ls=ls, lw=lw)
            dist = np.nan_to_num(ns * nh)
            axs[row, 2].plot(lc, dist / dist.sum() / 0.25, color=col, ls=ls, lw=lw, label=name)
        axs[row, 0].set(yscale='log', ylim=(1e-3, 1.5))
        axs[row, 1].set(yscale='log', ylim=(1e-3, 200))
        axs[row, 2].set(ylim=(0, None))
        axs[row, 0].set_ylabel('%s\n' % title + r'$\langle N_\mathrm{cen}\rangle$', fontsize=8)
        axs[row, 1].set_ylabel(r'$\langle N_\mathrm{sat}\rangle$')
        axs[row, 2].set_ylabel(r'fraction of satellites per dex')
        for j, ttl in enumerate(['centrals', 'satellites', 'satellites\' hosts']):
            axs[row, j].set_title('(%s) %s, $M_r<%s$' % ('abcdef'[3 * row + j], ttl, th), loc='left', fontsize=8)
    for j in range(3):
        axs[1, j].set_xlabel(r'$\log_{10} M_{200b}$ [$h^{-1}M_\odot$]')
    pg.shared_legend(fig, axs[0, 2], 4)
    fig.savefig(os.path.join(out, 'galt_hosts.pdf'))
    plt.close(fig)


if __name__ == '__main__':
    main()
