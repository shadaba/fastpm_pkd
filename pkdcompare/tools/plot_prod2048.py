#!/usr/bin/env python3
"""Figure for the notes: the FastPM L200N2048 r3 run (job 2539704) on one pawna node.

(a) time per output of the in-run halo finder, by stage, against the scale factor of the output;
(b) node memory per force window from the 1 s log (/proc/meminfo): peak AnonPages and the memory not available
    at the tightest moment (MemTotal - min MemAvailable), with the node's MemTotal.

Inputs: results/prod2048/outputs.tsv and forces.tsv (made from run.log and meminfo.tsv of the run).
usage: python3 plot_prod2048.py [results/prod2048] [notes/fig]
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'results', 'prod2048')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'notes', 'fig')

INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'
CAT = ['#257de0', '#f47230', '#00b894', '#f2a600']                    # categorical slots 1-4 (as plot_sweep.py)
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'lines.linewidth': 2, 'legend.frameon': False})

MEMTOTAL_KB = 792078792
KB = 1024 / 1e9                                                        # kB -> GB (1e9 B)


def load(name):
    names = None
    rows = []
    for line in open(os.path.join(RES, name)):
        if line.startswith('# snap ') or line.startswith('# force '):
            names = line[2:].split('(')[0].split()
        if line.startswith('#') or not line.strip():
            continue
        rows.append([float(x) for x in line.split()])
    a = np.array(rows)
    return {n: a[:, i] for i, n in enumerate(names)}


o = load('outputs.tsv')
f = load('forces.tsv')
aout = 1 / (1 + o['z'])
other = o['links'] + o['centre'] + o['spheres'] + o['write']

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.9))
series = [(o['fof_ids'], 'FOF, split and particle IDs', '-'),
          (o['fields'], 'vahc fields', '--'),
          (o['SO'], 'SO', '-.'),
          (other, 'links, centre, spheres, write', ':')]
for (y, lab, ls), c in zip(series, CAT):
    a1.plot(aout, y, color=c, ls=ls, label=lab)
a1.set_xlabel('scale factor of the output')
a1.set_ylabel('time per output (s)')
a1.set_xlim(0, 1.02)
a1.set_ylim(0, None)
a1.grid(True, color=GRID, lw=0.6)
a1.legend(loc='upper left', fontsize=8, handlelength=2.6)
a1.set_title('(a) in-run halos: %.1f h of %.1f h' % (o['total'].sum() / 3600, 63942 / 3600), color=INK, fontsize=9)

af = f['a']
a2.axhline(MEMTOTAL_KB * KB, color=INK2, lw=0.8)
a2.annotate('node MemTotal %.0f GB' % (MEMTOTAL_KB * KB), (0.02, MEMTOTAL_KB * KB), xytext=(0, 3),
            textcoords='offset points', color=INK2, fontsize=8, va='bottom')
a2.plot(af, (MEMTOTAL_KB - f['min_MemAvailable_kB']) * KB, color=CAT[1], ls='--', marker='o', ms=3,
        label='not available (MemTotal - min MemAvailable)')
a2.plot(af, f['max_AnonPages_kB'] * KB, color=CAT[0], marker='s', ms=3, label='peak AnonPages (process memory)')
a2.set_xlabel('scale factor of the force')
a2.set_ylabel('node memory (GB)')
a2.set_xlim(0, 1.02)
a2.set_ylim(740, 830)
a2.grid(True, color=GRID, lw=0.6)
a2.legend(loc='lower right', fontsize=8)
a2.set_title('(b) memory per force window (1 s samples)', color=INK, fontsize=9)

fig.tight_layout()
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, 'prod2048_time_mem.pdf'))
fig.savefig(os.path.join(OUT, 'prod2048_time_mem.png'), dpi=150)
print('wrote', os.path.join(OUT, 'prod2048_time_mem.pdf'))
