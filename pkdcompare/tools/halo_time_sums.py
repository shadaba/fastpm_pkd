#!/usr/bin/env python3
"""Totals over all outputs of the halo finder's timers in FastPM run logs, and the largest memory peak of each
halo_otf stage, for comparing builds or options on the same run (fof_timers.py gives them per output).

For each log: the halo_otf times summed over outputs (fof+ids, links, centre, SO, spheres, fields, write, total);
for each FOF pass (0: the FOF, 1: the split's, 2: split_ll2's; in the order logged before each output's
'halo_otf snap' line) the sums over outputs of the max over ranks of the local FOF, the merge and the rest, and of the
slab FOF's slabs, stitch, maxslab and slabsum; and per stage the largest 'halo_otf memory' peak (VmHWM summed over
ranks, and of the largest rank).

  halo_time_sums.py run1.log [run2.log ...]
"""
import re
import sys

SNAP = re.compile(r'halo_otf snap (\d+) \(z = ([-0-9.]+)\): (\d+) halos; time (.*) s')
FOFT = re.compile(r'FOF timers \(s, max/mean over ranks\): tree ([0-9.]+)/[0-9.]+ local ([0-9.]+)/([0-9.]+) '
                  r'merge ([0-9.]+)/[0-9.]+ rest ([0-9.]+)/[0-9.]+; particles in the tree \(with ghosts\) '
                  r'([0-9.e+]+)/([0-9.e+]+)')
THR = re.compile(r'FOF threads \(max/mean over ranks\): threads ([0-9.]+)/([0-9.]+) .*s: sort ([0-9.]+)/[0-9.]+ '
                 r'slabs ([0-9.]+)/([0-9.]+) stitch ([0-9.]+)/[0-9.]+ maxslab ([0-9.]+)/[0-9.]+ '
                 r'slabsum ([0-9.]+)/([0-9.]+)')
MEM = re.compile(r'halo_otf memory snap (\d+) (\w+) *: peak ([0-9.]+) GB .*largest rank peak ([0-9.]+) GB')
REST = re.compile(r'FOF rest \(s, max/mean over ranks\): assign ([0-9.]+)/[0-9.]+ empty ([0-9.]+)/[0-9.]+ basic '
                  r'([0-9.]+)/[0-9.]+ \(particle loop ([0-9.]+)/[0-9.]+\) cut ([0-9.]+)/[0-9.]+ extended ([0-9.]+)/[0-9.]+ '
                  r'\(particle loop ([0-9.]+)/[0-9.]+\)')
RESTK = ['assign', 'empty', 'basic', 'basic loop', 'cut', 'extended', 'extended loop']
SOT = re.compile(r'halo_otf SO timers \(s, max/mean over ranks\): setup ([0-9.]+)/[0-9.]+ centre ([0-9.]+)/[0-9.]+ '
                 r'\(loops ([0-9.]+)/([0-9.]+), \d+ iterations\) pass1 ([0-9.]+)/[0-9.]+ \(loop ([0-9.]+)/([0-9.]+)\) '
                 r'pass1b ([0-9.]+)/[0-9.]+ \(loop ([0-9.]+)/([0-9.]+)\); spheres loop ([0-9.]+)/([0-9.]+)')
SOTK = ['setup', 'centre', 'centre loops', '(mean)', 'pass1', 'pass1 loop', '(mean)', 'pass1b', 'pass1b loop', '(mean)',
        'spheres loop', '(mean)']
SOSU = re.compile(r'halo_otf SO set-up \(s, max/mean over ranks\): mesh ([0-9.]+)/[0-9.]+ decomposition '
                  r'([0-9.]+)/[0-9.]+ cell list ([0-9.]+)/[0-9.]+')
SOSUK = ['mesh', 'decomposition', 'cell list']
FLD = re.compile(r'halo_otf: fields: \d+ of \d+ scales on \d+\^3; kernels/filters ([0-9.]+) s, c2r ([0-9.]+) s, '
                 r'readout ([0-9.]+) s, coarse grids ([0-9.]+) s')
FLDK = ['kernels', 'c2r', 'readout', 'coarse grids']
CLK = re.compile(r':\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\w+) : (\w+) : \w+\.c')
PARTS = ['fof+ids', 'links', 'centre', 'SO', 'spheres', 'fields', 'write', 'total']


def parse(path):
    snaps, pending, mem, cur = [], [], {}, None
    extra = {'SO': [0.0] * len(SOTK), 'SO set-up': [0.0] * len(SOSUK), 'fields': [0.0] * len(FLDK)}
    found = set()
    clocks = {}
    for line in open(path, errors='replace'):
        for key, rx in (('SO', SOT), ('SO set-up', SOSU), ('fields', FLD)):
            m = rx.search(line)
            if m:
                found.add(key)
                extra[key] = [a + float(b) for a, b in zip(extra[key], m.groups())]
        m = CLK.search(line)
        if m:
            clocks[(m.group(4), m.group(5))] = (float(m.group(2)), float(m.group(3)))
        m = REST.search(line)
        if m and cur is not None:
            cur.update({k: float(v) for k, v in zip(RESTK, m.groups())})
            continue
        m = FOFT.search(line)
        if m:
            cur = dict(tree=float(m.group(1)), local=float(m.group(2)), localmean=float(m.group(3)),
                       merge=float(m.group(4)), rest=float(m.group(5)))
            pending.append(cur)
            continue
        m = THR.search(line)
        if m and cur is not None:
            cur.update(sort=float(m.group(3)), slabs=float(m.group(4)), slabsmean=float(m.group(5)),
                       stitch=float(m.group(6)), maxslab=float(m.group(7)), slabsum=float(m.group(8)),
                       slabsummean=float(m.group(9)))
            continue
        m = SNAP.search(line)
        if m:
            t = m.group(4).split()
            snaps.append(dict(t={t[i]: float(t[i + 1]) for i in range(0, len(t) - 1, 2)}, fof=pending))
            pending, cur = [], None
            continue
        m = MEM.search(line)
        if m:
            pk, lr = float(m.group(3)), float(m.group(4))
            o = mem.get(m.group(2), (0.0, 0.0))
            mem[m.group(2)] = (max(o[0], pk), max(o[1], lr))
    return snaps, mem, {k: v for k, v in extra.items() if k in found}, clocks


def main():
    for path in sys.argv[1:]:
        snaps, mem, extra, clocks = parse(path)
        print('== %s: %d outputs' % (path, len(snaps)))
        if not snaps:
            continue
        print('  halo_otf summed over outputs [s]: ' +
              ' '.join('%s %.1f' % (p, sum(s['t'].get(p, 0) for s in snaps)) for p in PARTS))
        for k in range(max(len(s['fof']) for s in snaps)):
            recs = [s['fof'][k] for s in snaps if len(s['fof']) > k]

            def S(key):
                return sum(r.get(key, 0) for r in recs)
            print('  pass %d (%d outputs): local %.1f (mean %.1f) merge %.1f rest %.1f; slabs %.1f (mean %.1f) '
                  'stitch %.1f sort %.1f maxslab %.1f slabsum %.1f (mean %.1f)'
                  % (k, len(recs), S('local'), S('localmean'), S('merge'), S('rest'), S('slabs'), S('slabsmean'),
                     S('stitch'), S('sort'), S('maxslab'), S('slabsum'), S('slabsummean')))
            if any('assign' in r for r in recs):
                print('    rest (max over ranks): ' + ' '.join('%s %.1f' % (k, S(k)) for k in RESTK))
        for key, names in (('SO', SOTK), ('SO set-up', SOSUK), ('fields', FLDK)):
            if key in extra:
                print('  %s summed over outputs [s, max over ranks]: ' % key +
                      ' '.join('%s %.1f' % (n, v) for n, v in zip(names, extra[key])))
        if clocks:
            # the solver's clock table (the last one in the log): max/mean over ranks
            print('  force clocks [s, max/mean]: ' + ' '.join('%s/%s %.1f/%.1f' % (n, f.replace('fastpm_solver_compute_', '')
                  .replace('_fastpm_solver_compute_', '').replace('fastpm_', ''), v[0], v[1])
                  for (n, f), v in sorted(clocks.items()) if v[0] > 0.5))
        if mem:
            print('  memory peaks, max over outputs (GB, VmHWM summed over ranks/largest rank): ' +
                  ' '.join('%s %.2f/%.2f' % (st, v[0], v[1]) for st, v in mem.items()))


if __name__ == '__main__':
    main()
