#!/usr/bin/env python3
"""Halo finder timers of FastPM runs (bin/v24a and later): per output, the time of halo_otf's steps and, for each of
its FOF calls (the first FOF, the split's, split_ll2's) and the parts of the split, the maximum and the mean over
ranks (notes sec:threads).

    fof_timers.py RUN.log [RUN2.log ...] [--snaps 0,9] [--json OUT.json]

Lines read (rank 0's log): 'FOF timers (s, max/mean over ranks): tree a/b local c/d merge e/f rest g/h; particles in
the tree (with ghosts) n/m', 'FOF threads (max/mean over ranks): ...', 'halo_otf split timers (s, max/mean over
ranks): fof a/b ...', and 'halo_otf snap N (z = ...): ... time fof+ids x links x ... total x s', which closes an output.
"""
import argparse
import json
import re
import sys

PAIR = r'([0-9.eE+-]+)/([0-9.eE+-]+)'


def pairs(text):
    """'name a/b' items of a timer line -> {name: (max, mean)}"""
    return {m.group(1): (float(m.group(2)), float(m.group(3)))
            for m in re.finditer(r'([A-Za-z+_-]+(?: fraction)?) ' + PAIR, text)}


def parse(fn):
    outs, cur = [], {'fof': [], 'threads': [], 'split': None}
    for line in open(fn, errors='replace'):
        if 'FOF timers (s, max/mean over ranks):' in line:
            f = pairs(line.split('ranks):', 1)[1])
            m = re.search(r'\(with ghosts\) ' + PAIR, line)
            f['n'] = (float(m.group(1)), float(m.group(2))) if m else (float('nan'), float('nan'))
            cur['fof'].append(f)
        elif 'FOF threads (max/mean over ranks):' in line:
            cnt, _, tim = line.split('ranks):', 1)[1].partition('; s:')   # counts, then times (both have 'slabs')
            t = pairs(cnt)
            t.update({'t_' + k: v for k, v in pairs(tim).items()})
            cur['threads'].append(t)
        elif 'halo_otf split timers (s, max/mean over ranks):' in line:
            cur['split'] = pairs(line.split('ranks):', 1)[1])
        else:
            m = re.search(r'halo_otf snap (\d+) \(z = ([0-9.]+)\): (\d+) halos; time (.*) total ([0-9.]+) s', line)
            if m:
                steps = {k: float(v) for k, v in re.findall(r'([a-z+]+) ([0-9.]+)', m.group(4))}
                cur.update(snap=int(m.group(1)), z=float(m.group(2)), halos=int(m.group(3)), steps=steps,
                           total=float(m.group(5)))
                outs.append(cur)
                cur = {'fof': [], 'threads': [], 'split': None}
    return outs


def show(fn, outs, snaps):
    print('# %s' % fn)
    for o in outs:
        if snaps and o['snap'] not in snaps:
            continue
        st = o['steps']
        print('snap %d (z = %.2f): %d halos; fof+ids %.1f s, total %.1f s' % (o['snap'], o['z'], o['halos'],
              st.get('fof+ids', float('nan')), o['total']))
        for k, f in enumerate(o['fof']):
            name = ['FOF b=0.2', 'split FOF', 'll2 FOF'][k] if k < 3 else 'FOF %d' % k
            th = o['threads'][k] if k < len(o['threads']) else None
            s = '  %-10s tree %5.2f/%5.2f local %6.2f/%6.2f merge %5.2f/%5.2f rest %5.2f/%5.2f n %.3g/%.3g' % (
                (name,) + f['tree'] + f['local'] + f['merge'] + f['rest'] + f['n'])
            if th:
                s += ' | threads %g/%.1f slabs %g/%.0f bnd %.3f; s: slabs %.2f/%.2f stitch %.2f/%.2f' % (
                    th['threads'] + th['slabs'] + (th['boundary fraction'][0],) + th['t_slabs'] + th['t_stitch'])
                if 't_maxslab' in th:   # from bin/v24c: the longest slab, all slabs (thread time), the longest layer
                    s += ' maxslab %.2f slabsum %.2f/%.2f maxlayer %.2f' % (
                        (th['t_maxslab'][0],) + th['t_slabsum'] + (th['t_maxlayer'][0],))
            print(s)
        if o['split']:
            sp = o['split']
            print('  split parts (max/mean): ' + ' '.join('%s %.2f/%.2f' % ((k,) + v) for k, v in sp.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--snaps', default='')
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    snaps = {int(x) for x in a.snaps.split(',') if x}
    res = {}
    for fn in a.logs:
        outs = parse(fn)
        res[fn] = outs
        show(fn, outs, snaps)
    if a.json:
        json.dump(res, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    sys.exit(main())
