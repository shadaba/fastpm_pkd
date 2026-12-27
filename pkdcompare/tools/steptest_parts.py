#!/usr/bin/env python3
"""Variant-by-variant table of a step_test.py result (steptest_*.json from job_steptest.pbs).

For each output and 0.5-dex bin: the mean b1 ratio FastPM/pkdgrav3 of every variant (equal-weight mean over the
seeds) and the differences between named pairs of variants.  The differences are taken per seed, on the same
particles, then averaged; "+-" is half the difference between the two seeds (the standard error of a two-seed mean),
because the per-run standard errors (berr) are dominated by sampling that the variants share.

Usage: steptest_parts.py STEPTEST.json --vars s40,v23base,... --diffs v23base-s40,v23y15-v23base,...
           [--rule cal] [--seeds 63048,114160] [--bins 10.0,10.5,11.0,11.5,12.0] [--json OUT.json]
"""
import argparse
import json
import math

Z_OF = {10: 4.91, 20: 2.82, 30: 1.83, 40: 1.24, 52: 0.79, 60: 0.59, 70: 0.38, 80: 0.22, 90: 0.10, 100: 0.00}


def table(d, var, seed, rule):
    """{snap: {lo: (bratio, berr)}} for one run."""
    out = {}
    for e in d['runs'][f'{var}_s{seed}']:
        row = {}
        for b in e['rules'][rule]:
            if 'bratio' in b:
                row[round(b['lo'], 2)] = (b['bratio'], b['berr'])
        out[e['snap']] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('json')
    ap.add_argument('--vars', required=True)
    ap.add_argument('--diffs', default='')
    ap.add_argument('--rule', default='cal')
    ap.add_argument('--seeds', default='63048,114160')
    ap.add_argument('--bins', default='10.0,10.5,11.0,11.5,12.0')
    ap.add_argument('--json', dest='jout', default='')
    a = ap.parse_args()
    d = json.load(open(a.json))
    seeds = a.seeds.split(',')
    vars_ = a.vars.split(',')
    bins = [float(x) for x in a.bins.split(',')]
    diffs = [tuple(p.split('-', 1)) for p in a.diffs.split(',') if p]
    T = {(v, s): table(d, v, s, a.rule) for v in vars_ for s in seeds}
    snaps = sorted(T[(vars_[0], seeds[0])].keys())
    res = {'rule': a.rule, 'seeds': seeds, 'bins': bins, 'means': {}, 'diffs': {}}
    hdr = '  '.join(f'{b:>13.1f}' for b in bins)
    print(f'# {a.json}: mean b1 ratio FastPM/pkdgrav3, rule {a.rule}, equal-weight mean over seeds {a.seeds};')
    print('# differences per seed on the same particles, then averaged; (x) = per-run standard error for means, half the seed-to-seed difference for differences')
    for snap in snaps:
        print(f'=== output {snap} (z = {Z_OF.get(snap, float("nan")):.2f})   bins (log M, abundance matched): {hdr}')
        for v in vars_:
            cells = []
            for b in bins:
                vals = [T[(v, s)][snap].get(b) for s in seeds]
                if any(x is None for x in vals):
                    cells.append(f'{"-":>13s}')
                    continue
                m = sum(x[0] for x in vals) / len(vals)
                e = math.sqrt(sum(x[1] ** 2 for x in vals)) / len(vals)
                res['means'].setdefault(v, {}).setdefault(str(snap), {})[str(b)] = [m, e]
                cells.append(f'{m:6.3f}({e:.3f})'.rjust(13))
            print(f'  {v:<17s} ' + '  '.join(cells))
        for (p, q) in diffs:
            cells = []
            for b in bins:
                dd = []
                for s in seeds:
                    x, y = T[(p, s)][snap].get(b), T[(q, s)][snap].get(b)
                    if x is None or y is None:
                        break
                    dd.append(x[0] - y[0])
                if len(dd) != len(seeds):
                    cells.append(f'{"-":>13s}')
                    continue
                m = sum(dd) / len(dd)
                e = abs(dd[0] - dd[-1]) / 2 if len(dd) > 1 else float('nan')
                res['diffs'].setdefault(f'{p}-{q}', {}).setdefault(str(snap), {})[str(b)] = [m, e] + dd
                cells.append(f'{m:+6.3f}({e:.3f})'.rjust(13))
            print(f'  {p + "-" + q:<17s} ' + '  '.join(cells))
    if a.jout:
        json.dump(res, open(a.jout, 'w'), indent=1)


if __name__ == '__main__':
    main()
