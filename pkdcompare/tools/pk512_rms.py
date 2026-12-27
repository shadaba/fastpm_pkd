#!/usr/bin/env python3
"""Host auto power per mass bin from halo_pk512.py (pk512_*.json, seeds combined), with a one-number score.

Per output and variant: P_ii FastPM/pkdgrav3 (noise removed; octant jackknife error) in one k band, and the score
rms over the bins 10.0-11.5 of (sqrt(P_ii ratio) - 1), i.e. of the bias ratio if r = 1.

Usage: pk512_rms.py PK512.json --vars rock,s40,... [--rule cal] [--band 0.1-0.3] [--json OUT.json]
"""
import argparse
import json
import math

Z_OF = {10: 4.91, 20: 2.82, 30: 1.83, 40: 1.24, 52: 0.79, 60: 0.59, 70: 0.38, 80: 0.22, 90: 0.10, 100: 0.00}
BINS = ['10.0-10.5', '10.5-11.0', '11.0-11.5', '11.5-12.0', '12.0-12.5']
SCORE = BINS[:3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('json')
    ap.add_argument('--vars', required=True)
    ap.add_argument('--rule', default='cal')
    ap.add_argument('--band', default='0.1-0.3')
    ap.add_argument('--json', dest='jout', default='')
    a = ap.parse_args()
    p = json.load(open(a.json))
    V = a.vars.split(',')
    snaps = sorted(int(s) for s in p['combined'][V[0]])
    out = {}
    print(f'# {a.json}: host auto P_ii FastPM/pkdgrav3 (noise removed, +- octant jackknife), k {a.band} h/Mpc, '
          f'rule {a.rule} (Rockstar runs: their own rule); score = rms over {SCORE} of (sqrt(ratio) - 1)')
    for s in snaps:
        print(f'=== output {s} (z = {Z_OF.get(s, float("nan")):.2f})' + ''.join('%16s' % b for b in BINS) + '   score')
        for v in V:
            c = p['combined'][v][str(s)]
            r = c.get(a.rule) or next(iter(c.values()))
            ar = r['summary'][a.band]['auto_ratio']
            cells, dev = [], []
            for b in BINS:
                x = ar.get(b)
                if x is None:
                    cells.append('%16s' % '-')
                    continue
                cells.append('%16s' % ('%.3f(%.3f)' % (x[0], x[1])))
                if b in SCORE and x[0] > 0:
                    dev.append(math.sqrt(x[0]) - 1)
            sc = math.sqrt(sum(d * d for d in dev) / len(dev)) if dev else float('nan')
            out.setdefault(v, {})[str(s)] = dict(auto={b: ar.get(b) for b in BINS}, score=sc)
            print('  %-10s' % v + ''.join(cells) + '   %.3f' % sc)
    if a.jout:
        json.dump(out, open(a.jout, 'w'), indent=1)


if __name__ == '__main__':
    main()
