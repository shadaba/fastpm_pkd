#!/usr/bin/env python3
"""Accuracy score of each variant in a step_test.py result (steptest_*.json), per output and host rule.

score = rms over the 0.5-dex bins 10.0-11.5 (abundance matched) of (b1 ratio FastPM/pkdgrav3 - 1), per seed, then
averaged over the seeds.  Host rules: in-run (otf), Rockstar's rule at f x the calibrated Rvir (cal: f = 1; f1.1,
f1.2, f1.3).  Also, per output, the rule picked on one seed and scored on the other (cross-validation), and the law
f = 1 + C (1 - a) snapped to the nearest rule.

Usage: steptest_rms.py STEPTEST.json --vars v23base,v23y15,... [--C 0.4] [--json OUT.json]
"""
import argparse
import json
import math

Z_OF = {10: 4.91, 20: 2.82, 30: 1.83, 40: 1.24, 52: 0.79, 60: 0.59, 70: 0.38, 80: 0.22, 90: 0.10, 100: 0.00}
RULES = ['otf', 'cal', 'f1.1', 'f1.2', 'f1.3']
FAC = {'cal': 1.0, 'f1.1': 1.1, 'f1.2': 1.2, 'f1.3': 1.3}
BINS = [10.0, 10.5, 11.0, 11.5]


def rms(e, rule):
    v = [b['bratio'] for b in e['rules'][rule] if 'bratio' in b and round(b['lo'], 1) in BINS]
    return math.sqrt(sum((x - 1) ** 2 for x in v) / len(v)) if v else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('json')
    ap.add_argument('--vars', required=True)
    ap.add_argument('--seeds', default='63048,114160')
    ap.add_argument('--C', type=float, default=0.4)
    ap.add_argument('--json', dest='jout', default='')
    a = ap.parse_args()
    d = json.load(open(a.json))
    seeds = a.seeds.split(',')
    out = {'bins': BINS, 'seeds': seeds, 'C': a.C, 'runs': {}}

    def law(z):
        f = 1 + a.C * (1 - 1 / (1 + z))
        return min(FAC, key=lambda r: abs(FAC[r] - f))

    print(f'# {a.json}: rms over bins {BINS} of (b1 ratio - 1), per seed, mean over seeds {a.seeds}')
    print(f'# cv = rule picked on one seed, scored on the other; law = f = 1 + {a.C} (1 - a) snapped to the rules')
    for v in a.vars.split(','):
        E = {s: {e['snap']: e for e in d['runs'][f'{v}_s{s}']} for s in seeds}
        snaps = sorted(E[seeds[0]])
        print(f'=== {v}')
        print('%6s' % 'z' + ''.join('%8s' % r for r in RULES) + '%8s %-11s %8s %-5s' % ('cv', 'picks', 'law', 'f'))
        R = {}
        for sn in snaps:
            row = {r: sum(rms(E[s][sn], r) for s in seeds) / len(seeds) for r in RULES}
            picks, cv = [], []
            if len(seeds) == 2:
                for tr, te in [(seeds[0], seeds[1]), (seeds[1], seeds[0])]:
                    p = min(FAC, key=lambda r: rms(E[tr][sn], r))
                    picks.append(p)
                    cv.append(rms(E[te][sn], p))
            row['cv'] = sum(cv) / len(cv) if cv else float('nan')
            row['law_rule'] = law(Z_OF[sn])
            row['law'] = row[row['law_rule']]
            row['picks'] = picks
            R[str(sn)] = row
            print('%6.2f' % Z_OF[sn] + ''.join('%8.3f' % row[r] for r in RULES)
                  + '%8.3f %-11s %8.3f %-5s' % (row['cv'], '/'.join(picks), row['law'], row['law_rule']))
        sel = [str(s) for s in snaps if Z_OF[s] <= 3]
        mean = {k: sum(R[s][k] for s in sel) / len(sel) for k in RULES + ['cv', 'law']}
        print('  mean z<=2.82' + ''.join('%8.3f' % mean[r] for r in RULES) + '%8.3f %-11s %8.3f' % (
            mean['cv'], '', mean['law']))
        out['runs'][v] = dict(per_snap=R, mean_z_le_2p82=mean)
    if a.jout:
        json.dump(out, open(a.jout, 'w'), indent=1)


if __name__ == '__main__':
    main()
