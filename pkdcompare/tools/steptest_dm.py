#!/usr/bin/env python3
"""Mass offset per output of the runs of step_test.py results (steptest_*.json): dm = log10 M_pkd - log10 M_FastPM at
equal abundance (in-run hosts) at 10^10, 10^11 and 10^12, mean of the seeds (each seed in brackets).

Usage: steptest_dm.py STEPTEST.json [STEPTEST2.json ...] --vars v23ysl15,v24fysl15h,... [--seeds 63048,114160]
       [--outputs-file config/L200N2048/outputs_a.txt]   (adds the redshift of each output)
"""
import argparse
import json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('files', nargs='+')
ap.add_argument('--vars', required=True)
ap.add_argument('--seeds', default='63048,114160')
ap.add_argument('--outputs-file', default=None)
a = ap.parse_args()
runs = {}
for f in a.files:
    runs.update(json.load(open(f))['runs'])
seeds = a.seeds.split(',')
A = np.loadtxt(a.outputs_file) if a.outputs_file else None
names = a.vars.split(',')
for m in ('10', '11', '12'):
    print('dm at 10^%s [dex], mean of seeds %s (per seed in brackets)' % (m, a.seeds))
    per = {v: [{e['snap']: e['dm'][m] for e in runs['%s_s%s' % (v, s)]} if '%s_s%s' % (v, s) in runs else {}
               for s in seeds] for v in names}
    snaps = sorted(set().union(*[p.keys() for v in names for p in per[v]]))
    print('  %-16s' % 'output' + ''.join('%17d' % s for s in snaps))
    if A is not None:
        print('  %-16s' % 'z' + ''.join('%17.3f' % (1 / A[s] - 1) for s in snaps))
    for v in names:
        row = []
        for s in snaps:
            vals = [p[s] for p in per[v] if s in p]
            row.append('%7.3f (%s)' % (np.mean(vals), '/'.join('%.2f' % x for x in vals)) if vals else '--')
        print('  %-16s' % v + ''.join('%17s' % r for r in row))
