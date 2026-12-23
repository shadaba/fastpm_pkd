#!/usr/bin/env python3
"""Notes tables of the L50N512 time-step test (tools/step_test.py; notes sec:steps512).

  tables_steps512.py [--res results/steps512] [--out notes/tab_steps512.tex]

Reads <res>/steptest.json (schedules s40, s60, s100, e40) and, if present, <res>/steptest_B3.json (s40 and s40B3) for
both seeds (<schedule>_s63048, <schedule>_s114160). Per schedule, output and 0.5-dex bin: the mean per-halo b1 ratio
FastPM/pkdgrav3 of the two seeds combined (inverse-variance mean; error from the two standard errors), for the in-run
hosts (rule otf) and for Rockstar's rule at the calibrated Rvir (rule cal); and the mass map dm = log M_pkd - log M_FastPM
at equal abundance (in-run hosts), seed mean.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCHED = [('s40', '40 linear in $a$'), ('e40', '40, uniform in $\\ln a$ after $a=0.2$'), ('s60', '60 linear'),
         ('s100', '100 linear'), ('s40B3', '40 linear, $B=3$')]
SEEDS = (63048, 114160)
SNAPS = ((20, 2.82), (52, 0.79), (100, 0.0))
BINS = (10.0, 10.5, 11.0, 11.5, 12.0)
DMK = ('10', '10.5', '11', '12')


def load(res):
    R = {}
    for f in ('steptest.json', 'steptest_B3.json'):
        p = os.path.join(res, f)
        if os.path.exists(p):
            with open(p) as f:
                R.update(json.load(f)['runs'])
    return R


def combine(rows):
    """inverse-variance mean of per-seed (bratio, berr); None if any seed lacks the bin"""
    v = np.array([r['bratio'] for r in rows if r and 'bratio' in r])
    e = np.array([r['berr'] for r in rows if r and 'bratio' in r])
    if len(v) < len(rows) or not len(v):
        return None
    w = 1 / e ** 2
    return float((w * v).sum() / w.sum()), float(1 / np.sqrt(w.sum()))


def cell(R, sched, snap, rule, lo):
    rows = []
    for sd in SEEDS:
        run = R.get('%s_s%d' % (sched, sd))
        if run is None:
            return None
        o = [r for r in run if r['snap'] == snap]
        if not o:
            return None
        b = [x for x in o[0]['rules'][rule] if abs(x['lo'] - lo) < 1e-6]
        rows.append(b[0] if b else None)
    return combine(rows)


def dm_cell(R, sched, snap, key):
    v = []
    for sd in SEEDS:
        run = R.get('%s_s%d' % (sched, sd))
        o = [r for r in run if r['snap'] == snap] if run else []
        if not o:
            return None
        v.append(o[0]['dm'][key])
    return float(np.mean(v))


def fmt(c):
    if c is None:
        return '--'
    v, e = c
    return '%.3f(%d)' % (v, int(round(1000 * e)))


def table(R, rule, label, what):
    scheds = [(s, d) for s, d in SCHED if all('%s_s%d' % (s, sd) in R for sd in SEEDS)]
    rows = []
    for snap, z in SNAPS:
        first = True
        for s, d in scheds:
            cells = [fmt(cell(R, s, snap, rule, lo)) for lo in BINS]
            rows.append(('$%.2f$' % z if first else '') + ' & ' + d + ' & ' + ' & '.join(cells) + r' \\')
            first = False
        rows.append(r'\midrule')
    rows = rows[:-1]
    bins = ' & '.join(r'$[%g,%g)$' % (lo, lo + 0.5) for lo in BINS)
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{L50N512 step test, %s: mean per-halo $b_1$ ratio FastPM/pkdgrav3 per bin of $\log_{10}M_\mathrm{vir}$'
        r' (masses abundance matched in each run), seeds 63048 and 114160 combined (inverse-variance mean and its'
        r' error). Bins with too few hosts in either code or seed: --.}\label{tab:%s}' % (what, label),
        r'\fitwidth{\begin{tabular}{ll' + 'c' * len(BINS) + r'}\toprule',
        r'$z$ & steps & ' + bins + r' \\\midrule'] + rows + [r'\bottomrule\end{tabular}}', r'\end{table}'])


def dm_table(R):
    scheds = [(s, d) for s, d in SCHED if all('%s_s%d' % (s, sd) in R for sd in SEEDS)]
    rows = []
    for snap, z in SNAPS:
        first = True
        for s, d in scheds:
            cells = ['%+.3f' % v if v is not None else '--' for v in (dm_cell(R, s, snap, k) for k in DMK)]
            rows.append(('$%.2f$' % z if first else '') + ' & ' + d + ' & ' + ' & '.join(cells) + r' \\')
            first = False
        rows.append(r'\midrule')
    rows = rows[:-1]
    return '\n'.join([
        r'\begin{table}[ht]\centering\small',
        r'\caption{L50N512 step test: mass map $\log_{10}(M_\mathrm{pkdgrav3}/M_\mathrm{FastPM})$ at equal abundance'
        r' (in-run hosts, FastPM\textquotesingle s own $M_\mathrm{vir}$), at pkdgrav3 masses $10^{10}$ to $10^{12}$, mean'
        r' of the two seeds.}\label{tab:steps512dm}',
        r'\fitwidth{\begin{tabular}{ll' + 'c' * len(DMK) + r'}\toprule',
        r'$z$ & steps & ' + ' & '.join('$10^{%s}$' % k for k in DMK) + r' \\\midrule'] + rows +
        [r'\bottomrule\end{tabular}}', r'\end{table}'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--res', default=os.path.join(HERE, '..', 'results', 'steps512'))
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'notes', 'tab_steps512.tex'))
    a = ap.parse_args()
    R = load(a.res)
    if not R:
        raise SystemExit('no step-test results in %s' % a.res)
    parts = [table(R, 'otf', 'steps512otf', 'hosts of the run (in-run rule)'),
             table(R, 'cal', 'steps512cal', 'hosts of Rockstar\\textquotesingle s rule at the calibrated $R_\\mathrm{vir}$'),
             dm_table(R)]
    with open(a.out, 'w') as f:
        f.write('% generated by tools/tables_steps512.py\n' + '\n\n'.join(parts) + '\n')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
