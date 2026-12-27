#!/usr/bin/env python3
"""Compare runs of a step_test.py result (JSON) in pairs: per 0.5-dex mass bin the b1 ratio FastPM/pkdgrav3 minus 1,
averaged over the outputs and seeds, and at z = 0; the rms over 10^10-10^11.5; the mass offset dm at equal abundance
and the host count ratio (in-run hosts).

    steptest_compare.py steptest_o106.json --pairs v23y15:v23y15o106,v23ysl15:v23ysl15o106 [--seeds 63048,114160]
"""
import argparse
import json
import numpy as np

BINS = (10.0, 10.5, 11.0, 11.5, 12.0)


def table(R, run, rule):
    out = {}
    for e in R[run]:
        rows = {round(x['lo'], 1): x for x in e['rules'][rule]}
        b = {lo: (rows[lo].get('bratio') if lo in rows and rows[lo].get('bratio') is not None else np.nan) for lo in BINS}
        out[e['snap']] = dict(b=b, dm=e['dm'], nh=e['hosts_otf'] / e['hosts_P'])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('json')
    ap.add_argument('--pairs', required=True, help='A:B,... runs without the _s<seed> suffix')
    ap.add_argument('--seeds', default='63048,114160')
    ap.add_argument('--rules', default='otf,cal')
    a = ap.parse_args()
    R = json.load(open(a.json))['runs']
    seeds = [int(s) for s in a.seeds.split(',')]
    for pair in a.pairs.split(','):
        print('=== %s (seeds %s)' % (' vs '.join(pair.split(':')), a.seeds))
        for rule in a.rules.split(','):
            print('  rule %s: b1 ratio - 1 per bin, mean over outputs and seeds; at z = 0' % rule)
            for run in pair.split(':'):
                bs = {lo: [] for lo in BINS}
                bz = {lo: [] for lo in BINS}
                dms = {k: [] for k in ('10', '10.5', '11', '12')}
                nh = []
                for seed in seeds:
                    for s, v in table(R, '%s_s%d' % (run, seed), rule).items():
                        for lo in BINS:
                            bs[lo].append(v['b'][lo] - 1)
                            if s == 100:
                                bz[lo].append(v['b'][lo] - 1)
                        for k in dms:
                            dms[k].append(v['dm'][k])
                        nh.append(v['nh'])
                rms = np.sqrt(np.nanmean(np.concatenate([np.array(bs[lo]) for lo in BINS[:4]]) ** 2))
                print('    %-16s mean ' % run + '  '.join('%4.1f:%+.3f' % (lo, np.nanmean(bs[lo])) for lo in BINS) +
                      '  | rms(10-11.5) %.3f' % rms)
                print('    %-16s z=0  ' % run + '  '.join('%4.1f:%+.3f' % (lo, np.nanmean(bz[lo])) for lo in BINS))
                if rule == a.rules.split(',')[0]:
                    print('    %-16s dm   ' % run + '  '.join('%s:%+.3f' % (k, np.mean(dms[k])) for k in dms) +
                          '   hosts F/P %.3f' % np.mean(nh))


if __name__ == '__main__':
    main()
