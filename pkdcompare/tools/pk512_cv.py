#!/usr/bin/env python3
"""Host rule per output from the host auto power of halo_pk512.py runs, per seed and cross-validated.

For each variant, output and host rule: the score of each seed, rms over the bins 10.0-11.5 of (sqrt(P_ii ratio) - 1)
in one k band (pk512_rms.py's score, there on the seeds combined), and their mean. Then per output the rule picked on
one seed and scored on the other (cv, mean of the two ways), and the law f = 1 + C (1 - a) taken to the nearest rule
that the files hold for that output (scored per seed, mean of the seeds). The in-run hosts (otf) are shown, not picked.
Several JSON files are merged by run name
and rule (e.g. pk512_o106.json with otf, cal, law and pk512_o106f.json with f0.9, f1.1, f1.2; 'law' is then f of
rule_factor(law) at that output, so f1.3 at z >= 1.83).

Usage: pk512_cv.py PK512.json [PK512b.json ...] --vars v23y15o106,... [--seeds 63048,114160] [--band 0.1-0.3]
       [--C 0.1,0.2,0.4] [--json OUT.json]
"""
import argparse
import json
import math

Z_OF = {10: 4.91, 20: 2.82, 30: 1.83, 40: 1.24, 52: 0.79, 60: 0.59, 70: 0.38, 80: 0.22, 90: 0.10, 100: 0.00}
SCORE = ['10.0-10.5', '10.5-11.0', '11.0-11.5']
FAC = {'f0.8': 0.8, 'f0.9': 0.9, 'cal': 1.0, 'f1.1': 1.1, 'f1.2': 1.2, 'f1.3': 1.3}


def score(entry, band):
    ar = entry['summary'][band]['auto_ratio']
    dev = [math.sqrt(ar[b][0]) - 1 for b in SCORE if b in ar and ar[b][0] > 0]
    return math.sqrt(sum(d * d for d in dev) / len(dev)) if dev else float('nan')


def law_factor(z, C):
    return 1 + C * (1 - 1 / (1 + z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('json', nargs='+')
    ap.add_argument('--vars', required=True)
    ap.add_argument('--seeds', default='63048,114160')
    ap.add_argument('--band', default='0.1-0.3')
    ap.add_argument('--C', default='0.1,0.2,0.4')
    ap.add_argument('--json', dest='jout', default='')
    a = ap.parse_args()
    seeds = a.seeds.split(',')
    Cs = [float(c) for c in a.C.split(',')]
    # S[var][seed][snap][f] = score; f from the rule's factor ('law' resolved with the file's C)
    S = {}
    for fn in a.json:
        p = json.load(open(fn))
        C0 = p.get('C', 0.4)
        for run, outs in p['runs'].items():
            if '_s' not in run:
                continue
            var, seed = run.rsplit('_s', 1)
            for o in outs:
                snap = o['snap']
                for rule, e in o['rules'].items():
                    if rule == 'otf':
                        S.setdefault(var, {}).setdefault(seed, {}).setdefault(snap, {})['otf'] = score(e, a.band)
                        continue
                    if rule in FAC:
                        f = FAC[rule]
                    elif rule == 'law':
                        f = min(FAC.values(), key=lambda x: abs(x - law_factor(Z_OF[snap], C0)))
                    else:
                        continue
                    S.setdefault(var, {}).setdefault(seed, {}).setdefault(snap, {})[round(f, 3)] = score(e, a.band)
    out = {}
    print(f'# {", ".join(a.json)}: host auto power score per seed (rms over {SCORE} of sqrt(P ratio) - 1, '
          f'k {a.band}), mean over seeds {a.seeds}; cv = factor picked on one seed, scored on the other (mean of '
          f'both ways); law C = f = 1 + C (1 - a) taken to the nearest factor held')
    for var in a.vars.split(','):
        snaps = sorted(set.intersection(*[set(S[var][s]) for s in seeds]))
        fs = sorted(set().union(*[set(S[var][seeds[0]][sn]) for sn in snaps]) - {'otf'})
        has_otf = all('otf' in S[var][s][sn] for s in seeds for sn in snaps)
        print(f'=== {var}')
        print('     z ' + ('%8s' % 'otf' if has_otf else '') + ''.join('%8s' % ('f%.1f' % f) for f in fs) +
              '      cv picks     ' +
              ''.join('%11s' % ('law %.2f' % C) for C in Cs))
        rows = {}
        for sn in snaps:
            held = [f for f in fs if all(f in S[var][s][sn] for s in seeds)]
            mean = {f: sum(S[var][s][sn][f] for s in seeds) / len(seeds) for f in held}
            picks, cv = [], []
            for i, s in enumerate(seeds):
                o = seeds[1 - i] if len(seeds) == 2 else s
                pk = min(held, key=lambda f: S[var][s][sn][f])
                picks.append(pk)
                cv.append(S[var][o][sn][pk])
            cvm = sum(cv) / len(cv)
            laws = []
            for C in Cs:
                f = min(held, key=lambda x: abs(x - law_factor(Z_OF[sn], C)))
                laws.append((f, mean[f]))
            otf = sum(S[var][s][sn]['otf'] for s in seeds) / len(seeds) if has_otf else None
            rows[sn] = dict(z=Z_OF[sn], mean={str(f): mean[f] for f in held}, cv=cvm, picks=picks, otf=otf,
                            law={str(C): dict(f=f, score=v) for C, (f, v) in zip(Cs, laws)})
            print('%6.2f ' % Z_OF[sn] + ('%8.3f' % otf if has_otf else '') + ''.join('%8.3f' % mean[f] if f in mean else '%8s' % '-' for f in fs) +
                  '   %6.3f %-11s' % (cvm, '/'.join('%.1f' % f for f in picks)) +
                  ''.join('%6.3f(%.1f)' % (v, f) for f, v in laws))
        n = len(snaps)
        mo = sum(r['mean'].get('1.0', float('nan')) for r in rows.values()) / n
        print('  mean ' + ('%8.3f' % (sum(r['otf'] for r in rows.values()) / n) if has_otf else '') +
              ''.join('%8s' % ('%.3f' % mo if f == 1.0 else '') for f in fs) + '   %6.3f %-11s' % (sum(r['cv'] for r in rows.values()) / n, '') +
              ''.join('%11.3f' % (sum(r['law'][str(C)]['score'] for r in rows.values()) / n) for C in Cs))
        out[var] = rows
    if a.jout:
        json.dump(out, open(a.jout, 'w'), indent=1)


if __name__ == '__main__':
    main()
