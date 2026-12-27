#!/usr/bin/env python3
"""Host auto and cross power spectra in mass bins on the L50N512 twins: halo_otf variants (and Rockstar on FastPM
particles) against pkdgrav3 + Rockstar, at matched initial conditions.

  halo_pk512.py --runs NAME:FPM:PKD[,...] [--snaps 20,52,70,100] [--rules otf,cal] [--C 0.4] [--ng 256] [--nproc 4]
                --out PREFIX

FPM: a halo_otf directory with outputs.txt (line i: the sahyadri output of run-local out_<i-1>), or, for a NAME that
starts with 'rock', a pipeline directory of Rockstar + consistent-trees on FastPM particles (out_<snap>.trees, as PKD).
PKD: the pkdgrav3 twin (pipeline out_<snap>.trees + .vahc).

Hosts. pkdgrav3 and 'rock': cpaint.read_hosts (pid = -1, Rockstar mvir). halo_otf: 'otf' = the in-run hosts (pid < 0),
'cal' = Rockstar's rule at the calibrated Rvir with the mass map refitted on the rule's hosts (step_test.fit_rule, the
converter's host rule), 'f<x>' = the same rule at x times the calibrated Rvir (step_test.py), 'law' = that rule with
f = 1 + C (1 - a) snapped to the nearest of 1, 1.1, 1.2, 1.3 (as steptest_rms.py; the factor used is stored as 'f'),
'lawc' = the same law without snapping (as a production rule would use it; a from the output's z in Z_OF).
FastPM masses are abundance matched in sample to pkdgrav3's (cam_mass.am, mass only), as in
step_test.py, so a bin holds the same number of hosts in both codes up to the map's smoothing.

Per 0.5-dex bin of the matched log10 Mvir (MEDGES) with >= NMIN hosts in both codes: auto P_ii (Poisson noise removed),
cross P_ij of every pair of bins, and the cross of the two codes' hosts in the bin. CIC on ng^3 with the window
deconvolved; errors by delete-one jackknife over the 8 octants (the machinery of halo_pk_bins.py). Per k band (h/Mpc,
BANDS; k_f = 0.126) and bin: auto_ratio = P_ii^F / P_ii^P, raw_ratio (noise kept), r_FP = P_i^FP / sqrt(P_ii^F P_ii^P)
(raw), and per pair cross_ratio = P_ij^F / P_ij^P and det = cross_ratio / sqrt(auto_ratio_i auto_ratio_j). No matter
field (the step runs keep no particles). The report also averages the ratios over the seeds of each run name
(NAME = <variant>_s<seed>), errors combined as independent.

Writes PREFIX.json and PREFIX.txt.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cam_mass  # noqa: E402
import cam_twin  # noqa: E402
import cpaint  # noqa: E402
import halo_pk_bins as hpb  # noqa: E402
import step_test  # noqa: E402

L = 50.0
MEDGES = [10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5]
BANDS = [(0.1, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 2.0)]
NMIN = 50
FAC = {'cal': 1.0, 'f1.1': 1.1, 'f1.2': 1.2, 'f1.3': 1.3}     # the rules of step_test.py and steptest_rms.py
Z_OF = {10: 4.91, 20: 2.82, 30: 1.83, 40: 1.24, 52: 0.79, 60: 0.59, 70: 0.38, 80: 0.22, 90: 0.10, 100: 0.00}


def rule_factor(rule, snap, C):
    """radius factor f of a host rule: 'cal' 1, 'f<x>' x, 'law' 1 + C (1 - a) snapped to FAC (steptest_rms.law),
    'lawc' 1 + C (1 - a)"""
    if rule in ('law', 'lawc'):
        f = 1 + C * (1 - 1 / (1 + Z_OF[snap]))
        return f if rule == 'lawc' else FAC[min(FAC, key=lambda r: abs(FAC[r] - f))]
    return 1.0 if rule == 'cal' else float(rule[1:])


def kedges(L, kmax):
    kf = 2 * np.pi / L
    return (np.arange(0.5, int(np.ceil(kmax / kf)) + 1.5) * kf).tolist()


def fpm_hosts(name, fd, kd, snap, rules, names, C=0.4):
    """{rule: (positions, matched log10 M, radius factor)} for the FastPM side, and the pkdgrav3 hosts (P dict)"""
    P = cam_twin.read_pkd(kd, snap, names)
    out = {}
    if name.startswith('rock'):
        R = cam_twin.read_pkd(fd, snap, names)
        dm = cam_mass.am(R['lm'], P['lm'])
        out['rock'] = (R['x'], R['lm'] + np.interp(R['lm'], cpaint.MKNOTS, dm), None)
        return out, P
    outs = [int(x) for x in open(os.path.join(fd, 'outputs.txt')).read().split()]
    H = cam_twin.read_fpm_all(fd, outs.index(snap))
    if 'otf' in rules:
        F0 = cam_twin.table_hosts(H)
        dm0 = cam_mass.am(F0['lm_own'], P['lm'])
        out['otf'] = (F0['x'], F0['lm_own'] + np.interp(F0['lm_own'], cpaint.MKNOTS, dm0), None)
    for rule in rules:
        if rule == 'otf':
            continue
        f = rule_factor(rule, snap, C)
        F, dm, _, _ = step_test.fit_rule(H, P, f)
        out[rule] = (F['x'], F['lm_own'] + np.interp(F['lm_own'], cpaint.MKNOTS, dm), f)
    return out, P


def band_sum(P, S, lo, hi):
    m = (S.k >= lo) & (S.k < hi) & (S.nmodes > 0)
    return (P[:, m] * S.nmodes[m]).sum(1)


def one_sample_set(xF, lF, xP, lP, S, workers):
    keys, samples, nF, nP = [], {}, {}, {}
    for lo, hi in zip(MEDGES[:-1], MEDGES[1:]):
        mF, mP = (lF >= lo) & (lF < hi), (lP >= lo) & (lP < hi)
        if mF.sum() < NMIN or mP.sum() < NMIN:
            continue
        k = '%.1f-%.1f' % (lo, hi)
        keys.append(k)
        samples['F:' + k] = hpb.Sample(xF[mF], S, workers)
        samples['P:' + k] = hpb.Sample(xP[mP], S, workers)
        nF[k], nP[k] = int(mF.sum()), int(mP.sum())
    pairs = {}
    for i, a in enumerate(keys):
        pairs['FP:' + a] = ('F:' + a, 'P:' + a)
        for c in ('F', 'P'):
            for b in keys[i:]:
                pairs['%s:%s:%s' % (c, a, b)] = ('%s:%s' % (c, a), '%s:%s' % (c, b))
    sp = hpb.spectra(samples, pairs, S)
    for c in ('F', 'P'):
        for a in keys:
            raw = sp['%s:%s:%s' % (c, a, a)]
            sp['raw%s:%s' % (c, a)] = raw
            sp['%s:%s:%s' % (c, a, a)] = raw - hpb.noise(samples['%s:%s' % (c, a)], S)
    summ = {}
    for lo, hi in BANDS:
        B = {nm: band_sum(P, S, lo, hi) for nm, P in sp.items()}
        r = dict(auto_ratio={}, raw_ratio={}, r_FP={}, cross_ratio={}, det={})
        with np.errstate(invalid='ignore', divide='ignore'):
            for i, a in enumerate(keys):
                r['auto_ratio'][a] = hpb.jk(B['F:%s:%s' % (a, a)] / B['P:%s:%s' % (a, a)])
                r['raw_ratio'][a] = hpb.jk(B['rawF:%s' % a] / B['rawP:%s' % a])
                r['r_FP'][a] = hpb.jk(B['FP:%s' % a] / np.sqrt(B['rawF:%s' % a] * B['rawP:%s' % a]))
                for b in keys[i + 1:]:
                    cr = B['F:%s:%s' % (a, b)] / B['P:%s:%s' % (a, b)]
                    ar = (B['F:%s:%s' % (a, a)] / B['P:%s:%s' % (a, a)]) * (B['F:%s:%s' % (b, b)] / B['P:%s:%s' % (b, b)])
                    r['cross_ratio']['%s|%s' % (a, b)] = hpb.jk(cr)
                    r['det']['%s|%s' % (a, b)] = hpb.jk(cr / np.sqrt(ar))
        summ['%g-%g' % (lo, hi)] = r
    return dict(keys=keys, nF=nF, nP=nP, summary=summ)


def one_run(name, fd, kd, snaps, rules, ng, workers, names, C=0.4):
    S = hpb.SubCube(L, ng, kedges(L, BANDS[-1][1]))
    res = []
    for snap in snaps:
        t0 = time.time()
        F, P = fpm_hosts(name, fd, kd, snap, rules, names, C)
        r = dict(snap=snap, hosts_P=int(len(P['lm'])), rules={})
        for rule, (xF, lF, f) in F.items():
            r['rules'][rule] = one_sample_set(xF, lF, P['x'], P['lm'], S, workers)
            r['rules'][rule]['hosts_F'] = int(len(lF))
            r['rules'][rule]['f'] = f
        res.append(r)
        print('%s output %d done in %.0f s' % (name, snap, time.time() - t0), flush=True)
    return res


def combine(R):
    """{variant: {snap: {rule: {band: {quantity: {key: (mean, err)}}}}}} averaged over the seeds of each variant"""
    groups = {}
    for name in R:
        groups.setdefault(name.rsplit('_s', 1)[0], []).append(name)
    out = {}
    for var, members in groups.items():
        out[var] = {}
        for i, r0 in enumerate(R[members[0]]):
            snap = r0['snap']
            out[var][snap] = {}
            for rule in r0['rules']:
                rows = [R[m][i]['rules'][rule] for m in members if rule in R[m][i]['rules']]
                keys = [k for k in rows[0]['keys'] if all(k in x['keys'] for x in rows)]
                cb = {}
                for bd in rows[0]['summary']:
                    cb[bd] = {}
                    for q in ('auto_ratio', 'r_FP', 'cross_ratio', 'det'):
                        cb[bd][q] = {}
                        for k in rows[0]['summary'][bd][q]:
                            if not all(k in x['summary'][bd][q] for x in rows):
                                continue
                            if q in ('auto_ratio', 'r_FP') and k not in keys:
                                continue
                            v = np.array([x['summary'][bd][q][k][0] for x in rows])
                            e = np.array([x['summary'][bd][q][k][1] for x in rows])
                            cb[bd][q][k] = (float(v.mean()), float(np.sqrt((e ** 2).sum()) / len(v)))
                out[var][snap][rule] = dict(keys=keys, n=len(rows), summary=cb, f=rows[0].get('f'))
    return out


def report(R, C):
    bands = ['%g-%g' % b for b in BANDS]
    L_ = ['# L50N512 host spectra in mass bins, FastPM/pkdgrav3 (masses abundance matched in sample); value +- octant '
          'jackknife error per k band (h/Mpc): ' + ', '.join(bands)]
    for var, D in C.items():
        for snap, rr in D.items():
            for rule, B in rr.items():
                L_.append('=== %s (%d seeds), output %d, rule %s' % (var, B['n'], snap, rule)
                          + ('' if B.get('f') is None else ' (f %g)' % B['f']))
                L_.append('  auto P_ii F/P (noise removed)')
                for k in B['keys']:
                    L_.append('    %-9s ' % k + '  '.join('%.3f+-%.3f' % B['summary'][bd]['auto_ratio'][k]
                                                       for bd in bands))
                L_.append('  r of F and P hosts (raw)')
                for k in B['keys']:
                    L_.append('    %-9s ' % k + '  '.join('%.3f+-%.3f' % B['summary'][bd]['r_FP'][k] for bd in bands))
                ks = B['keys']
                L_.append('  cross P_ij F/P [det], adjacent bins and with the lowest bin')
                prs = sorted(set([(ks[i], ks[i + 1]) for i in range(len(ks) - 1)]
                                 + [(ks[0], ks[j]) for j in range(2, len(ks))]),
                             key=lambda p: (ks.index(p[0]), ks.index(p[1])))
                for a, b in prs:
                    key = '%s|%s' % (a, b)
                    if key not in B['summary'][bands[0]]['cross_ratio']:
                        continue
                    L_.append('    %-19s ' % key + '  '.join(
                        '%.3f+-%.3f [%.3f]' % (*B['summary'][bd]['cross_ratio'][key], B['summary'][bd]['det'][key][0])
                        for bd in bands))
    L_.append('# per run: hosts F/P per bin')
    for name, res in R.items():
        for r in res:
            for rule, B in r['rules'].items():
                L_.append('  %-14s output %3d %-4s ' % (name, r['snap'], rule)
                          + ' '.join('%s %d/%d' % (k, B['nF'][k], B['nP'][k]) for k in B['keys']))
    return '\n'.join(L_)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--snaps', default='20,52,70,100')
    ap.add_argument('--rules', default='otf,cal', help="otf, cal, f<x> (e.g. f1.2), law, lawc")
    ap.add_argument('--C', type=float, default=0.4, help="law: f = 1 + C (1 - a), snapped to 1, 1.1, 1.2, 1.3 "
                    "(lawc: not snapped)")
    ap.add_argument('--ng', type=int, default=256)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--nproc', type=int, default=4)
    ap.add_argument('--pp', default='/user/shadab/sahyadri_prod/sahyadri-sandbox/scripts/post-process')
    ap.add_argument('--out', required=True)
    A = ap.parse_args()
    sys.path.insert(0, A.pp)
    names = cpaint.rockstar_names(A.pp)
    snaps = [int(s) for s in A.snaps.split(',')]
    rules = A.rules.split(',')
    jobs = [tuple(item.split(':')) for item in A.runs.split(',')]
    args = [(n, fd, kd, snaps, rules, A.ng, A.workers, names, A.C) for n, fd, kd in jobs]
    if A.nproc > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(A.nproc, len(jobs))) as pool:
            out = pool.starmap(one_run, args, chunksize=1)
    else:
        out = [one_run(*a) for a in args]
    R = {n: r for (n, _, _), r in zip(jobs, out)}
    C = combine(R)
    with open(A.out + '.json', 'w') as f:
        json.dump(dict(runs=R, combined={v: {str(s): x for s, x in d.items()} for v, d in C.items()},
                       MEDGES=MEDGES, BANDS=BANDS, NMIN=NMIN, ng=A.ng, rules=rules, C=A.C), f)
    txt = report(R, C)
    with open(A.out + '.txt', 'w') as f:
        f.write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
