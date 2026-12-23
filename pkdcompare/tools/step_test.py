#!/usr/bin/env python3
"""Time-step test of the FastPM host bias excess on the L50N512 twins (jobs/steps512/job_steps512.pbs).

  step_test.py --runs NAME:FPMHALOS:PKDHALOS[,...] [--rfac 1.1,1.2,1.3] --out PREFIX    (PREFIX.json, PREFIX.txt)

FPMHALOS: halo_otf directory of one run with outputs.txt (line i: the sahyadri output of run-local out_<i-1>);
PKDHALOS: the pkdgrav3 twin (pipeline out_<snap>.trees + .vahc). Per run and output, with masses abundance matched
in sample (mass only: FastPM's own Mvir -> pkdgrav3's, cam_mass.am), the mean per-halo b1 of FastPM hosts over that of
pkdgrav3 hosts per 0.5-dex bin (cam_mass.check; the vahc b1, the same estimator in both codes) for:
  otf: halo_otf's in-run hosts;
  cal: Rockstar's rule at the calibrated Mvir and Rvir (cpaint.host_parents; the map refitted on the rule's hosts until
       they no longer change, as cpaint_remap.py), the converter's host rule 'cal';
  f<x>: the same rule at x times the calibrated Rvir (the factor of notes sec:r3cam).
Also the mass map dm = log10 M_pkd - log10 M_FastPM at equal abundance (in-run hosts) at 10^10, 10^10.5, 10^11, 10^12,
10^13: how FastPM's own masses change with the steps.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cam_mass  # noqa: E402
import cam_twin  # noqa: E402
import cpaint  # noqa: E402

L = 50.0
DMK = (10.0, 10.5, 11.0, 12.0, 13.0)


def rule_select(H, dm, f, workers=4):
    """hosts of the rule at f x the calibrated Rvir (map dm); returns a cam_mass-style dict and the host mask"""
    e = {'mmap': {'dm': list(dm)}}
    mc, rc = cpaint.cal_mass_radius(e, 10 ** H['lm_own'], H['r_own'])
    pr, _ = cpaint.host_parents(H['x'], mc, f * rc, L, workers=workers)
    h = pr < 0
    F = {k: v[h] for k, v in H['env'].items()}
    F['lm_own'] = H['lm_own'][h]
    F['lm'] = F['lm_own'].copy()
    F['x'] = H['x'][h]
    return F, h


def fit_rule(H, P, f, maxit=6):
    """in-sample mass map refitted on the rule's hosts until they no longer change"""
    dm = cam_mass.am(H['lm_own'][H['host']], P['lm'])
    prev = H['host']
    for it in range(1, maxit + 1):
        F, h = rule_select(H, dm, f)
        chg = int((h != prev).sum())
        dm = cam_mass.am(F['lm_own'], P['lm'])
        prev = h
        if chg == 0 and it > 1:
            break
    F, h = rule_select(H, dm, f)
    return F, dm, it, chg


def one_run(name, fd, kd, names, rfacs):
    outs = [int(x) for x in open(os.path.join(fd, 'outputs.txt')).read().split()]
    res = []
    for i, snap in enumerate(outs):
        H = cam_twin.read_fpm_all(fd, i)
        P = cam_twin.read_pkd(kd, snap, names)
        F0 = cam_twin.table_hosts(H)
        dm0 = cam_mass.am(F0['lm_own'], P['lm'])
        lm0 = F0['lm_own'] + np.interp(F0['lm_own'], cpaint.MKNOTS, dm0)
        r = dict(snap=snap, hosts_P=int(len(P['lm'])), hosts_otf=int(len(lm0)),
                 dm={'%g' % m: float(np.interp(m, cpaint.MKNOTS, dm0)) for m in DMK},
                 rules={'otf': cam_mass.check(lm0, F0, P, np.ones(len(lm0), bool), np.ones(len(P['lm']), bool), 'b1')})
        for tag, f in [('cal', 1.0)] + [('f%g' % x, x) for x in rfacs]:
            F, dm, it, chg = fit_rule(H, P, f)
            lm = F['lm_own'] + np.interp(F['lm_own'], cpaint.MKNOTS, dm)
            r['rules'][tag] = cam_mass.check(lm, F, P, np.ones(len(lm), bool), np.ones(len(P['lm']), bool), 'b1')
            r['hosts_' + tag] = int(len(lm))
            r['iter_' + tag] = [it, chg]
        res.append(r)
        print('%s output %d done' % (name, snap), flush=True)
    return res


def report(R, rfacs):
    L_ = ['# L50N512 time-step test: mean b1 FastPM/pkdgrav3 per 0.5-dex bin (+- standard error), masses abundance '
          'matched in sample; dm = log M_pkd - log M_FastPM at equal abundance (in-run hosts)']
    tags = ['otf', 'cal'] + ['f%g' % x for x in rfacs]
    for name, res in R.items():
        L_.append('=== %s' % name)
        for r in res:
            L_.append('  output %3d: hosts pkd %d, FastPM otf %d cal %d; dm %s' % (
                r['snap'], r['hosts_P'], r['hosts_otf'], r['hosts_cal'],
                ' '.join('%s:%+.3f' % (k, v) for k, v in r['dm'].items())))
            for t in tags:
                L_.append('    %-5s ' % t + '  '.join(
                    ('%4.1f %.3f+-%.3f' % (x['lo'], x['bratio'], x['berr'])) if 'bratio' in x else '%4.1f   -  ' % x['lo']
                    for x in r['rules'][t][:7]))
    return '\n'.join(L_)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--rfac', default='1.1,1.2,1.3')
    ap.add_argument('--pp', default='/user/shadab/sahyadri_prod/sahyadri-sandbox/scripts/post-process')
    ap.add_argument('--nproc', type=int, default=8, help='runs analysed at a time (processes)')
    ap.add_argument('--out', required=True)
    A = ap.parse_args()
    sys.path.insert(0, A.pp)
    names = cpaint.rockstar_names(A.pp)
    rfacs = [float(x) for x in A.rfac.split(',') if x]
    jobs = [tuple(item.split(':')) for item in A.runs.split(',')]
    if A.nproc > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(A.nproc, len(jobs))) as pool:
            out = pool.starmap(one_run, [(n, fd, kd, names, rfacs) for n, fd, kd in jobs], chunksize=1)
    else:
        out = [one_run(n, fd, kd, names, rfacs) for n, fd, kd in jobs]
    R = {n: r for (n, _, _), r in zip(jobs, out)}
    with open(A.out + '.json', 'w') as f:
        json.dump(dict(runs=R, MB=cam_mass.MB, rfac=rfacs), f)
    txt = report(R, rfacs)
    open(A.out + '.txt', 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
