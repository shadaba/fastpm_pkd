#!/usr/bin/env python3
"""Host bias of FastPM against pkdgrav3 with the same halo finder: the production chain (Rockstar, consistent-trees,
vahc) run on the particles of both codes (notes sec:steps512).

  rockstar_twin.py --fpm FPMDIR --pkd PKDDIR [--snaps 10,20,...,100] [--rfac 1.1,1.2] [--nproc 5] --out PREFIX

FPMDIR, PKDDIR: pipeline halo directories (out_<snap>.trees + .vahc), e.g. pipe/halos/fastpm_cmp/fpm512/r1 (FastPM
s40, B = 2, seed 63048) and pkd512/r1 (its pkdgrav3 twin). Masses are the sahyadri tables' 'mvir' in both codes
(Rockstar's Mvir_all column: all particles of the halo's own FOF hierarchy inside Rvir; the sandbox reader names the
bound-mass column mbnd_vir). Per output, the FastPM Rockstar hosts' mvir is abundance matched to pkdgrav3's
(cam_mass.am, mass only, in sample) and the mean per-halo b1 ratio is measured per 0.5-dex bin (cam_mass.check), as
tools/step_test.py does for the in-run halos, for:
  rock:    consistent-trees' hosts (pid = -1), i.e. Rockstar's rule with FastPM's own (smaller) Rvir;
  rockcal: the same hosts re-selected by Rockstar's rule at the calibrated Rvir (Rvir (M_cal / M_own)^(1/3)), the map
           refitted until the hosts no longer change (step_test.fit_rule); containers are the hosts only, and with
           larger radii a host can only become a subhalo;
  rockf<x>: the same at x times the calibrated Rvir.
Also the mass map dm = log10 M_pkd - log10 M_FastPM at equal abundance (Rockstar hosts).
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


def rule(F, rv_kpc, dm, f, workers=4):
    """hosts of Rockstar's rule at f x the calibrated Rvir among the hosts F (map dm): mask"""
    mc, rc = cpaint.cal_mass_radius({'mmap': {'dm': list(dm)}}, 10 ** F['lm'], rv_kpc)
    pr, _ = cpaint.host_parents(F['x'], mc, f * rc, L, workers=workers)
    return pr < 0


def sub(F, h):
    return {k: v[h] for k, v in F.items()}


def one(job):
    snap, A, names, rfacs = job
    F = cam_twin.read_pkd(A.fpm, snap, names)
    P = cam_twin.read_pkd(A.pkd, snap, names)
    k, _ = cpaint.read_hosts(A.fpm, snap, names=names, pos=False)
    rv = k['rvir'].values.astype(np.float64)
    if len(rv) != len(F['lm']):
        raise RuntimeError('output %d: host rows differ between readers' % snap)
    allP = np.ones(len(P['lm']), bool)
    dm0 = cam_mass.am(F['lm'], P['lm'])
    lm0 = F['lm'] + np.interp(F['lm'], cpaint.MKNOTS, dm0)
    r = dict(snap=snap, hosts_P=int(len(P['lm'])), hosts_rock=int(len(lm0)),
             dm={'%g' % m: float(np.interp(m, cpaint.MKNOTS, dm0)) for m in DMK},
             rules={'rock': cam_mass.check(lm0, F, P, np.ones(len(lm0), bool), allP, 'b1')})
    for tag, f in [('rockcal', 1.0)] + [('rockf%g' % x, x) for x in rfacs]:
        dm, prev = dm0, np.ones(len(lm0), bool)
        for it in range(1, 7):
            h = rule(F, rv, dm, f)
            chg = int((h != prev).sum())
            dm, prev = cam_mass.am(F['lm'][h], P['lm']), h
            if chg == 0 and it > 1:
                break
        h = rule(F, rv, dm, f)
        Fh = sub(F, h)
        lm = Fh['lm'] + np.interp(Fh['lm'], cpaint.MKNOTS, dm)
        r['rules'][tag] = cam_mass.check(lm, Fh, P, np.ones(len(lm), bool), allP, 'b1')
        r['hosts_' + tag] = int(h.sum())
        r['iter_' + tag] = [it, chg]
    print('output %d done' % snap, flush=True)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fpm', required=True)
    ap.add_argument('--pkd', required=True)
    ap.add_argument('--snaps', default='10,20,30,40,52,60,70,80,90,100')
    ap.add_argument('--rfac', default='1.1,1.2')
    ap.add_argument('--pp', default='/user/shadab/sahyadri_prod/sahyadri-sandbox/scripts/post-process')
    ap.add_argument('--nproc', type=int, default=5)
    ap.add_argument('--out', required=True)
    A = ap.parse_args()
    sys.path.insert(0, A.pp)
    names = cpaint.rockstar_names(A.pp)
    rfacs = [float(x) for x in A.rfac.split(',') if x]
    jobs = [(int(s), A, names, rfacs) for s in A.snaps.split(',')]
    if A.nproc > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(A.nproc, len(jobs))) as pool:
            R = pool.map(one, jobs, chunksize=1)
    else:
        R = [one(j) for j in jobs]
    with open(A.out + '.json', 'w') as f:
        json.dump(dict(fpm=os.path.abspath(A.fpm), pkd=os.path.abspath(A.pkd), runs=R, MB=cam_mass.MB, rfac=rfacs), f)
    tags = ['rock', 'rockcal'] + ['rockf%g' % x for x in rfacs]
    L_ = ['# Rockstar on both codes: mean b1 FastPM/pkdgrav3 per 0.5-dex bin (+- standard error), FastPM Rockstar '
          'Mvir abundance matched in sample; dm = log M_pkd - log M_FastPM at equal abundance']
    for r in R:
        L_.append('output %3d: hosts pkd %d, FastPM rock %d cal %d; dm %s' % (
            r['snap'], r['hosts_P'], r['hosts_rock'], r['hosts_rockcal'],
            ' '.join('%s:%+.3f' % (k, v) for k, v in r['dm'].items())))
        for t in tags:
            L_.append('  %-8s ' % t + '  '.join(
                ('%4.1f %.3f+-%.3f' % (x['lo'], x['bratio'], x['berr'])) if 'bratio' in x else '%4.1f   -  ' % x['lo']
                for x in r['rules'][t][:7]))
    txt = '\n'.join(L_)
    open(A.out + '.txt', 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
