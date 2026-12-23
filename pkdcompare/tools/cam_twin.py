#!/usr/bin/env python3
"""Out-of-sample test of the environment-conditional host mass map (cam_mass.py) on the L50N512 twins: the map
is fitted on one seed (FastPM against pkdgrav3) and applied unchanged to the other seed's FastPM hosts, then
host counts and mean per-halo b1 are compared with that seed's pkdgrav3 hosts. Both directions are run.

Inputs (pipeline formats): FastPM out_<snap>.fofso + .vahc (hosts: pid < 0, or cpaint.hosts' rule where the table
has no pid, and Mvir > 0; Mvir is FastPM's own),
pkdgrav3 out_<snap>.trees + .vahc (cpaint.read_hosts: pid = -1, rs > 0). The environment is any vahc column
derived like cam_mass.py: b1 (the per-halo bias of the vahc step, the same estimator in both codes) or
e<n> = log10(1 + delta) at n R200b (FastPM's at its own R200b: the twin tables carry no calibrated mass).
Variants per seed: am = mass-only abundance matching fitted on the other seed; cam = the conditional map fitted on
the other seed; *_in = the same fitted on this seed (in sample, for reference).

With --host-rfac f1,f2,...: the host-rule test instead. FastPM hosts are re-selected with Rockstar's rule at f times the
calibrated Rvir (cam_mass.host_rule; calibrated = FastPM's own mass and Rvir through the mass-only map of the other
seed), and the masses are mapped with the mass-only map refitted on the other seed under the same rule. Nothing of
the test seed's pkdgrav3 run is used, and the rule does not condition on the box's large-scale modes, so mean b1 is a
fair check (unlike for the b1 map).

    cam_twin.py --fpm1 DIR --pkd1 DIR --fpm2 DIR --pkd2 DIR --snaps 100,52,20 --env b1,e4 --nbins 4 --out PREFIX
                [--host-rfac 1.0,1.1,1.25]
Writes PREFIX.json and PREFIX.txt.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cam_mass  # noqa: E402
import cpaint  # noqa: E402

L = 50.0


def env_cols(v, rows=None):
    """b1 and e<n> from a vahc record array (rows: index into it)"""
    import pandas as pd
    v = pd.DataFrame(v) if not hasattr(v, 'columns') else v
    if rows is not None:
        v = v.iloc[rows].reset_index(drop=True)
    out = dict(b1=v['b1'].values.astype(np.float64))
    vh = {c: v[c].values.astype(np.float64) for c in cpaint.VAHC_COLS}
    for n in (2, 4, 8):
        _, dl = cpaint.tidal(vh, n)
        out['e%d' % n] = np.where(np.isfinite(dl), np.log10(np.maximum(1 + dl, 1e-3)), np.nan)
    return out


def read_fpm(d, snap):
    import halo_table_io as hti
    o = hti.read_records(os.path.join(d, 'out_%d.fofso' % snap))
    v = hti.read_records(os.path.join(d, 'out_%d.vahc' % snap))
    if len(v) != len(o) or not np.array_equal(np.asarray(v['haloID']), np.asarray(o['haloID'])):
        raise RuntimeError('%s out_%d: fofso and vahc rows differ' % (d, snap))
    m = np.asarray(o['Mvir'], np.float64)
    rows = np.where(cpaint.hosts(o, L) & (m > 0))[0]          # in-run pid, else the host rule with FastPM's Rvir
    F = env_cols(v, rows)
    F['lm_own'] = np.log10(m[rows])
    F['lm'] = F['lm_own'].copy()
    F['x'] = np.stack([np.asarray(o[c], np.float64)[rows] for c in 'xyz'], 1) % L
    return F


def read_fpm_all(d, snap):
    """all FastPM halos with Mvir > 0: own mass and Rvir, positions, environment, the tables' host flag"""
    import halo_table_io as hti
    o = hti.read_records(os.path.join(d, 'out_%d.fofso' % snap))
    v = hti.read_records(os.path.join(d, 'out_%d.vahc' % snap))
    if len(v) != len(o) or not np.array_equal(np.asarray(v['haloID']), np.asarray(o['haloID'])):
        raise RuntimeError('%s out_%d: fofso and vahc rows differ' % (d, snap))
    m = np.asarray(o['Mvir'], np.float64)
    rows = np.where(m > 0)[0]
    return dict(env=env_cols(v, rows), lm_own=np.log10(m[rows]), r_own=np.asarray(o['Rvir'], np.float64)[rows],
                x=np.stack([np.asarray(o[c], np.float64)[rows] for c in 'xyz'], 1) % L,
                host=cpaint.hosts(o, L)[rows])


def select(H, dm, f):
    """hosts of Rockstar's rule at f times the calibrated Rvir (mass map dm on MKNOTS); a cam_mass-style dict"""
    lc = H['lm_own'] + np.interp(H['lm_own'], cpaint.MKNOTS, dm)
    rc = H['r_own'] * 10 ** ((lc - H['lm_own']) / 3)
    h = ~cam_mass.host_rule(H['x'], 10 ** lc, rc, f, workers=4, box=L)
    F = {k: v[h] for k, v in H['env'].items()}
    F['lm_own'] = H['lm_own'][h]
    F['lm'] = F['lm_own'].copy()
    F['x'] = H['x'][h]
    return F


def table_hosts(H):
    F = {k: v[H['host']] for k, v in H['env'].items()}
    F['lm_own'] = H['lm_own'][H['host']]
    F['lm'] = F['lm_own'].copy()
    F['x'] = H['x'][H['host']]
    return F


def host_test(A, names):
    """the host-rule test (see the module docstring)"""
    res, lines = [], ['# L50N512 twins, host rule at f x calibrated Rvir, maps from the other seed; mean b1 F/P per '
                      '0.5-dex bin (N_F/N_P)']
    for snap in [int(s) for s in A.snaps.split(',')]:
        D = {s: (read_fpm_all(getattr(A, 'fpm' + s), snap), read_pkd(getattr(A, 'pkd' + s), snap, names))
             for s in ('1', '2')}
        r = dict(snap=snap, rule={})
        lines.append('=== output %d' % snap)
        for f in [float(x) for x in A.host_rfac.split(',')]:
            r['rule'][f] = {}
            for test, train in (('2', '1'), ('1', '2')):
                Ht, Pt = D[test]
                Hf, Pf = D[train]
                dm0 = cam_mass.am(table_hosts(Hf)['lm_own'], Pf['lm'])         # mass-only map, the tables' hosts
                Ff = select(Hf, dm0, f)
                dmf = cam_mass.am(Ff['lm_own'], Pf['lm'])                       # refitted under the rule
                Ft = select(Ht, dmf, f)
                lm = Ft['lm_own'] + np.interp(Ft['lm_own'], cpaint.MKNOTS, dmf)
                ch = cam_mass.check(lm, Ft, Pt, np.ones(len(lm), bool), np.ones(len(Pt['lm']), bool), 'b1')
                key = 'seed %s (fit on %s)' % (test, train)
                r['rule'][f][key] = dict(check=ch, hosts=int(len(lm)), hosts_table=int(Ht['host'].sum()))
                lines.append('  f %.2f %s: hosts %d (tables %d) ' % (f, key, len(lm), Ht['host'].sum()) + '  '.join(
                    ('%4.1f %.3f+-%.3f (%.3f)' % (x['lo'], x['bratio'], x['berr'], x['nratio'])) if 'bratio' in x
                    else '%4.1f -' % x['lo'] for x in ch[:6]))
        res.append(r)
        print('\n'.join(lines[-(1 + 2 * len(r['rule'])):]), flush=True)
    with open(A.out + '.json', 'w') as fh:
        json.dump(dict(host_rfac=A.host_rfac, MB=cam_mass.MB, snaps=res), fh)
    with open(A.out + '.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


def read_pkd(d, snap, names):
    k, v = cpaint.read_hosts(d, snap, names=names, pos=True)
    P = env_cols(v)
    P['lm'] = np.log10(k['mvir'].values.astype(np.float64))
    P['x'] = np.stack([k[c].values.astype(np.float64) for c in 'xyz'], 1) % L
    return P


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for s in ('1', '2'):
        ap.add_argument('--fpm' + s, required=True)
        ap.add_argument('--pkd' + s, required=True)
    ap.add_argument('--snaps', default='100,52,20')
    ap.add_argument('--env', default='b1')
    ap.add_argument('--nbins', type=int, default=4)
    ap.add_argument('--pp', default='/user/shadab/sahyadri_prod/sahyadri-sandbox/scripts/post-process')
    ap.add_argument('--out', required=True)
    ap.add_argument('--host-rfac', help='host-rule test at these multiples of the calibrated Rvir (comma-separated)')
    A = ap.parse_args()
    sys.path.insert(0, A.pp)
    names = cpaint.rockstar_names(A.pp)
    if A.host_rfac:
        return host_test(A, names)
    res, lines = [], ['# L50N512 twins: map fitted on one seed, applied to the other; per 0.5-dex bin N_F/N_P and '
                      'mean b1 F/P (+- standard errors)']
    for snap in [int(s) for s in A.snaps.split(',')]:
        D = {s: (read_fpm(getattr(A, 'fpm' + s), snap), read_pkd(getattr(A, 'pkd' + s), snap, names))
             for s in ('1', '2')}
        r = dict(snap=snap, n={s: [len(D[s][0]['lm']), len(D[s][1]['lm'])] for s in D}, envs={})
        lines.append('=== output %d: hosts FastPM/pkdgrav3 seed 1 %d/%d, seed 2 %d/%d'
                     % (snap, *r['n']['1'], *r['n']['2']))
        for key in A.env.split(','):
            r['envs'][key] = {}
            for test, train in (('2', '1'), ('1', '2')):
                Ft, Pt = D[test]
                Ff, Pf = D[train]
                cam = cam_mass.fit(Ff, Pf, key, A.nbins)
                cin = cam_mass.fit(Ft, Pt, key, A.nbins)
                sF, sP = np.ones(len(Ft['lm']), bool), np.ones(len(Pt['lm']), bool)
                var = dict(
                    am=Ft['lm_own'] + np.interp(Ft['lm_own'], cpaint.MKNOTS, cam['dm_all']),
                    cam=cam_mass.apply(cam, Ft['lm_own'], Ft[key]),
                    am_in=Ft['lm_own'] + np.interp(Ft['lm_own'], cpaint.MKNOTS, cin['dm_all']),
                    cam_in=cam_mass.apply(cin, Ft['lm_own'], Ft[key]))
                ch = {k: cam_mass.check(lm, Ft, Pt, sF, sP, key) for k, lm in var.items()}
                r['envs'][key]['seed %s (fit on %s)' % (test, train)] = ch
                lines.append('  env %s, seed %s, maps fitted on seed %s' % (key, test, train))
                for k, rows in ch.items():
                    lines.append('    %-7s ' % k + '  '.join(
                        ('%4.1f-%4.1f N %.3f b %.3f+-%.3f' % (x['lo'], x['hi'], x['nratio'], x['bratio'], x['berr']))
                        if 'bratio' in x else ('%4.1f-%4.1f  -' % (x['lo'], x['hi'])) for x in rows[:6]))
        res.append(r)
        print('\n'.join(lines[-(1 + 10 * len(A.env.split(','))):]), flush=True)
    with open(A.out + '.json', 'w') as f:
        json.dump(dict(env=A.env.split(','), nbins=A.nbins, MB=cam_mass.MB, snaps=res), f)
    with open(A.out + '.txt', 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
