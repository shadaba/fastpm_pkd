#!/usr/bin/env python3
"""Hosts from raw Rockstar lists (out_<i>.list) of pkdgrav3, FastPM and corrected FastPM particles at one output,
compared with the machinery of halo_pk512.py (notes sec:emu).

Parents as Rockstar's util/find_parents (parents.c): halos in decreasing vmax; every halo inside the Rvir of a
halo with larger Rvir gets that halo as parent, the last one visited winning; hosts are pid = -1. The same rule
on all catalogues, so consistent-trees (which the production .trees went through) plays no part.

Per catalogue against pkdgrav3, per 0.5-dex bin: host counts with own masses (N_F/N_P), the abundance-matched
mass offset dm (log M_pkd - log M_F at equal abundance), and with FastPM masses abundance matched in sample (as
halo_pk512.py, rule 'rock'): auto power ratio (noise removed), r of the two codes' hosts, cross power ratios between
bins, per k band, octant-jackknife errors.

    emu_halos.py --pkd LIST --cat NAME:LIST [--cat NAME:LIST ...] [--ng 256] [--workers 8] --out PREFIX
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'tools'), '/storage/shadab/fastpm_dev/tools']
L = 50.0


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def read_list(path):
    with open(path) as f:
        head = f.readline().lstrip('#').split()
    k = pd.read_csv(path, sep=r'\s+', comment='#', header=None, names=head, engine='c')
    return dict(id=k['ID'].values.astype(np.int64), mvir=k['Mvir'].values.astype(np.float64),
                vmax=k['Vmax'].values.astype(np.float64), rvir=k['Rvir'].values.astype(np.float64) / 1e3,
                np_=k['Np'].values.astype(np.int64), x=np.stack([k[c].values for c in 'XYZ'], 1).astype(np.float64) % L)


def find_parents(H):
    """Rockstar parents.c with RADIUS = rvir"""
    n = len(H['id'])
    pid = -np.ones(n, np.int64)
    tree = cKDTree(H['x'], boxsize=L)
    for i in np.argsort(-H['vmax'], kind='stable'):
        r = min(H['rvir'][i], L / 2.01)
        nb = np.asarray(tree.query_ball_point(H['x'][i], r), np.int64)
        nb = nb[H['rvir'][nb] < H['rvir'][i]]
        pid[nb] = H['id'][i]
    return pid


def hosts(path):
    H = read_list(path)
    pid = find_parents(H)
    m = (pid == -1) & (H['mvir'] > 0)
    return dict(x=H['x'][m], lm=np.log10(H['mvir'][m]), n_all=len(pid), n_hosts=int(m.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pkd', required=True)
    ap.add_argument('--cat', action='append', required=True)
    ap.add_argument('--ng', type=int, default=256)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--pp', default='/user/shadab/sahyadri_prod/sahyadri-sandbox/scripts/post-process')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.pp)
    import cam_mass
    import cpaint
    import halo_pk512 as H5
    import halo_pk_bins as hpb
    P = hosts(a.pkd)
    log('pkdgrav3: %d halos, %d hosts' % (P['n_all'], P['n_hosts']))
    S = hpb.SubCube(L, a.ng, H5.kedges(L, H5.BANDS[-1][1]))
    res = dict(pkd=a.pkd, hosts_P=P['n_hosts'], cats={})
    lines = ['# hosts (raw Rockstar + find_parents rule) against pkdgrav3; bins of log10 Mvir (own masses for counts, '
             'FastPM masses abundance matched for the spectra); k bands (h/Mpc) ' + ', '.join('%g-%g' % b for b in H5.BANDS)]
    for spec in a.cat:
        name, path = spec.split(':', 1)
        F = hosts(path)
        dm = cam_mass.am(F['lm'], P['lm'])
        lF = F['lm'] + np.interp(F['lm'], cpaint.MKNOTS, dm)
        cnt = {}
        for lo, hi in zip(H5.MEDGES[:-1], H5.MEDGES[1:]):
            nF = int(((F['lm'] >= lo) & (F['lm'] < hi)).sum())
            nP = int(((P['lm'] >= lo) & (P['lm'] < hi)).sum())
            cnt['%.1f' % lo] = (nF, nP)
        r = H5.one_sample_set(F['x'], lF, P['x'], P['lm'], S, a.workers)
        r.update(hosts_F=F['n_hosts'], counts_own=cnt, dm=dict(zip(['%.2f' % m for m in cpaint.MKNOTS],
                                                                     [float(v) for v in dm])))
        res['cats'][name] = r
        log('%s: %d halos, %d hosts' % (name, F['n_all'], F['n_hosts']))
        lines.append('=== %s (%s): %d hosts against %d' % (name, path, F['n_hosts'], P['n_hosts']))
        lines.append('  N_F/N_P own mass: ' + ' '.join('%s %.3f' % (k, v[0] / v[1]) for k, v in cnt.items() if v[1] > 0))
        lines.append('  dm at ' + ' '.join('%.1f:%+.3f' % (m, v) for m, v in zip(cpaint.MKNOTS, dm) if 9.9 < m < 13.1))
        for q, title in (('auto_ratio', 'auto P_ii F/P (noise removed)'), ('r_FP', 'r of F and P hosts (raw)')):
            lines.append('  ' + title)
            for k in r['keys']:
                lines.append('    %-9s ' % k + '  '.join('%.3f+-%.3f' % tuple(r['summary']['%g-%g' % b][q][k])
                                                      for b in H5.BANDS))
        ks = r['keys']
        lines.append('  cross P_ij F/P, lowest bin with the others')
        for b2 in ks[1:]:
            key = '%s|%s' % (ks[0], b2)
            lines.append('    %-19s ' % key + '  '.join('%.3f+-%.3f' % tuple(r['summary']['%g-%g' % b]['cross_ratio'][key])
                                                       for b in H5.BANDS))
    json.dump(res, open(a.out + '.json', 'w'), indent=1, default=float)
    open(a.out + '.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
