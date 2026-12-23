#!/usr/bin/env python3
"""Refit the FastPM -> pkdgrav3 mass map of a cpaint calibration on hosts of Rockstar's rule at the calibrated Mvir and
Rvir (host rule 'cal'), and copy the map into other calibrations.

  cpaint_remap.py --pp POSTPROCESS --cal IN.json --twins OTF:PKD[,OTF:PKD...] --box 50 --out OUT.json
                  [--copy IN2.json:OUT2.json[,...]] [--snaps all|a,b,..] [--nproc 8] [--workers 4]

Why: halo_otf's in-run host rule uses FastPM's own Mvir and Rvir. The tables carry the calibrated Mvir (the mass
map) and Rvir = Rvir_fastpm (Mvir / Mvir_fastpm)^(1/3), 1.5-10 % larger, so 0.5-0.9 % of the in-run hosts lie inside
a bigger halo's Rvir of the tables, which Rockstar never allows. With host rule 'cal', otf_to_parquet.py re-applies
the rule with the calibrated values (cpaint.host_parents, the rule of halo_otf.c); the mass map has to be fitted on
those hosts.

Per output with a mass map (outputs with 'use' keep pointing to their fitted output):
  dm_0 = abundance matching (cpaint.mass_map_am, pooled over the twins) of the in-run FastPM hosts against the
         pkdgrav3 hosts of the twins (pid = -1, rs > 0, as cpaint_fit.py --map am);
  then hosts_i = rule(M_cal(dm_i), R_cal(dm_i)) in each twin and dm_{i+1} = abundance matching of hosts_i, until the
  hosts no longer change (at most MAXIT iterations; the change of the last step is recorded).
OUT is IN with the new maps ('mmap': kind 'am', host_rule 'cal', iterations, hosts changed in the last step, in-run
hosts that are subhalos under the rule) and 'host_rule': 'cal' at the top. --copy IN2:OUT2 writes OUT2 = IN2 with
the new maps of every output IN2 has (e.g. cpaint_L200N2048.json, whose map is copied from the L50N512 twins), its
'mmap_from' updated and 'host_rule': 'cal'.
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpaint  # noqa: E402

MAXIT = 6
A = None


def read_twin(od, kd, snap, names):
    """FastPM halos of one twin (own Mvir, Rvir, positions, in-run host flags) and the pkdgrav3 host masses"""
    import halo_table_io as hti
    import pandas as pd
    fo = os.path.join(od, 'out_%d.fofso' % snap)
    if not os.path.exists(fo):
        return None
    o = hti.read_records(fo)
    k = pd.read_csv(os.path.join(kd, 'out_%d.trees' % snap), sep=r'\s+', comment='#', header=None, names=names,
                    usecols=['pid', 'mvir', 'rs'], engine='c')
    mk = k['mvir'].values[(k['pid'].values == -1) & (k['rs'].values > 0)].astype(np.float64)
    return dict(m=np.asarray(o['Mvir'], np.float64), r=np.asarray(o['Rvir'], np.float64),
                x=np.stack([np.asarray(o[c], np.float64) for c in 'xyz'], 1),
                host_otf=cpaint.hosts(o, A.box), mk=mk)


def rule_hosts(t, dm):
    e = {'mmap': {'dm': list(dm)}}
    mc, rc = cpaint.cal_mass_radius(e, t['m'], t['r'])
    pr, _ = cpaint.host_parents(t['x'], mc, rc, A.box, workers=A.workers)
    return pr < 0


def one_snap(snap):
    t0 = time.time()
    names = cpaint.rockstar_names(A.pp)
    T = [read_twin(od, kd, snap, names) for od, kd in A.pairs]
    T = [t for t in T if t is not None]
    if not T:
        return snap, None, 'no FastPM tables'
    mk = [t['mk'] for t in T]
    dm = cpaint.mass_map_am([t['m'][t['host_otf']] for t in T], mk)
    dm0 = list(dm)
    prev = [t['host_otf'] for t in T]
    nchg, it = -1, 0
    for it in range(1, MAXIT + 1):
        H = [rule_hosts(t, dm) for t in T]
        nchg = int(sum((h != p).sum() for h, p in zip(H, prev)))
        dm = cpaint.mass_map_am([t['m'][h] for t, h in zip(T, H)], mk)
        prev = H
        if nchg == 0 and it > 1:
            break
    sub_otf = int(sum((t['host_otf'] & ~h).sum() for t, h in zip(T, prev)))
    n_otf = int(sum(t['host_otf'].sum() for t in T))
    m = dict(kind='am', host_rule='cal', iterations=it, hosts_changed_last=nchg, dm=[float(v) for v in dm],
             hosts=int(sum(h.sum() for h in prev)), hosts_in_run=n_otf, in_run_hosts_made_sub=sub_otf)
    i = [int(np.argmin(np.abs(cpaint.MKNOTS - x))) for x in (10.0, 10.5, 11.0, 12.0, 13.0)]
    msg = ('snap %3d: %d iterations (last changed %d), in-run hosts %d, %d of them subhalos under the rule (%.2f%%); '
           'dm at 1e10/10.5/11/12/13: %s (in-run hosts: %s), %.0f s'
           % (snap, it, nchg, n_otf, sub_otf, 100.0 * sub_otf / max(n_otf, 1),
              ' '.join('%+.3f' % dm[j] for j in i), ' '.join('%+.3f' % dm0[j] for j in i), time.time() - t0))
    return snap, m, msg


def main():
    global A
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pp', required=True)
    ap.add_argument('--cal', required=True)
    ap.add_argument('--twins', required=True, help='OTFDIR:PKDDIR[,...] (FastPM halo_otf, pkdgrav3 pipeline halos)')
    ap.add_argument('--box', type=float, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--copy', default='', help='IN2.json:OUT2.json[,...]: calibrations that get the new maps')
    ap.add_argument('--snaps', default='all')
    ap.add_argument('--nproc', type=int, default=8)
    ap.add_argument('--workers', type=int, default=4)
    A = ap.parse_args()
    sys.path.insert(0, A.pp)
    A.pairs = [p.split(':') for p in A.twins.split(',')]
    cal = cpaint.load(A.cal)
    snaps = [int(s) for s, e in cal['outputs'].items() if 'use' not in e and 'mmap' in e]
    if A.snaps != 'all':
        want = {int(v) for v in A.snaps.split(',')}
        snaps = [s for s in snaps if s in want]
    snaps = sorted(snaps)
    if A.nproc > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(A.nproc) as pool:
            res = pool.map(one_snap, snaps, chunksize=1)
    else:
        res = [one_snap(s) for s in snaps]
    new = copy.deepcopy(cal)
    for s, m, msg in res:
        print(msg, flush=True)
        if m is not None:
            new['outputs'][str(s)]['mmap'] = m
    new['host_rule'] = 'cal'
    new['mmap_host_rule'] = dict(rule='cal', tool='cpaint_remap.py', date=time.strftime('%Y-%m-%d'),
                                 twins=[os.path.join(*o.rstrip('/').split('/')[-3:]) for o, _ in A.pairs],
                                 previous=os.path.basename(A.cal))
    cpaint.save(A.out, new)
    print('wrote', A.out, os.path.getsize(A.out), 'bytes', flush=True)
    for pair in [p for p in A.copy.split(',') if p]:
        src, dst = pair.split(':')
        c2 = cpaint.load(src)
        n = 0
        for s, e in c2['outputs'].items():
            if 'use' in e:
                continue
            m = cpaint.model_for(new, int(s)).get('mmap')
            if m is not None:
                e['mmap'] = m
                n += 1
        c2['host_rule'] = 'cal'
        mf = dict(c2.get('mmap_from', {}))
        mf.update(file=os.path.basename(A.out), label=new.get('label', ''), host_rule='cal')
        c2['mmap_from'] = mf
        cpaint.save(dst, c2)
        print('wrote %s (%d output maps from %s)' % (dst, n, os.path.basename(A.out)), flush=True)


if __name__ == '__main__':
    main()
