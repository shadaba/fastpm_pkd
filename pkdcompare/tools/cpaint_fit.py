#!/usr/bin/env python
"""Fit the concentration-painting calibration (cpaint.py) per output on pkdgrav3 Rockstar hosts.

usage: cpaint_fit.py --pp POSTPROCESS --pkd DIR[,DIR...] --aout outputs_a.txt --box 50 --npart 512 --pp-grid 512
                     [--snaps 0-100] --out calib.json
Each DIR holds out_<snap>.trees (ctrees ASCII) and out_<snap>.vahc. Several DIRs (seeds) are pooled.
"""
import argparse
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpaint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--pp', required=True)
ap.add_argument('--pkd', required=True)
ap.add_argument('--aout', required=True)
ap.add_argument('--box', type=float, required=True)
ap.add_argument('--npart', type=int, required=True)
ap.add_argument('--pp-grid', type=int, required=True)
ap.add_argument('--snaps', default='0-100')
ap.add_argument('--mmin', type=float, default=1e10)
ap.add_argument('--label', default='')
ap.add_argument('--shift', default='',
                help='OTFDIR:PKDDIR[,...]: FastPM runs with their pkdgrav3 twins; per output and mass bin the mean '
                     'log c offset of pkdgrav3 hosts against the model on FastPM hosts is stored and added on apply')
ap.add_argument('--out', required=True)
a = ap.parse_args()
sys.path.insert(0, a.pp)
import halo_table_io as hti  # noqa: E402
import pandas as pd  # noqa: E402

names = cpaint.rockstar_names(a.pp)
aout = np.sort(np.loadtxt(a.aout))
s0, s1 = (int(v) for v in a.snaps.split('-'))
cal = {'version': cpaint.VERSION, 'box': a.box, 'npart': a.npart, 'pp_grid': a.pp_grid, 'mmin_fit': a.mmin,
       'medges': [float(v) for v in cpaint.MEDGES], 'label': a.label,
       'sources': [os.path.join(*d.rstrip('/').split('/')[-2:]) for d in a.pkd.split(',')],
       'target': 'log10 c_NFW = log10(rvir / rs) of Rockstar hosts (pid = -1)', 'outputs': {}}
fitted = []
for s in range(s0, s1 + 1):
    F, Y, M = [], [], []
    for d in a.pkd.split(','):
        tf = os.path.join(d, 'out_%d.trees' % s)
        vf = os.path.join(d, 'out_%d.vahc' % s)
        if not (os.path.exists(tf) and os.path.exists(vf)):
            continue
        k = pd.read_csv(tf, sep=r'\s+', comment='#', header=None, names=names,
                        usecols=['ID', 'pid', 'mvir', 'rvir', 'rs'], engine='c')
        k = k[(k['pid'] == -1) & (k['rs'] > 0) & (k['mvir'] > a.mmin)]
        if len(k) == 0:
            continue
        v = pd.DataFrame(hti.read_records(vf)).set_index('haloID').reindex(k['ID'].values)
        F.append(cpaint.features(k['mvir'].values, v))
        Y.append(np.log10(k['rvir'].values / k['rs'].values))
        M.append(k['mvir'].values)
    n = sum(len(y) for y in Y)
    e = {'a': float(aout[s]), 'z': float(1 / aout[s] - 1)}
    if n >= cpaint.MIN_FIT:
        f = {key: np.concatenate([x[key] for x in F]) for key in F[0]}
        e.update(cpaint.fit_output(f, np.concatenate(Y), np.concatenate(M)))
        fitted.append(s)
        print('snap %3d z %6.3f: %6d hosts, rms full %.3f mass-only %.3f' % (s, e['z'], e['n'], e['full']['rms'],
                                                                            e['monly']['rms']), flush=True)
    else:
        e['n'] = n
    cal['outputs'][str(s)] = e
for s in range(s0, s1 + 1):
    e = cal['outputs'][str(s)]
    if 'full' not in e:
        if not fitted:
            raise SystemExit('no output has enough hosts')
        e['use'] = int(min(fitted, key=lambda t: abs(t - s)))
        print('snap %3d: %d hosts, uses output %d' % (s, e['n'], e['use']))
if a.shift:
    pairs = [p.split(':') for p in a.shift.split(',')]
    cal['shift_sources'] = [os.path.join(*o.rstrip('/').split('/')[-3:]) for o, _ in pairs]
    for s in range(s0, s1 + 1):
        if 'full' not in cal['outputs'][str(s)]:
            continue
        LK, MK, MU, MO = [], [], [], []
        for od, kd in pairs:
            ff = os.path.join(od, 'out_%d.fofso' % s)
            if not os.path.exists(ff):
                continue
            o = hti.read_records(ff)
            v = pd.DataFrame(hti.read_records(os.path.join(od, 'out_%d.vahc' % s))).set_index('haloID')
            v = v.reindex(o['haloID'].astype(np.int64))
            h = cpaint.hosts(o, a.box)
            _, mu, _ = cpaint.paint(cal, s, o['Mvir'].astype(float), v, o['haloID'], shift=False)
            MU.append(mu[h]); MO.append(o['Mvir'].astype(float)[h])
            k = pd.read_csv(os.path.join(kd, 'out_%d.trees' % s), sep=r'\s+', comment='#', header=None, names=names,
                            usecols=['pid', 'mvir', 'rvir', 'rs'], engine='c')
            k = k[(k['pid'] == -1) & (k['rs'] > 0)]
            LK.append(np.log10(k['rvir'].values / k['rs'].values)); MK.append(k['mvir'].values)
        if MU:
            sh = cpaint.mass_shift(np.concatenate(LK), np.concatenate(MK), np.concatenate(MU), np.concatenate(MO))
            cal['outputs'][str(s)]['shift'] = sh
            i11, i13 = np.searchsorted(cpaint.MEDGES, 10.75) - 1, np.searchsorted(cpaint.MEDGES, 13.1) - 1
            print('snap %3d: mean log c shift %+.3f at 10^10.6, %+.3f at 10^13' % (s, sh[i11], sh[i13]), flush=True)
cpaint.save(a.out, cal)
print('wrote', a.out, os.path.getsize(a.out), 'bytes')
