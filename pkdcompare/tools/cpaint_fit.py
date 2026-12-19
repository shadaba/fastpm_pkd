#!/usr/bin/env python
"""Fit the concentration-painting calibration (cpaint.py) per output on pkdgrav3 Rockstar hosts.

usage: cpaint_fit.py --pp POSTPROCESS --pkd DIR[,DIR...] --aout outputs_a.txt --box 50 --npart 512 --pp-grid 512
                     [--snaps 0-100|a,b,..] [--shift OTF:PKD,...] [--map none|am|pairs] [--mmap-from CAL] [--envrad]
                     [--resid gauss|emp] [--nproc N] [--rank box|pooled] [--b1-kmax K] --out calib.json
Each DIR holds out_<snap>.trees (ctrees ASCII) and out_<snap>.vahc, or is a sahyadri production halo directory with
parquet/out_<snap>_{basic,vahc}.parquet (cpaint.read_hosts). Several DIRs (boxes) are pooled; with --rank box (the
default) the normal scores are ranks within each box, as a catalogue is ranked among its own hosts when painted.
--map (needs the FastPM twins of --shift): per output a map of FastPM host Mvir to pkdgrav3-equivalent Mvir, by
abundance matching (am) or the median of matched pairs (pairs); applied before painting, and with --envrad the
n R200b environment is taken at the radius of the mapped mass. The shift is computed after the map.
--mmap-from CAL: copy the mass map of every output from another calibration (a box without FastPM twins at the same
particle spacing, e.g. the production L200N2048 runs with the map of the L50N512 twins).
--nproc N: N outputs are fitted at a time (processes).
"""
import argparse
import os
import sys
import time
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
ap.add_argument('--map', default='none', choices=['none', 'am', 'pairs'])
ap.add_argument('--envrad', action='store_true')
ap.add_argument('--resid', default='gauss', choices=['gauss', 'emp'])
ap.add_argument('--diag', default='100,52', help='outputs with printed mass diagnostics')
ap.add_argument('--model', default='ns', choices=['ns', 'ols'],
                help='ns: normal-score (Gaussian copula) model smooth in mass (cpaint.fit_ns); ols: global OLS (v2)')
ap.add_argument('--ns-method', default='vc', choices=['vc', 'win'])
ap.add_argument('--ns-lam', type=float, default=None)
ap.add_argument('--ns-het', action='store_true')
ap.add_argument('--ns-basis', default='lin', choices=['lin', 'hinge'])
ap.add_argument('--ns-s2', default='unit', choices=['unit', 'resid'],
                help='residual variance: 1 - <zbar^2> (painted score has unit variance) or the fit residual')
ap.add_argument('--rank', default='box', choices=['box', 'pooled'],
                help='normal scores ranked within each --pkd box (as on application) or among the pooled hosts')
ap.add_argument('--mmap-from', help='calibration whose per-output mass map is copied (instead of --map)')
ap.add_argument('--b1-kmax', type=float, help='kmax [h/Mpc] of the vahc b1 (metadata)')
ap.add_argument('--nproc', type=int, default=1)
ap.add_argument('--out', required=True)
a = ap.parse_args()
sys.path.insert(0, a.pp)
import halo_table_io as hti  # noqa: E402
import pandas as pd  # noqa: E402

names = cpaint.rockstar_names(a.pp)
aout = np.sort(np.loadtxt(a.aout))
if '-' in a.snaps:
    s0, s1 = (int(v) for v in a.snaps.split('-'))
    SN = list(range(s0, s1 + 1))
else:
    SN = sorted(int(v) for v in a.snaps.split(','))
DIAG = [int(v) for v in a.diag.split(',')]
PKD = a.pkd.split(',')
cal = {'version': cpaint.VERSION, 'model': a.model, 'resid': a.resid, 'envrad': bool(a.envrad), 'map': a.map, 'box': a.box, 'npart': a.npart, 'pp_grid': a.pp_grid, 'mmin_fit': a.mmin,
       'medges': [float(v) for v in cpaint.MEDGES], 'label': a.label,
       'sources': [os.path.join(*d.rstrip('/').split('/')[-2:]) for d in PKD],
       'target': 'log10 c_NFW = log10(rvir / rs) of Rockstar hosts (pid = -1)', 'outputs': {}}
if a.b1_kmax is not None:
    cal['b1_kmax'] = a.b1_kmax


def fit_one(s):
    """fit output s on the hosts of all --pkd boxes; returns (s, calibration entry, log line, seconds)"""
    t0 = time.time()
    F, Y, M, G = [], [], [], []
    for ib, d in enumerate(PKD):
        if not cpaint.has_hosts(d, s):
            continue
        k, v = cpaint.read_hosts(d, s, names, mmin=a.mmin)
        if len(k) == 0:
            continue
        F.append(cpaint.features(k['mvir'].values, v))
        Y.append(np.log10(k['rvir'].values / k['rs'].values))
        M.append(k['mvir'].values)
        G.append(np.full(len(k), ib))
        del k, v
    n = sum(len(y) for y in Y)
    e = {'a': float(aout[s]), 'z': float(1 / aout[s] - 1)}
    msg = 'snap %3d z %6.3f: %d hosts in %d boxes, too few: uses the nearest fitted output' % (s, e['z'], n, len(Y))
    if n >= cpaint.MIN_FIT:
        f = {key: np.concatenate([x[key] for x in F]) for key in F[0]}
        if a.model == 'ols':
            e.update(cpaint.fit_output(f, np.concatenate(Y), np.concatenate(M)))
            msg = 'snap %3d z %6.3f: %6d hosts, rms full %.3f mass-only %.3f' % (s, e['z'], e['n'], e['full']['rms'],
                                                                              e['monly']['rms'])
        else:
            Em = cpaint.env_matrix(f)
            ok = np.all(np.isfinite(Em), axis=1)
            kw = dict(het=a.ns_het, basis=a.ns_basis, method=a.ns_method, s2mode=a.ns_s2,
                      group=np.concatenate(G) if a.rank == 'box' else None)
            if a.ns_lam is not None:
                kw['lam'] = a.ns_lam
            lm = np.log10(np.concatenate(M))
            e['ns'] = cpaint.fit_ns(lm, Em, np.concatenate(Y), **kw)
            e['n'] = int(ok.sum())
            ns = e['ns']
            dg = ns.pop('_diag')
            at = lambda t, m: np.interp(m, cpaint.NS_CEN, t)  # noqa: E731
            msg = ('snap %3d z %6.3f: %8d hosts (%d boxes; %.4f with all ENV); normal-score model at 10^10.6 / 10^12.1: '
                   'residual variance used %.3f / %.3f (fit residual %.3f / %.3f, <zbar^2> %.3f / %.3f)' % (
                       s, e['z'], e['n'], len(Y), ok.mean(), at(ns['s2'], 10.625), at(ns['s2'], 12.125),
                       at(dg['s2resid'], 10.625), at(dg['s2resid'], 12.125), at(dg['vpred'], 10.625),
                       at(dg['vpred'], 12.125)))
    else:
        e['n'] = n
    return s, e, msg, time.time() - t0


if a.nproc > 1:
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.nproc) as pool:      # high-z outputs (few hosts) last
        res = list(pool.imap_unordered(fit_one, sorted(SN, key=lambda t: -t)))
else:
    res = map(fit_one, SN)
fitted = []
for s, e, msg, dt in res:
    print(msg + ' [%.0f s]' % dt, flush=True)
    cal['outputs'][str(s)] = e
    if 'full' in e or 'ns' in e:
        fitted.append(s)
for s in SN:
    e = cal['outputs'][str(s)]
    if 'full' not in e and 'ns' not in e:
        if not fitted:
            raise SystemExit('no output has enough hosts')
        e['use'] = int(min(fitted, key=lambda t: abs(t - s)))
        print('snap %3d: %d hosts, uses output %d' % (s, e['n'], e['use']))
cal['outputs'] = {str(s): cal['outputs'][str(s)] for s in SN}       # in output order
if a.model == 'ns':
    cal['rank'] = a.rank
if a.mmap_from:
    if a.map != 'none' or a.shift:
        raise SystemExit('--mmap-from replaces --map / --shift')
    src = cpaint.load(a.mmap_from)
    cal['map'] = src.get('map', 'none')
    cal['mmap_from'] = {'file': os.path.basename(a.mmap_from), 'label': src.get('label', ''),
                        'box': src.get('box'), 'npart': src.get('npart'),
                        'shift_sources': src.get('shift_sources', [])}
    for s in SN:
        e = cal['outputs'][str(s)]
        if 'use' in e:
            continue
        m = cpaint.model_for(src, s).get('mmap')
        if m is not None:
            e['mmap'] = m
    print('mass map of every fitted output copied from', a.mmap_from, flush=True)
if a.map != 'none' and not a.shift and not a.mmap_from:
    raise SystemExit('--map needs the FastPM twins (--shift OTF:PKD,...)')
if a.shift:
    pairs = [p.split(':') for p in a.shift.split(',')]
    cal['shift_sources'] = [os.path.join(*o.rstrip('/').split('/')[-3:]) for o, _ in pairs]
    for s in SN:
        if 'full' not in cal['outputs'][str(s)] and 'ns' not in cal['outputs'][str(s)]:
            continue
        TW = []
        for od, kd in pairs:
            ff = os.path.join(od, 'out_%d.fofso' % s)
            if not os.path.exists(ff):
                continue
            o = hti.read_records(ff)
            v = pd.DataFrame(hti.read_records(os.path.join(od, 'out_%d.vahc' % s))).set_index('haloID')
            v = v.reindex(o['haloID'].astype(np.int64))
            h = cpaint.hosts(o, a.box)
            k = pd.read_csv(os.path.join(kd, 'out_%d.trees' % s), sep=r'\s+', comment='#', header=None, names=names,
                            usecols=['pid', 'x', 'y', 'z', 'mvir', 'rvir', 'rs'], engine='c')
            k = k[(k['pid'] == -1) & (k['rs'] > 0)]
            TW.append((o[h], v[h], k))
        if not TW:
            continue
        e = cal['outputs'][str(s)]
        mo = [t[0]['Mvir'].astype(float) for t in TW]
        mk = [t[2]['mvir'].values for t in TW]
        IO, IK = [], []
        for o, v, k in TW:
            io, ik = cpaint.match(np.stack([o['x'], o['y'], o['z']], 1), o['Mvir'], o['Rvir'],
                                  np.stack([k['x'], k['y'], k['z']], 1), k['mvir'].values, a.box)
            IO.append(io); IK.append(ik)
        if a.map == 'am':
            e['mmap'] = {'kind': 'am', 'dm': cpaint.mass_map_am(mo, mk)}
        elif a.map == 'pairs':
            e['mmap'] = {'kind': 'pairs', 'dm': cpaint.mass_map_pairs(
                np.concatenate([x[i] for x, i in zip(mo, IO)]), np.concatenate([x[i] for x, i in zip(mk, IK)]))}
        if s in DIAG:     # what the mass bias is: both conditional means, the mass function ratio, the maps
            po = np.log10(np.concatenate([x[i] for x, i in zip(mo, IO)]))
            pk = np.log10(np.concatenate([x[i] for x, i in zip(mk, IK)]))
            am = cpaint.mass_map_am(mo, mk)
            pm = cpaint.mass_map_pairs(10**po, 10**pk)
            lo_all, lk_all = np.log10(np.concatenate(mo)), np.log10(np.concatenate(mk))
            print('snap %3d mass diagnostics (%d matched pairs): bin | n OTF/pkd hosts | mean log(Mpkd/Motf) '
                  'binned by Motf, by Mpkd | map am, pairs' % (s, len(po)), flush=True)
            for b0 in np.arange(10.0, 14.01, 0.25):
                bo, bk = (po >= b0) & (po < b0 + 0.25), (pk >= b0) & (pk < b0 + 0.25)
                no = ((lo_all >= b0) & (lo_all < b0 + 0.25)).sum()
                nk = ((lk_all >= b0) & (lk_all < b0 + 0.25)).sum()
                if no < 10 and nk < 10:
                    continue
                i = int(np.argmin(np.abs(cpaint.MKNOTS - (b0 + 0.125))))
                print('  [%.2f,%.2f) %6d/%6d %.3f | %+.3f  %+.3f | %+.3f %+.3f' % (
                    b0, b0 + 0.25, no, nk, no / max(nk, 1),
                    (pk[bo] - po[bo]).mean() if bo.sum() > 10 else np.nan,
                    (pk[bk] - po[bk]).mean() if bk.sum() > 10 else np.nan, am[i], pm[i]), flush=True)
        if a.model == 'ns':          # the normal-score model has the pkdgrav3 marginal by construction: no shift
            continue
        LK, MK, MU, MO = [], [], [], []
        for o, v, k in TW:
            _, mu, _, mmap = cpaint.paint(cal, s, o['Mvir'].astype(float), v, o['haloID'], shift=False)
            MU.append(mu); MO.append(mmap)
            LK.append(np.log10(k['rvir'].values / k['rs'].values)); MK.append(k['mvir'].values)
        if MU:
            sh = cpaint.mass_shift(np.concatenate(LK), np.concatenate(MK), np.concatenate(MU), np.concatenate(MO))
            cal['outputs'][str(s)]['shift'] = sh
            i11, i13 = np.searchsorted(cpaint.MEDGES, 10.75) - 1, np.searchsorted(cpaint.MEDGES, 13.1) - 1
            print('snap %3d: mean log c shift %+.3f at 10^10.6, %+.3f at 10^13' % (s, sh[i11], sh[i13]), flush=True)
cpaint.save(a.out, cal)
print('wrote', a.out, os.path.getsize(a.out), 'bytes')
