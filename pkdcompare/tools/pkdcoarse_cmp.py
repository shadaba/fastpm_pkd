#!/usr/bin/env python3
"""Rockstar hosts of coarse-step pkdgrav3 runs against the full-step pkdgrav3 run at the same ICs (L50N512 twins;
the same pipeline, Rockstar + consistent-trees + vahc, on each run's particles).

  pkdcoarse_cmp.py --ref DIR --runs NAME:DIR[,...] [--snaps 20,52,70,100] [--rules raw,am] [--ng 256] [--workers 8]
                   [--pp POSTPROCESS] --out PREFIX          (writes PREFIX.json and PREFIX.txt)

DIR: a pipeline halo directory (out_<snap>.trees). Hosts: pid = -1, rs > 0, Mvir > 0; Mvir is the trees' 'mvir'
column as the sahyadri readers name it (as cpaint.read_hosts), c = Rvir / rs.
1. Mass function: host counts per 0.25 dex of Mvir; ratio run / reference with Poisson errors (an upper bound: the
   runs share the ICs).
2. Matching: every reference host with Mvir >= 10^10 to the run's host, among its 8 nearest (periodic), that lies
   within 0.5 Rvir (reference) and is closest in log Mvir, if the mass ratio is within [1/2, 2]. Per 0.5-dex bin of
   the reference Mvir (halo_pk512.MEDGES): matched fraction, median and 16-84 % half-width of log10 run / reference
   of Mvir, c, vmax and M200b.
3. Clustering, per 0.5-dex bin (halo_pk512.MEDGES, >= halo_pk512.NMIN hosts in both): host auto P_ii ratio (Poisson
   noise removed), r of the two runs' hosts (raw, noise kept), cross P_ij ratio, per k band (halo_pk512.BANDS),
   octant jackknife errors; CIC on ng^3 with the window deconvolved (halo_pk512.one_sample_set). Rules: raw = the
   same Mvir edges in both runs; am = the run's masses abundance matched to the reference's (cam_mass.am), so a bin
   holds the same number of hosts in both.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cam_mass  # noqa: E402
import cpaint  # noqa: E402
import halo_pk512 as hp  # noqa: E402
import halo_pk_bins as hpb  # noqa: E402

L = hp.L
MF_EDGES = np.round(np.arange(10.0, 14.26, 0.25), 2)
COLS = ['Scale', 'ID', 'pid', 'mvir', 'rvir', 'rs', 'vmax', 'm200b', 'x', 'y', 'z']
NMIN_MATCH = 20


def read(d, snap, names):
    import pandas as pd
    k = pd.read_csv(os.path.join(d, 'out_%d.trees' % snap), sep=r'\s+', comment='#', header=None, names=names,
                    usecols=COLS, engine='c')
    k = k[(k['pid'] == -1) & (k['rs'] > 0) & (k['mvir'] > 0)]
    H = {c: k[c].values.astype(np.float64) for c in ('mvir', 'rvir', 'rs', 'vmax', 'm200b')}
    H['lm'] = np.log10(H['mvir'])
    x = np.mod(np.stack([k[c].values.astype(np.float64) for c in 'xyz'], 1), L)
    H['x'] = np.where(x >= L, x - L, x)
    H['a'] = float(k['Scale'].values[0])
    return H


def mass_function(R, P):
    nR, nP = np.histogram(R['lm'], MF_EDGES)[0], np.histogram(P['lm'], MF_EDGES)[0]
    with np.errstate(divide='ignore', invalid='ignore'):
        rat = nR / nP
        err = rat * np.sqrt(1.0 / nR + 1.0 / nP)
    return dict(nR=nR.tolist(), nP=nP.tolist(), ratio=rat.tolist(), err=err.tolist())


def match(R, P, lmin=10.0):
    """(reference rows with log Mvir >= lmin, the run's matched row or -1)"""
    from scipy.spatial import cKDTree
    sel = np.where(P['lm'] >= lmin)[0]
    d, j = cKDTree(R['x'], boxsize=L).query(P['x'][sel], k=8)
    dl = np.abs(R['lm'][j] - P['lm'][sel, None])
    dl = np.where((d < 0.5e-3 * P['rvir'][sel, None]) & (dl < np.log10(2.0)), dl, np.inf)
    b, rows = dl.argmin(1), np.arange(len(sel))
    return sel, np.where(np.isfinite(dl[rows, b]), j[rows, b], -1)


def matched_stats(R, P):
    sel, jm = match(R, P)
    q = dict(Mvir=lambda H: H['mvir'], c=lambda H: H['rvir'] / H['rs'], vmax=lambda H: H['vmax'],
             M200b=lambda H: H['m200b'])
    out, lp = {}, P['lm'][sel]
    for lo, hi in zip(hp.MEDGES[:-1], hp.MEDGES[1:]):
        m = (lp >= lo) & (lp < hi)
        if m.sum() < NMIN_MATCH:
            continue
        mm = m & (jm >= 0)
        i, j = sel[mm], jm[mm]
        r = dict(n=int(m.sum()), frac=float(mm.sum() / m.sum()))
        for nm, f in q.items():
            with np.errstate(divide='ignore', invalid='ignore'):
                x = np.log10(f(R)[j] / f(P)[i])
            x = x[np.isfinite(x)]
            p16, p50, p84 = np.percentile(x, [16, 50, 84]) if len(x) else (np.nan,) * 3
            r[nm] = (float(p50), float((p84 - p16) / 2))
        out['%.1f-%.1f' % (lo, hi)] = r
    return out


def one_run(name, d, ref, snaps, rules, ng, workers, names):
    S = hpb.SubCube(L, ng, hp.kedges(L, hp.BANDS[-1][1]))
    res = []
    for snap in snaps:
        t0 = time.time()
        R, P = read(d, snap, names), read(ref, snap, names)
        r = dict(snap=snap, z=1 / P['a'] - 1, hosts=[int(len(R['lm'])), int(len(P['lm']))],
                 mf=mass_function(R, P), match=matched_stats(R, P), rules={})
        for rule in rules:
            lR = R['lm']
            if rule == 'am':
                lR = lR + np.interp(lR, cpaint.MKNOTS, cam_mass.am(R['lm'], P['lm']))
            r['rules'][rule] = hp.one_sample_set(R['x'], lR, P['x'], P['lm'], S, workers)
        res.append(r)
        print('%s output %d done in %.0f s' % (name, snap, time.time() - t0), flush=True)
    return res


def report(R, rules):
    bands = ['%g-%g' % b for b in hp.BANDS]
    L_ = ['# coarse-step pkdgrav3 / full-step pkdgrav3, Rockstar hosts, L50N512 seed 63048']
    for name, res in R.items():
        for r in res:
            L_.append('=== %s, output %d (z = %.2f): hosts run/ref %d/%d' % (name, r['snap'], r['z'], *r['hosts']))
            mf = r['mf']
            L_.append('  mass function run/ref per 0.25 dex (log Mvir lower edge: ratio +- Poisson, ref count)')
            L_.append('    ' + '  '.join('%.2f: %.3f+-%.3f (%d)' % (MF_EDGES[i], mf['ratio'][i], mf['err'][i],
                                                                    mf['nP'][i])
                                         for i in range(len(MF_EDGES) - 1) if mf['nP'][i] >= 20))
            L_.append('  matched (ref bin: n, fraction; median [half 16-84] of log10 run/ref)')
            for k, m in r['match'].items():
                L_.append('    %-9s n %6d frac %.3f  ' % (k, m['n'], m['frac']) + '  '.join(
                    '%s %+.4f [%.3f]' % (q, *m[q]) for q in ('Mvir', 'c', 'vmax', 'M200b')))
            for rule in rules:
                B = r['rules'][rule]
                L_.append('  clustering, rule %s; per k band (h/Mpc) %s' % (rule, ', '.join(bands)))
                for k in B['keys']:
                    s = B['summary']
                    L_.append('    %-9s %6d/%-6d auto F/P ' % (k, B['nF'][k], B['nP'][k])
                              + ' '.join('%.3f+-%.3f' % s[bd]['auto_ratio'][k] for bd in bands)
                              + '  r ' + ' '.join('%.3f' % s[bd]['r_FP'][k][0] for bd in bands))
                ks = B['keys']
                for a, b in zip(ks[:-1], ks[1:]):
                    key = '%s|%s' % (a, b)
                    L_.append('    cross %-19s ' % key + ' '.join(
                        '%.3f+-%.3f' % B['summary'][bd]['cross_ratio'][key] for bd in bands))
    return '\n'.join(L_)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--snaps', default='20,52,70,100')
    ap.add_argument('--rules', default='raw,am')
    ap.add_argument('--ng', type=int, default=256)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--pp', default='/user/shadab/sahyadri_prod/sahyadri-sandbox/scripts/post-process')
    ap.add_argument('--out', required=True)
    A = ap.parse_args()
    names = cpaint.rockstar_names(A.pp)
    snaps = [int(s) for s in A.snaps.split(',')]
    rules = A.rules.split(',')
    R = {}
    for item in A.runs.split(','):
        name, d = item.split(':')
        R[name] = one_run(name, d, A.ref, snaps, rules, A.ng, A.workers, names)
    with open(A.out + '.json', 'w') as f:
        json.dump(dict(runs=R, MF_EDGES=MF_EDGES.tolist(), MEDGES=hp.MEDGES, BANDS=hp.BANDS, ng=A.ng), f)
    txt = report(R, rules)
    with open(A.out + '.txt', 'w') as f:
        f.write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
