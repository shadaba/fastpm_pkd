#!/usr/bin/env python3
"""Fit the painted SO-mass model (mdpaint.py) per output on pkdgrav3 Rockstar hosts and add it to a calibration.

usage: mdelta_fit.py --cal IN.json --pkd DIR[,DIR...] --out OUT.json [--snaps 0-100|a,b,..] [--nproc N]

IN.json is a cpaint calibration (normal-score model); OUT.json is IN.json with cal['outputs'][<snap>]['mdelta'] added
to every fitted output (outputs with 'use' keep it: model_for follows it) and cal['mdelta'] (what was fitted); the
concentration model and the mass map are copied unchanged, so painting c is unchanged. Each DIR is a sahyadri
production halo directory with parquet/out_<snap>_{basic,vahc}.parquet (the calibration's sources, e.g. the L200N2048
r3, r4, r5 boxes); hosts as cpaint.read_hosts (pid = -1, rs > 0, Mvir > the calibration's mmin_fit), ranks within
each box (the calibration's rank 'box').
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpaint  # noqa: E402
import mdpaint  # noqa: E402


def read_pkd(d, snap, mmin):
    """hosts of cpaint.read_hosts (Parquet branch) with their SO masses: lm, E, logc, Y"""
    import pyarrow.parquet as pq
    pqp = cpaint._parquet_paths(d, snap)
    if pqp is None:
        return None
    cols = ['id', 'pid', 'Mvir', 'Rvir', 'rs', 'b1'] + mdpaint.MD
    b = pq.read_table(pqp[0], columns=cols)
    c = {k: b.column(k).to_numpy() for k in cols}
    nrow = b.num_rows
    del b
    mv, rs = c['Mvir'].astype(np.float64), c['rs'].astype(np.float64)
    sel = (c['pid'] == -1) & (rs > 0) & (mv > mmin)
    t = pq.read_table(pqp[1], columns=['haloID'] + cpaint.VAHC_COLS)
    if t.num_rows != nrow or not np.array_equal(t.column('haloID').to_numpy()[sel], c['id'][sel]):
        raise RuntimeError('%s: rows of basic and vahc are not the same halos' % pqp[1])
    v = {k: t.column(k).to_numpy()[sel].astype(np.float64) for k in cpaint.VAHC_COLS}
    v['b1'] = c['b1'][sel].astype(np.float64)
    del t
    m = mv[sel]
    E = cpaint.env_matrix(cpaint.features(m, v))
    logc = np.log10(c['Rvir'][sel].astype(np.float64) / rs[sel])
    Y = mdpaint.chain(m, *(c[k][sel].astype(np.float64) for k in mdpaint.MD))
    return np.log10(m), E, logc, Y


DIRS, MMIN, SMOOTH = [], 1e10, 1


def fit_one(s):
    t0 = time.time()
    L, E, C, Y, G = [], [], [], [], []
    for ib, d in enumerate(DIRS):
        r = read_pkd(d, s, MMIN)
        if r is None or len(r[0]) == 0:
            continue
        for lst, x in zip((L, E, C, Y), r):
            lst.append(x)
        G.append(np.full(len(r[0]), ib))
    n = sum(len(x) for x in L)
    if n < cpaint.MIN_FIT:
        return s, None, 'snap %3d: %d hosts, too few' % (s, n), time.time() - t0
    md = mdpaint.fit(np.concatenate(L), np.concatenate(E), np.concatenate(C), np.concatenate(Y),
                     group=np.concatenate(G), smooth=SMOOTH)
    Cs = md.pop('_corr')
    parts = []
    for lmv in (11.0, 12.0, 13.0):
        b = int(np.argmin(np.abs(cpaint.NS_CEN - lmv)))
        if not np.isfinite(Cs[b, 0, 0]):
            continue
        Lb = np.asarray(md['L'][b])
        S = Lb @ Lb.T
        parts.append('10^%g: corr(z_y, z_c) %s, resid corr y1-y2 %.2f y3-y4 %.2f, f0 %s' % (
            lmv, ' '.join('%.2f' % Cs[b, 0, 8 + i] for i in range(4)), S[0, 1] / np.sqrt(S[0, 0] * S[1, 1]),
            S[2, 3] / np.sqrt(S[2, 2] * S[3, 3]), ' '.join('%.4f' % md['f0'][i][b] for i in range(4))))
    return s, md, 'snap %3d: %8d hosts (%d boxes); %s' % (s, n, len(L), '; '.join(parts)), time.time() - t0


def main():
    global DIRS, MMIN, SMOOTH
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cal', required=True)
    ap.add_argument('--pkd', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--snaps', default=None, help="default: every output of the calibration")
    ap.add_argument('--smooth', type=int, default=1, help='mass windows averaged on each side (correlations)')
    ap.add_argument('--nproc', type=int, default=1)
    a = ap.parse_args()
    cal = cpaint.load(a.cal)
    if cal.get('model') != 'ns':
        raise SystemExit('the calibration has no normal-score model')
    DIRS = dirs = a.pkd.split(',')
    MMIN = mmin = float(cal.get('mmin_fit', 1e10))
    SMOOTH = a.smooth
    if a.snaps is None:
        SN = [int(s) for s in cal['outputs']]
    elif '-' in a.snaps:
        s0, s1 = (int(v) for v in a.snaps.split('-'))
        SN = [s for s in range(s0, s1 + 1) if str(s) in cal['outputs']]
    else:
        SN = [int(v) for v in a.snaps.split(',')]
    todo = [s for s in SN if 'use' not in cal['outputs'][str(s)]]

    if a.nproc > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(a.nproc) as pool:
            res = list(pool.imap_unordered(fit_one, sorted(todo, key=lambda t: -t)))
    else:
        res = [fit_one(s) for s in todo]
    fitted = {}
    for s, md, msg, dt in sorted(res, key=lambda r: r[0]):
        print(msg + ' [%.0f s]' % dt, flush=True)
        if md is not None:
            fitted[s] = md
    if not fitted:
        raise SystemExit('no output fitted')
    for s in todo:
        e = cal['outputs'][str(s)]
        if s in fitted:
            e['mdelta'] = fitted[s]
        else:                                 # the nearest fitted output's model
            e['mdelta'] = fitted[min(fitted, key=lambda t: abs(t - s))]
            print('snap %3d: the mdelta model of output %d' % (s, min(fitted, key=lambda t: abs(t - s))))
    cal['mdelta'] = {'version': mdpaint.MD_VERSION, 'sources': [os.path.join(*d.rstrip('/').split('/')[-2:]) for d in dirs],
                     'target': 'M200b, M200c, M500c, M2500c of Rockstar hosts (pid = -1) through the chained ratios '
                               '(mdpaint.py)', 'mmin_fit': mmin, 'smooth': a.smooth, 'from': os.path.basename(a.cal)}
    cpaint.save(a.out, cal)
    print('wrote', a.out, os.path.getsize(a.out), 'bytes')


if __name__ == '__main__':
    main()
