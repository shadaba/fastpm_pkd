#!/usr/bin/env python3
"""Galaxy-level tests of FastPM against pkdgrav3 at matched initial conditions (L200N2048 r3) on BGS box mocks made by
the sahyadri_mocks HOD tool (branch phase0-1-box-mocks; Smith et al. 2024 HOD, M_r - 5 log h < -18, seed 1):
pkdgrav3's Rockstar hosts as in production, FastPM's hosts through fpm_hod_halos.py (calibrated M200b, pkdgrav3 ids on
matched hosts, so matched hosts draw the same random numbers in both mocks).

Statistics of every mock and magnitude threshold (gal_stats.py; delete-one-octant jackknife rows): real space:
P0(k), P_gm(k) with the code's matter (FastPM's 0.8 % subsample and the same particle IDs in pkdgrav3's 1 %), xi(r),
wp(rp) (pimax 40 Mpc/h), counts in spheres of R = 2, 4, 8, 16 Mpc/h about a 64^3 grid of centres, bispectrum
(shells of width 2 k_f, centres 2-18 k_f), position-dependent power in 4^3 and 8^3 sub-boxes and its response to the
code's sub-box matter overdensity; redshift space (s_z = z + v_z / (a H), line of sight z): P0, P2, P4, xi_0, xi_2,
xi_4 from (s, mu) counts, wp(rp). Per pair of mocks (a, b): the cross spectra of a and b (raw; real and redshift
space) and the cell-by-cell correlation of the sphere counts. Matter of both codes: P(k) and cross, bispectrum,
top-hat moments and cell correlation, response.

  gal_tests.py --mocks LABEL=CODE:PATH,... --pairs A:B,... --pp PP --fpm-pkc DIR --pkd-pkc DIR --steps STEPS
               --snap 82 [--thresholds=-18,-19,-20,-21] [--threads 16] --out PREFIX      (PREFIX.json)
    CODE is F (FastPM) or P (pkdgrav3): which code's matter field the mock is crossed with.
"""
import argparse
import glob
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gal_stats as gs  # noqa: E402
import halo_pk_bins as hpb  # noqa: E402
import meshpk  # noqa: E402

R_EDGES = np.logspace(np.log10(0.05), np.log10(50.0), 21)
RP_EDGES = np.logspace(np.log10(0.05), np.log10(25.0), 19)      # as sahyadri_mocks stats/jackknife.py
PIMAX = 40.0
S_EDGES = np.logspace(np.log10(0.5), np.log10(50.0), 17)
NMU = 40
RADII = (2.0, 4.0, 8.0, 16.0)
NC = 64
SUBBOX = ((4, 128), (8, 64))                # (sub-boxes per side, mesh per sub-box)
A = None


def log(s):
    print('%s %s' % (time.strftime('%H:%M:%S'), s), flush=True)


def lists(d):
    if isinstance(d, dict):
        return {str(k): lists(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [lists(v) for v in d]
    if isinstance(d, np.ndarray):
        return d.tolist()
    if isinstance(d, (np.floating, np.integer)):
        return d.item()
    return d


def read_mock(path):
    import pyarrow.parquet as pq
    cols = ['x', 'y', 'z', 'vx', 'vy', 'vz', 'abs_mag', 'is_central', 'halo_id']
    t = pq.read_table(path, columns=cols)
    T = {c: t.column(c).to_numpy() for c in cols}
    return dict(pos=np.stack([T['x'], T['y'], T['z']], 1).astype(np.float64),
                vel=np.stack([T['vx'], T['vy'], T['vz']], 1).astype(np.float64),
                mag=T['abs_mag'].astype(np.float64), cen=T['is_central'].astype(bool), hid=T['halo_id'])


def subset(m, th):
    s = m['mag'] < th
    return {k: v[s] for k, v in m.items()}


def rsd(cat, L, aH):
    s = cat['pos'].copy()
    s[:, 2] += cat['vel'][:, 2] / aH
    return np.mod(s, L)


def read_matter(step):
    hpb.A = SimpleNamespace(fpm_pkc=A.fpm_pkc, pkd_pkc=A.pkd_pkc)
    return hpb.read_matter(step)


def header(step):
    from pkcreader import PKCFile
    f = sorted(glob.glob(os.path.join(A.fpm_pkc, 'snap.%05d.s*.pkc' % step)))[0]
    return PKCFile(f).header


def subbox_edges(L, ns):
    kfs = 2 * np.pi / (L / ns)
    return kfs * np.arange(1.5, 1.0 / kfs + 0.5 + 1e-9, 1.0)


class Ctx:
    def __init__(self, L, Ng, threads):
        self.L, self.threads = L, threads
        self.F = gs.Fourier(L, Ng, meshpk.edges_lin_log(L, 0.3, 1.0, 6))
        self.B = gs.Bispec(self.F)
        self.cells_oc = hpb.octant_of(gs.cell_centres(L, NC), L)
        self.counter = gs.pair_counter()


def catalogue_stats(cat, C, Msample, dL, aH):
    """statistics of one catalogue; returns (results, handles for the cross statistics)"""
    t0 = time.time()
    L, th = C.L, C.threads
    s = rsd(cat, L, aH)
    hr, hs = C.F.sample(cat['pos'], th), C.F.sample(s, th)
    out = dict(N=len(cat['pos']), n=len(cat['pos']) / L ** 3, fsat=float(1 - cat['cen'].mean()))
    sp = C.F.spectra({'g': hr, 'm': Msample}, ['g'], {'gm': ('g', 'm')}, ells=(0,))
    out['P0_real'], out['raw_real'], out['Pgm'] = sp['g:0'], sp['raw:g'], sp['gm']
    sp = C.F.spectra({'g': hs}, ['g'], {}, ells=(0, 2, 4))
    out['P0_rsd'], out['P2_rsd'], out['P4_rsd'], out['raw_rsd'] = sp['g:0'], sp['g:2'], sp['g:4'], sp['raw:g']
    t1 = time.time()
    out['xi_r'] = gs.xi_r(cat['pos'], L, R_EDGES, th, C.counter)
    out['wp_real'] = gs.wp_rp(cat['pos'], L, RP_EDGES, PIMAX, th, C.counter)
    out['wp_rsd'] = gs.wp_rp(s, L, RP_EDGES, PIMAX, th, C.counter)
    xl = gs.xi_ell(s, L, S_EDGES, th, NMU, counter=C.counter)
    out['xi0_rsd'], out['xi2_rsd'], out['xi4_rsd'] = xl[0], xl[2], xl[4]
    t2 = time.time()
    cnt = gs.sphere_counts(cat['pos'], L, RADII, NC, th)
    out['cic'] = {R: gs.count_moments(n, C.cells_oc) for R, n in cnt.items()}
    out['B'], out['Q'], out['Pshell'] = C.B.measure(hr)
    out['resp'] = {}
    for ns, M in SUBBOX:
        Pk, cnts, k, nm = gs.subbox_power(cat['pos'], L, ns, M, subbox_edges(L, ns), th)
        R, s2 = gs.response(Pk, dL[ns], ns)
        out['resp'][ns] = dict(R=R, sigma2_L=s2, k=k, nmodes=nm, Pmean=Pk.mean(0),
                               Rg=gs.response(Pk, cnts / cnts.mean() - 1, ns)[0])
    out['t_s'] = [round(t1 - t0, 1), round(t2 - t1, 1), round(time.time() - t2, 1)]
    return out, dict(real=hr, rsd=hs, counts=cnt)


def cross_stats(ha, hb, C):
    sp = C.F.spectra({'a': ha['real'], 'b': hb['real']}, [], {'ab': ('a', 'b')})
    sr = C.F.spectra({'a': ha['rsd'], 'b': hb['rsd']}, [], {'ab': ('a', 'b')})
    corr = {R: gs.corr_rows(ha['counts'][R], hb['counts'][R], C.cells_oc) for R in RADII}
    return dict(X_real=sp['ab'], X_rsd=sr['ab'], cell_corr=corr)


def main():
    global A
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mocks', required=True)
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--pp', required=True)
    ap.add_argument('--fpm-pkc', required=True)
    ap.add_argument('--pkd-pkc', required=True)
    ap.add_argument('--steps', required=True)
    ap.add_argument('--snap', type=int, default=82)
    ap.add_argument('--thresholds', default='-18,-19,-20,-21')
    ap.add_argument('--box', type=float, default=200.0)
    ap.add_argument('--ng', type=int, default=512)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--out', required=True)
    A = ap.parse_args()
    sys.path.insert(0, A.pp)
    t0 = time.time()
    rows = [ln.split() for ln in open(A.steps) if ln.strip() and not ln.startswith('#')]
    step, zz = int(rows[A.snap][0]), float(rows[A.snap][2])
    a = 1.0 / (1.0 + zz)
    h = header(step)
    om, ol = float(h['omega_m']), float(h['omega_l'])
    aH = a * 100.0 * np.sqrt(om / a ** 3 + ol)
    mocks = {}
    for item in A.mocks.split(','):
        lab, rest = item.split('=', 1)
        code, path = rest.split(':', 1)
        mocks[lab] = (code, path)
    pairs = [tuple(p.split(':')) for p in A.pairs.split(',')]
    ths = [float(x) for x in A.thresholds.split(',')]
    L, th = A.box, A.threads
    C = Ctx(L, A.ng, th)
    xf, xp = read_matter(step)
    MS = {'F': C.F.sample(xf, th), 'P': C.F.sample(xp, th)}
    res = dict(snap=A.snap, step=step, z=zz, a=a, aH=aH, omega_m=om, box=L, ng=A.ng, npart=len(xf),
               k=C.F.S.k, nmodes=C.F.S.nmodes, shape=C.F.S.shape, R_EDGES=R_EDGES, RP_EDGES=RP_EDGES, PIMAX=PIMAX,
               S_EDGES=S_EDGES, NMU=NMU, RADII=RADII, NC=NC, SUBBOX=SUBBOX, thresholds=ths,
               mocks={k: dict(code=v[0], path=v[1]) for k, v in mocks.items()}, pairs=pairs,
               bisp=dict(tri=C.B.tri, ntri=C.B.ntri, kc=C.B.kc, nedges=C.B.nedges), stats={}, cross={})
    m = {}
    sp = C.F.spectra({'F': MS['F'], 'P': MS['P']}, ['F', 'P'], {'FP': ('F', 'P')})
    m['PF'], m['PP'], m['FP_raw'] = sp['F:0'], sp['P:0'], sp['FP']
    m['BF'], m['QF'], m['PsF'] = C.B.measure(MS['F'])
    m['BP'], m['QP'], m['PsP'] = C.B.measure(MS['P'])
    tf = gs.tophat_fields(xf, L, A.ng, RADII, NC, th)
    tp = gs.tophat_fields(xp, L, A.ng, RADII, NC, th)
    m['tophat_F'] = {R: gs.field_moments(tf[R], C.cells_oc) for R in RADII}
    m['tophat_P'] = {R: gs.field_moments(tp[R], C.cells_oc) for R in RADII}
    m['tophat_corr'] = {R: gs.corr_rows(tf[R], tp[R], C.cells_oc) for R in RADII}
    del tf, tp
    dL = {'F': {}, 'P': {}}
    m['resp'] = {}
    for ns, M in SUBBOX:
        e = subbox_edges(L, ns)
        PkF, cF, k, nm = gs.subbox_power(xf, L, ns, M, e, th)
        PkP, cP, _, _ = gs.subbox_power(xp, L, ns, M, e, th)
        dL['F'][ns], dL['P'][ns] = cF / cF.mean() - 1, cP / cP.mean() - 1
        RF, s2F = gs.response(PkF, dL['F'][ns], ns)
        RP, s2P = gs.response(PkP, dL['P'][ns], ns)
        m['resp'][ns] = dict(k=k, nmodes=nm, RF=RF, RP=RP, s2F=s2F, s2P=s2P, dL_corr=float(np.corrcoef(cF, cP)[0, 1]),
                             PmeanF=PkF.mean(0), PmeanP=PkP.mean(0))
    del xf, xp
    res['matter'] = m
    log('matter done (%d particles), %.0f s' % (res['npart'], time.time() - t0))
    for t in ths:
        handles = {}
        for lab, (code, path) in mocks.items():
            ts = time.time()
            cat = subset(read_mock(path), t)
            st, hd = catalogue_stats(cat, C, MS[code], dL[code], aH)
            res['stats'].setdefault(lab, {})['%g' % t] = st
            handles[lab] = hd
            log('M_r < %g %s: N %d fsat %.3f, %.0f s (Fourier, pairs, rest: %s)' % (t, lab, st['N'], st['fsat'],
                                                                                  time.time() - ts, st['t_s']))
        for pa, pb in pairs:
            res['cross'].setdefault('%s:%s' % (pa, pb), {})['%g' % t] = cross_stats(handles[pa], handles[pb], C)
        del handles
        tmp = A.out + '.json.tmp'
        with open(tmp, 'w') as f:
            json.dump(lists(res), f)
        os.replace(tmp, A.out + '.json')
    res['t_s'] = round(time.time() - t0, 1)
    with open(A.out + '.json.tmp', 'w') as f:
        json.dump(lists(res), f)
    os.replace(A.out + '.json.tmp', A.out + '.json')
    log('done, %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
