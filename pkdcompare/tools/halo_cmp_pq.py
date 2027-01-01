#!/usr/bin/env python3
"""FastPM halo tables (Parquet, production schema) against pkdgrav3's (Rockstar + consistent-trees + vahc) at
matched initial conditions, output by output.

  halo_cmp_pq.py --pp POSTPROCESS --fpm-pq DIR --pkd-pq DIR --fpm-pkc DIR --pkd-pkc DIR --steps output_steps.txt
                 [--snaps 100,90,70,52,40,30,20] [--ng 512] [--nproc 4] [--workers 8] --out PREFIX
                 (writes PREFIX.json and PREFIX.txt)

Hosts: pid = -1 and Mvir > 0. FastPM's Mvir is the calibrated mass (the calibration's mass map), Mvir_fastpm its
own; c = Rvir / rs (FastPM: rs painted; its own c = Rvir_fastpm / rs_fastpm). Masses in Msun/h, radii kpc/h,
positions Mpc/h (both in the pkdgrav3 frame), velocities peculiar km/s.
1. Mass functions: host counts in 0.1 dex of Mvir (FastPM: calibrated and own) and of M200b.
2. Matching: every pkdgrav3 host with Mvir > 10^10 to the FastPM host, among its 8 nearest, that lies within
   0.5 Rvir (pkdgrav3) and is closest in mass, if the Mvir ratio is within [1/2, 2]; the reverse (FastPM to
   pkdgrav3, within 0.5 Rvir of the FastPM host) gives the matched fraction of FastPM hosts. Per pkdgrav3 mass bin:
   matched fraction, median and 16-84 % half-width of log10 FastPM / pkdgrav3 of Mvir, c, vmax, vrms; Spearman
   correlation at fixed mass of log c (painted and own) and of b1; centre offset / Rvir; rms |v_F - v_P| over
   rms |v_P| (bulk velocities).
3. Clustering (CIC on Ng^3, bins of width k_f to 0.3 h/Mpc, then logarithmic to 1 h/Mpc), per code and Mvir bin:
   halo auto power (Poisson noise (V/N) S(k) removed); cross with the code's own matter field (the 0.8 %
   subsample IDs, the same particles in both codes); cross of the two codes' halos (raw, noise kept: r = 1 for
   identical catalogues); redshift space along z (s = z + v_z / (a H)): monopole (noise removed) and quadrupole
   of the auto power. b(k) = P_hm / P_mm, averaged as sum P_hm / sum P_mm (mode weighted) over k < 0.1 and
   k < 0.2 h/Mpc; the per-halo b1 of the tables (production estimator, k < 0.1) averaged per bin, bootstrap
   error. The same for abundance-matched samples: the N most massive FastPM hosts, N = pkdgrav3's count above
   each threshold.
   Nested hosts: hosts whose centre lies inside Rvir of a more massive host (among the 32 nearest; Rockstar would
   call them subhalos). Per bin: nested fraction, mean b1 of nested, unmatched-pkdgrav3 and unmatched-FastPM hosts,
   and the bias ratio of the hosts that are not nested (k < 0.1, and the b1 means).
   Environment: for matched pairs, the slope of log10 Mvir_F / Mvir_P on the pkdgrav3 b1 and on log10(1 + delta)
   at 4 R200b, and its median in quartiles of each. Unmatched hosts of either code (Mvir > 10^10), by what the
   other code has there, in this order: 'sub' (one of its subhalos within 0.5 Rvir, mass ratio in [1/2, 2]),
   'bigger' / 'smaller' (a host within 0.5 Rvir, more than twice / less than half as massive), 'inside' (the
   centre lies inside Rvir of a more massive host), 'none'; fraction and mean b1 of each class.
4. Secondary bias: per mass bin, mean b1 of the top minus the bottom quartile of c (FastPM painted and own) and
   of tidal anisotropy alpha (R_G = 4 R200b / sqrt 5; ab_tidal.py), 200 bootstrap resamples of the halos; for
   matched pairs (pkdgrav3 mass bin and pkdgrav3 b1) split by either code's c or alpha; and for the pkdgrav3
   hosts without a FastPM counterpart.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import meshpk  # noqa: E402

MB = [(10.5, 11.0), (11.0, 11.5), (11.5, 12.0), (12.0, 12.5), (12.5, 13.0), (13.0, 13.5), (13.5, 14.0), (14.0, 15.0)]
ABB = [(10.5, 11.0), (11.0, 11.5), (11.5, 12.0), (12.0, 13.0), (13.0, 14.0)]
TH = [10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5]
HMF_EDGES = np.round(np.arange(9.5, 15.61, 0.1), 2)
LAM = ['lam%d_R4R200b' % i for i in (1, 2, 3)]
NBOOT = 200
A = None


def read_tab(d, snap, fastpm):
    import pyarrow.parquet as pq
    p = lambda t: os.path.join(d, 'out_%d_%s.parquet' % (snap, t))  # noqa: E731
    want = ['id', 'pid', 'Mvir', 'Rvir', 'rs', 'vrms', 'x', 'y', 'z', 'vx', 'vy', 'vz', 'M200b', 'b1']
    if fastpm:
        want += ['Mvir_fastpm', 'Rvir_fastpm', 'rs_fastpm']
    own = fastpm and 'vrms_fastpm' in pq.read_schema(p('basic')).names
    if own:               # converter 1.2: FastPM's own vrms, vmax, SO masses in <name>_fastpm; M200b painted
        want = [c for c in want if c != 'vrms'] + ['vrms_fastpm', 'M200b_fastpm']
    b = pq.read_table(p('basic'), columns=want)
    T = {c: b.column(c).to_numpy() for c in want}
    if own:
        T['vrms'] = T['vrms_fastpm']
    nrow = b.num_rows
    del b
    ecol = 'vmax_fastpm' if own else 'vmax'
    e = pq.read_table(p('extended'), columns=[ecol])
    if e.num_rows != nrow:
        raise RuntimeError('%s: %d rows, basic %d' % (p('extended'), e.num_rows, nrow))
    T['vmax'] = e.column(ecol).to_numpy()
    v = pq.read_table(p('vahc'), columns=['haloID'] + LAM)
    if v.num_rows != nrow or not np.array_equal(v.column('haloID').to_numpy(), T['id']):
        raise RuntimeError('%s: rows are not those of basic' % p('vahc'))
    for c in LAM:
        T[c] = v.column(c).to_numpy()
    if fastpm and A.fmass:
        # another FastPM host mass (e.g. cam_mass.py --save-mass): Mvir replaced row by row, Rvir scaled with it;
        # concentrations keep the tables' rs (c follows Rvir)
        m = np.load(os.path.join(A.fmass, 'out_%d_Mcam.npy' % snap)).astype(np.float64)
        if len(m) != nrow:
            raise RuntimeError('--fmass out_%d: %d rows, basic %d' % (snap, len(m), nrow))
        old = T['Mvir'].astype(np.float64)
        ok = old > 0
        T['Rvir'] = np.where(ok, T['Rvir'] * np.cbrt(np.where(ok, m / np.where(ok, old, 1), 1)), T['Rvir'])
        T['Mvir'] = np.where(ok, m, T['Mvir'])
        hp = os.path.join(A.fmass, 'out_%d_host.npy' % snap)
        if os.path.exists(hp):                     # hosts of another host rule (cam_mass.py --host-rule)
            h = np.load(hp)
            if len(h) != nrow:
                raise RuntimeError('%s: %d rows, basic %d' % (hp, len(h), nrow))
            T['pid'] = np.where(h, -1, np.where(T['pid'] == -1, -2, T['pid']))   # -2: a host made a subhalo
    sub = (T['pid'] != -1) & (T['Mvir'] > 0)
    S = dict(pos=np.stack([T['x'][sub], T['y'][sub], T['z'][sub]], 1).astype(np.float64),
             Mvir=T['Mvir'][sub].astype(np.float64), Rvir=T['Rvir'][sub].astype(np.float64))
    sel = (T['pid'] == -1) & (T['Mvir'] > 0)
    H = {c: np.asarray(T[c][sel], np.float64 if c not in ('id', 'pid') else T[c].dtype) for c in T}
    l1, l2, l3 = (H[c] for c in LAM)
    dl = l1 + l2 + l3
    q = np.sqrt(0.5 * ((l1 - l2) ** 2 + (l2 - l3) ** 2 + (l3 - l1) ** 2))
    with np.errstate(invalid='ignore', divide='ignore'):
        H['alpha'] = np.where(1 + dl > 0, q / np.maximum(1 + dl, 1e-30), np.nan)
        H['lm'] = np.log10(H['Mvir'])
        H['c'] = np.where(H['rs'] > 0, H['Rvir'] / H['rs'], np.nan)
        if fastpm:
            H['c_own'] = np.where(H['rs_fastpm'] > 0, H['Rvir_fastpm'] / H['rs_fastpm'], np.nan)
    H['pos'] = np.stack([H['x'], H['y'], H['z']], 1)
    H['d4'] = dl
    H['sub'] = S
    return H, nrow


def best_match(qpos, qm, qr_kpc, tpos, tm, L, k=8, rfac=0.5):
    """for every query halo, the target among its k nearest that lies within rfac R (query, kpc/h) and is closest
    in mass, kept if the mass ratio is within [1/2, 2]; returns (query index, target index, distance)"""
    from scipy.spatial import cKDTree
    tree = cKDTree(np.mod(tpos, L), boxsize=L)
    d, j = tree.query(np.mod(qpos, L), k=k, workers=-1)
    n = len(tm)
    valid = (j < n) & (d < rfac * qr_kpc[:, None] / 1e3)
    jj = np.where(valid, j, 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        lr = np.where(valid, np.abs(np.log10(tm[jj] / qm[:, None])), np.inf)
    b = np.argmin(lr, axis=1)
    r = np.arange(len(qm))
    ok = lr[r, b] < np.log10(2.0)
    return r[ok], jj[r, b][ok], d[r, b][ok]


def nested(H, L, lmin=10.3, k=33):
    """hosts (lm >= lmin) whose centre lies inside Rvir of a more massive host among their k - 1 nearest"""
    from scipy.spatial import cKDTree
    out = np.zeros(len(H['lm']), bool)
    i = np.where(H['lm'] >= lmin)[0]
    if len(i) < 2:
        return out
    pos = np.mod(H['pos'][i], L)
    d, j = cKDTree(pos, boxsize=L).query(pos, k=min(k, len(i)), workers=-1)
    m = H['Mvir'][i]
    r = H['Rvir'][i] / 1e3
    out[i] = np.any((m[j] > m[:, None]) & (d < r[j]), axis=1)
    return out


CLASSES = ('sub', 'bigger', 'smaller', 'inside', 'none')


def classify(Q, iq, T, L):
    """class of each unmatched query host Q[iq] by what catalogue T has there (see the module notes)"""
    from scipy.spatial import cKDTree
    n = len(iq)
    cls = np.full(n, 4, np.int8)
    if n == 0:
        return cls
    qp, qm, qr = np.mod(Q['pos'][iq], L), Q['Mvir'][iq], Q['Rvir'][iq] / 1e3
    # inside Rvir of a more massive host (massive hosts only: their centres may be far from the query)
    big = np.where(T['Mvir'] > 10 ** 11.5)[0]
    if len(big) > 8:
        d, j = cKDTree(np.mod(T['pos'][big], L), boxsize=L).query(qp, k=8, workers=-1)
        jb = big[j]
        ins = np.any((d < T['Rvir'][jb] / 1e3) & (T['Mvir'][jb] > qm[:, None]), axis=1)
        cls[ins] = 3
    # hosts within 0.5 Rvir: much smaller / much bigger
    d, j = cKDTree(np.mod(T['pos'], L), boxsize=L).query(qp, k=16, workers=-1)
    near = d < 0.5 * qr[:, None]
    rr = T['Mvir'][j] / qm[:, None]
    cls[np.any(near & (rr < 0.5), axis=1)] = 2
    cls[np.any(near & (rr > 2.0), axis=1)] = 1
    S = T['sub']
    if len(S['Mvir']) > 4:
        d, j = cKDTree(np.mod(S['pos'], L), boxsize=L).query(qp, k=4, workers=-1)
        rs = S['Mvir'][j] / qm[:, None]
        cls[np.any((d < 0.5 * qr[:, None]) & (rs > 0.5) & (rs < 2.0), axis=1)] = 0
    return cls


def env_dm(dm, x, nq=4):
    """slope of dm on x and the median of dm in quartiles of x"""
    m = np.isfinite(dm) & np.isfinite(x)
    if m.sum() < 40:
        return None
    dm, x = dm[m], x[m]
    sl = float(np.cov(dm, x)[0, 1] / np.var(x))
    q = np.quantile(x, np.linspace(0, 1, nq + 1))
    med = [float(np.median(dm[(x >= q[i]) & (x <= q[i + 1])])) for i in range(nq)]
    return dict(slope=sl, med=med, xq=[float(v) for v in q])


def qstats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 10:
        return None
    p16, p50, p84 = np.percentile(x, [16, 50, 84])
    return [float(p50), float(0.5 * (p84 - p16)), int(x.size)]


def spearman(a, b):
    from scipy.stats import spearmanr
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 20:
        return None
    return float(spearmanr(a[m], b[m])[0])


def boot_mean(x, rng, nb=NBOOT):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 20:
        return None
    bs = [rng.choice(x, x.size).mean() for _ in range(nb)]
    return [float(x.mean()), float(np.std(bs)), int(x.size)]


def split(lm, prop, b1, bins, rng, nb=NBOOT):
    """per mass bin: mean b1 of the bottom and top quartile of prop, top - bottom with its bootstrap error"""
    rows = []
    for lo, hi in bins:
        m = (lm >= lo) & (lm < hi) & np.isfinite(prop) & np.isfinite(b1)
        if m.sum() < 80:
            rows.append(None)
            continue
        pp, bb = prop[m], b1[m]
        q1, q3 = np.quantile(pp, [0.25, 0.75])
        lo_, hi_ = bb[pp <= q1], bb[pp >= q3]
        bs = [rng.choice(hi_, hi_.size).mean() - rng.choice(lo_, lo_.size).mean() for _ in range(nb)]
        rows.append(dict(n=int(m.sum()), b_all=float(bb.mean()), b_lo=float(lo_.mean()), b_hi=float(hi_.mean()),
                         d=float(hi_.mean() - lo_.mean()), err=float(np.std(bs))))
    return rows


def matter_field(step, L, Ng, workers):
    """CIC delta_k of FastPM's 0.8 % subsample and of the same IDs in pkdgrav3"""
    import glob
    from pk_pkc import read_files
    ff = sorted(glob.glob(os.path.join(A.fpm_pkc, 'snap.%05d.s*.pkc' % step)))
    fp = sorted(glob.glob(os.path.join(A.pkd_pkc, 'snap.%05d.s01.*.pkc' % step)))
    xf, _, idf, hf = read_files(ff)
    xp, _, idp, _ = read_files(fp)
    o = np.argsort(idp)
    j = np.minimum(np.searchsorted(idp[o], idf), len(o) - 1)
    if not np.array_equal(idp[o][j], idf):
        raise RuntimeError('step %d: FastPM IDs missing in pkdgrav3 s01' % step)
    xpm = xp[o[j]]
    del xp, idp, o, j
    mF = meshpk.delta_k(meshpk.cic(xf, L, Ng), workers=workers).astype(np.complex64)
    mP = meshpk.delta_k(meshpk.cic(xpm, L, Ng), workers=workers).astype(np.complex64)
    return mF, mP, len(xf), hf


def kavg(P, nm, k, kmax):
    m = (k < kmax) & (nm > 0)
    return float(np.sum(nm[m] * P[m])), float(np.sum(nm[m]))


def cluster_block(selF, selP, F, K, mF, mP, B, L, aH, workers, rsd=True):
    """spectra of one pair of halo samples (boolean masks of the host tables F, K)"""
    Ng = B.Ng
    nF, nP = int(selF.sum()), int(selP.sum())
    if nF < 50 or nP < 50:
        return None
    pf, pp = F['pos'][selF], K['pos'][selP]
    hF = meshpk.delta_k(meshpk.cic(pf, L, Ng), workers=workers).astype(np.complex64)
    hP = meshpk.delta_k(meshpk.cic(pp, L, Ng), workers=workers).astype(np.complex64)
    pairs = {'FF': (hF, hF), 'PP': (hP, hP), 'FP': (hF, hP), 'Fm': (hF, mF), 'Pm': (hP, mP)}
    if rsd:
        sf, sp = pf.copy(), pp.copy()
        sf[:, 2] += F['vz'][selF] / aH
        sp[:, 2] += K['vz'][selP] / aH
        sF = meshpk.delta_k(meshpk.cic(sf, L, Ng), workers=workers).astype(np.complex64)
        sP = meshpk.delta_k(meshpk.cic(sp, L, Ng), workers=workers).astype(np.complex64)
        pairs.update({'sFF': (sF, sF), 'sPP': (sP, sP)})
    r = B.powers(pairs, ells=(0, 2))
    V = L ** 3
    sh = r['FF']['shape']
    out = dict(nF=nF, nP=nP,
               P_FF=(r['FF']['P0'] - V / nF * sh).tolist(), P_PP=(r['PP']['P0'] - V / nP * sh).tolist(),
               raw_FF=r['FF']['P0'].tolist(), raw_PP=r['PP']['P0'].tolist(), raw_FP=r['FP']['P0'].tolist(),
               P_Fm=r['Fm']['P0'].tolist(), P_Pm=r['Pm']['P0'].tolist())
    if rsd:
        out.update(s0_FF=(r['sFF']['P0'] - V / nF * sh).tolist(), s0_PP=(r['sPP']['P0'] - V / nP * sh).tolist(),
                   s2_FF=r['sFF']['P2'].tolist(), s2_PP=r['sPP']['P2'].tolist())
    return out


def summarize_block(o, mm, k, nm):
    """scalar summaries of a clustering block: bias, auto, cross coefficient, multipole ratios"""
    if o is None:
        return None
    s = {}
    for kmax in (0.1, 0.2):
        hmF, w = kavg(np.asarray(o['P_Fm']), nm, k, kmax)
        hmP, _ = kavg(np.asarray(o['P_Pm']), nm, k, kmax)
        mmF, _ = kavg(np.asarray(mm['FF']), nm, k, kmax)
        mmP, _ = kavg(np.asarray(mm['PP']), nm, k, kmax)
        bF, bP = hmF / mmF, hmP / mmP
        aF, _ = kavg(np.asarray(o['P_FF']), nm, k, kmax)
        aP, _ = kavg(np.asarray(o['P_PP']), nm, k, kmax)
        xr, _ = kavg(np.asarray(o['raw_FP']), nm, k, kmax)
        rF, _ = kavg(np.asarray(o['raw_FF']), nm, k, kmax)
        rP, _ = kavg(np.asarray(o['raw_PP']), nm, k, kmax)
        t = '%g' % kmax
        s['bF_' + t], s['bP_' + t], s['bratio_' + t] = bF, bP, bF / bP
        s['autoratio_' + t] = aF / aP
        s['rFP_' + t] = xr / np.sqrt(rF * rP)
        if 's0_FF' in o:
            a0F, _ = kavg(np.asarray(o['s0_FF']), nm, k, kmax)
            a0P, _ = kavg(np.asarray(o['s0_PP']), nm, k, kmax)
            a2F, _ = kavg(np.asarray(o['s2_FF']), nm, k, kmax)
            a2P, _ = kavg(np.asarray(o['s2_PP']), nm, k, kmax)
            s['s0ratio_' + t], s['s2ratio_' + t] = a0F / a0P, a2F / a2P
            s['beta_F_' + t], s['beta_P_' + t] = a2F / a0F, a2P / a0P
    return s


def one_snap(snap):
    t0 = time.time()
    rng = np.random.default_rng(1000 + snap)
    a = A
    step, zz = a.stepmap[snap]
    F, nrowF = read_tab(a.fpm_pq, snap, True)
    K, nrowK = read_tab(a.pkd_pq, snap, False)
    res = dict(snap=snap, step=step, z=zz, rows_F=nrowF, rows_P=nrowK, hosts_F=len(F['lm']), hosts_P=len(K['lm']))
    # 1. mass functions
    h = lambda x: np.histogram(np.log10(x[x > 0]), HMF_EDGES)[0].tolist()  # noqa: E731
    res['hmf'] = dict(edges=HMF_EDGES.tolist(), F=h(F['Mvir']), F_own=h(F['Mvir_fastpm']), P=h(K['Mvir']),
                      F_M200b=h(F['M200b']), P_M200b=h(K['M200b']))
    # 2. matching
    L = a.box
    q = K['Mvir'] > 1e10
    iq = np.where(q)[0]
    qi, ti, dd = best_match(K['pos'][iq], K['Mvir'][iq], K['Rvir'][iq], F['pos'], F['Mvir'], L)
    iP, iF = iq[qi], ti
    q1, _, _ = best_match(K['pos'][iq], K['Mvir'][iq], K['Rvir'][iq], F['pos'], F['Mvir'], L, rfac=1.0)
    m1 = np.zeros(len(K['lm']), bool)
    m1[iq[q1]] = True
    nestF, nestP = nested(F, L), nested(K, L)
    mp = np.zeros(len(K['lm']), bool)
    mp[iP] = True
    qf = F['Mvir'] > 1e10
    jq = np.where(qf)[0]
    rq, _, _ = best_match(F['pos'][jq], F['Mvir'][jq], F['Rvir'][jq], K['pos'], K['Mvir'], L)
    mf = np.zeros(len(F['lm']), bool)
    mf[jq[rq]] = True
    lmP = K['lm'][iP]
    uP = np.where(~mp & q)[0]
    uF = np.where(~mf & qf)[0]
    cP, cF = classify(K, uP, F, L), classify(F, uF, K, L)
    rows = []
    L10 = lambda x: np.log10(np.where(x > 0, x, np.nan))  # noqa: E731
    for lo, hi in MB:
        sb = (lmP >= lo) & (lmP < hi)
        nall = int(((K['lm'] >= lo) & (K['lm'] < hi)).sum())
        nF_all = int(((F['lm'] >= lo) & (F['lm'] < hi) & qf).sum())
        if nall < 20:
            rows.append(None)
            continue
        a_, b_ = iP[sb], iF[sb]
        dv = F['pos'][b_] - K['pos'][a_]
        dv -= L * np.round(dv / L)
        off = np.sqrt((dv ** 2).sum(1)) * 1e3 / K['Rvir'][a_]
        vF = np.stack([F['vx'][b_], F['vy'][b_], F['vz'][b_]], 1)
        vP = np.stack([K['vx'][a_], K['vy'][a_], K['vz'][a_]], 1)
        rows.append(dict(
            lo=lo, hi=hi, n_P=nall, matched=float(sb.sum() / nall), n_F=nF_all,
            matched_F=float(((F['lm'] >= lo) & (F['lm'] < hi) & mf).sum() / max(nF_all, 1)),
            matched_1R=float((m1 & (K['lm'] >= lo) & (K['lm'] < hi)).sum() / nall),
            nested_F=float((nestF & (F['lm'] >= lo) & (F['lm'] < hi)).sum() / max(int(((F['lm'] >= lo) & (F['lm'] < hi)).sum()), 1)),
            nested_P=float((nestP & (K['lm'] >= lo) & (K['lm'] < hi)).sum() / nall),
            b1_nested_F=boot_mean(F['b1'][nestF & (F['lm'] >= lo) & (F['lm'] < hi)], rng, 50),
            b1_unmatched_P=boot_mean(K['b1'][~mp & (K['lm'] >= lo) & (K['lm'] < hi)], rng, 50),
            b1_unmatched_F=boot_mean(F['b1'][~mf & qf & (F['lm'] >= lo) & (F['lm'] < hi)], rng, 50),
            b1_iso_ratio=float(np.mean(F['b1'][~nestF & (F['lm'] >= lo) & (F['lm'] < hi)]) /
                               np.mean(K['b1'][~nestP & (K['lm'] >= lo) & (K['lm'] < hi)])),
            dup=float(1 - len(np.unique(b_)) / max(len(b_), 1)),
            Mvir=qstats(L10(F['Mvir'][b_] / K['Mvir'][a_])), Mvir_own=qstats(L10(F['Mvir_fastpm'][b_] / K['Mvir'][a_])),
            c=qstats(L10(F['c'][b_] / K['c'][a_])), c_own=qstats(L10(F['c_own'][b_] / K['c'][a_])),
            vmax=qstats(L10(F['vmax'][b_] / K['vmax'][a_])), vrms=qstats(L10(F['vrms'][b_] / K['vrms'][a_])),
            alpha=qstats(L10(F['alpha'][b_] / K['alpha'][a_])), off_Rvir=qstats(off),
            sp_c=spearman(L10(F['c'][b_]), L10(K['c'][a_])), sp_c_own=spearman(L10(F['c_own'][b_]), L10(K['c'][a_])),
            sp_b1=spearman(F['b1'][b_], K['b1'][a_]), sp_alpha=spearman(L10(F['alpha'][b_]), L10(K['alpha'][a_])),
            dm_b1=env_dm(L10(F['Mvir'][b_] / K['Mvir'][a_]), K['b1'][a_]),
            dm_d4=env_dm(L10(F['Mvir'][b_] / K['Mvir'][a_]), L10(1 + K['d4'][a_])),
            cls_P={c: [float(np.mean(cP[(K['lm'][uP] >= lo) & (K['lm'][uP] < hi)] == i))
                       if ((K['lm'][uP] >= lo) & (K['lm'][uP] < hi)).any() else 0.0,
                       boot_mean(K['b1'][uP][((K['lm'][uP] >= lo) & (K['lm'][uP] < hi)) & (cP == i)], rng, 20)]
                   for i, c in enumerate(CLASSES)},
            cls_F={c: [float(np.mean(cF[(F['lm'][uF] >= lo) & (F['lm'][uF] < hi)] == i))
                       if ((F['lm'][uF] >= lo) & (F['lm'][uF] < hi)).any() else 0.0,
                       boot_mean(F['b1'][uF][((F['lm'][uF] >= lo) & (F['lm'][uF] < hi)) & (cF == i)], rng, 20)]
                   for i, c in enumerate(CLASSES)},
            dv_rel=float(np.sqrt(((vF - vP) ** 2).sum(1).mean() / (vP ** 2).sum(1).mean())),
            v_slope=float((vF * vP).sum() / (vP ** 2).sum())))
    res['match'] = rows
    # 4. secondary bias (before the meshes: cheap)
    sec = dict(bins=ABB)
    sec['P_c'] = split(K['lm'], K['c'], K['b1'], ABB, rng)
    sec['F_c'] = split(F['lm'], F['c'], F['b1'], ABB, rng)
    sec['F_c_own'] = split(F['lm'], F['c_own'], F['b1'], ABB, rng)
    sec['P_alpha'] = split(K['lm'], K['alpha'], K['b1'], ABB, rng)
    sec['F_alpha'] = split(F['lm'], F['alpha'], F['b1'], ABB, rng)
    bP = K['b1'][iP]
    sec['pair_P_c'] = split(lmP, K['c'][iP], bP, ABB, rng)
    sec['pair_F_c'] = split(lmP, F['c'][iF], bP, ABB, rng)
    sec['pair_F_c_own'] = split(lmP, F['c_own'][iF], bP, ABB, rng)
    sec['pair_P_alpha'] = split(lmP, K['alpha'][iP], bP, ABB, rng)
    sec['pair_F_alpha'] = split(lmP, F['alpha'][iF], bP, ABB, rng)
    un = ~mp & (K['Mvir'] > 1e10)
    sec['unmatched_P_c'] = split(K['lm'][un], K['c'][un], K['b1'][un], ABB, rng)
    res['secondary'] = sec
    res['b1_bins'] = [dict(lo=lo, hi=hi,
                           F=boot_mean(F['b1'][(F['lm'] >= lo) & (F['lm'] < hi)], rng),
                           P=boot_mean(K['b1'][(K['lm'] >= lo) & (K['lm'] < hi)], rng),
                           pairs_F=boot_mean(F['b1'][iF][(lmP >= lo) & (lmP < hi)], rng),
                           pairs_P=boot_mean(K['b1'][iP][(lmP >= lo) & (lmP < hi)], rng)) for lo, hi in MB]
    # 3. clustering
    Ng = a.ng
    mF, mP, nm_part, hf = matter_field(step, L, Ng, a.workers)
    om, ol = float(hf['omega_m']), float(hf['omega_l'])
    sc = 1.0 / (1.0 + zz)
    aH = sc * 100.0 * np.sqrt(om / sc ** 3 + ol)
    edges = meshpk.edges_lin_log(L, 0.3, 1.0, 6)
    B = meshpk.Binner(L, Ng, edges)
    r = B.powers({'FF': (mF, mF), 'PP': (mP, mP), 'FP': (mF, mP)})
    sh = r['FF']['shape']
    V = L ** 3
    k, nm = r['FF']['k'], r['FF']['nmodes']
    mm = dict(FF=(r['FF']['P0'] - V / nm_part * sh), PP=(r['PP']['P0'] - V / nm_part * sh), FP=r['FP']['P0'])
    res['k'], res['nmodes'] = k.tolist(), nm.tolist()
    res['matter'] = {x: y.tolist() for x, y in mm.items()}
    res['aH'] = aH
    cl = []
    for lo, hi in MB:
        o = cluster_block((F['lm'] >= lo) & (F['lm'] < hi), (K['lm'] >= lo) & (K['lm'] < hi), F, K, mF, mP, B, L,
                          aH, a.workers)
        iso = cluster_block((F['lm'] >= lo) & (F['lm'] < hi) & ~nestF, (K['lm'] >= lo) & (K['lm'] < hi) & ~nestP, F, K,
                            mF, mP, B, L, aH, a.workers, rsd=False)
        cl.append(dict(lo=lo, hi=hi, spec=o, summary=summarize_block(o, mm, k, nm),
                       summary_iso=summarize_block(iso, mm, k, nm)))
    res['clustering'] = cl
    am = []
    oF = np.argsort(-F['Mvir'])
    for t in TH:
        selP = K['lm'] >= t
        n = int(selP.sum())
        selF = np.zeros(len(F['lm']), bool)
        selF[oF[:n]] = True
        thrF = float(F['lm'][oF[n - 1]]) if n > 0 else np.nan
        o = cluster_block(selF, selP, F, K, mF, mP, B, L, aH, a.workers, rsd=False)
        same = cluster_block(F['lm'] >= t, selP, F, K, mF, mP, B, L, aH, a.workers, rsd=False)
        am.append(dict(thr=t, n=n, thr_F=thrF, n_F_same=int((F['lm'] >= t).sum()),
                       summary=summarize_block(o, mm, k, nm), summary_same=summarize_block(same, mm, k, nm)))
    res['abundance'] = am
    res['seconds'] = time.time() - t0
    return res


def fmt(x, f='%6.3f'):
    return (f % x) if x is not None and np.isfinite(x) else ' ' * (len(f % 1.0) - 1) + '-'


def report(res):
    L = []
    for r in res:
        if 'error' in r:
            L.append('output %d: %s' % (r['snap'], r['error']))
            continue
        L.append('\n=== output %d (step %d, z = %.3f): hosts FastPM %d, pkdgrav3 %d  (%.0f s)' % (
            r['snap'], r['step'], r['z'], r['hosts_F'], r['hosts_P'], r['seconds']))
        e = np.asarray(r['hmf']['edges'])
        L.append('mass function, N_F / N_P in 0.5 dex (calibrated Mvir | FastPM own Mvir | M200b):')
        for lo in np.arange(10.0, 15.0, 0.5):
            s = (e[:-1] >= lo - 1e-9) & (e[:-1] < lo + 0.5 - 1e-9)
            nP = np.sum(np.asarray(r['hmf']['P'])[s])
            if nP < 5:
                continue
            nF = np.sum(np.asarray(r['hmf']['F'])[s])
            nO = np.sum(np.asarray(r['hmf']['F_own'])[s])
            m2F, m2P = np.sum(np.asarray(r['hmf']['F_M200b'])[s]), np.sum(np.asarray(r['hmf']['P_M200b'])[s])
            L.append('  %5.1f-%-5.1f  N_P %8d  ratio %.3f +- %.3f | own %.3f | M200b %.3f' % (
                lo, lo + 0.5, nP, nF / nP, np.sqrt(nF) / nP, nO / nP, m2F / max(m2P, 1)))
        L.append('matched pkdgrav3 hosts (per pkdgrav3 Mvir bin): frac, FastPM matched frac, median[half-width] of'
                 ' log10 F/P for Mvir, own Mvir, c, own c, vmax, vrms; Spearman c, own c, b1, alpha; offset/Rvir;'
                 ' |dv|/|v|, v slope')
        for m in r['match']:
            if m is None:
                continue
            g = lambda s: ('%+.3f[%.3f]' % (m[s][0], m[s][1])) if m[s] else '      -      '  # noqa: E731
            L.append('  %4.1f-%-4.1f %7d %.3f %.3f  M %s own %s  c %s own %s  vmax %s vrms %s  sp %s %s %s %s  off %.3f'
                     '  dv %.3f %.3f' % (m['lo'], m['hi'], m['n_P'], m['matched'], m['matched_F'], g('Mvir'),
                                         g('Mvir_own'), g('c'), g('c_own'), g('vmax'), g('vrms'), fmt(m['sp_c'], '%.2f'),
                                         fmt(m['sp_c_own'], '%.2f'), fmt(m['sp_b1'], '%.3f'), fmt(m['sp_alpha'], '%.3f'),
                                         m['off_Rvir'][0] if m['off_Rvir'] else np.nan, m['dv_rel'], m['v_slope']))
        L.append('per pkdgrav3 Mvir bin: matched within 1 Rvir; nested hosts F, P; mean b1 of nested F, unmatched P,'
                 ' unmatched F hosts; b1-mean ratio F/P of hosts not nested')
        for m in r['match']:
            if m is None:
                continue
            g = lambda s: ('%.3f' % m[s][0]) if m[s] else '  -  '  # noqa: E731
            L.append('  %4.1f-%-4.1f  1R %.3f  nested %.4f %.4f  b1 nested_F %s unmatched_P %s unmatched_F %s'
                     '  iso b1 ratio %.3f' % (m['lo'], m['hi'], m['matched_1R'], m['nested_F'], m['nested_P'],
                                              g('b1_nested_F'), g('b1_unmatched_P'), g('b1_unmatched_F'),
                                              m['b1_iso_ratio']))
        L.append('matched pairs: slope of log10 M_F/M_P on pkdgrav3 b1 and on log10(1+delta_4R200b), and its median in'
                 ' their quartiles (low -> high)')
        for m in r['match']:
            if m is None or m['dm_b1'] is None:
                continue
            L.append('  %4.1f-%-4.1f  b1: %+.4f [%s]   delta: %+.4f [%s]' % (
                m['lo'], m['hi'], m['dm_b1']['slope'], ' '.join('%+.3f' % v for v in m['dm_b1']['med']),
                m['dm_d4']['slope'], ' '.join('%+.3f' % v for v in m['dm_d4']['med'])))
        L.append('unmatched hosts by what the other code has there: fraction [mean b1] of ' + ', '.join(CLASSES))
        for m in r['match']:
            if m is None:
                continue
            for side, lab in (('cls_P', 'pkdgrav3'), ('cls_F', 'FastPM  ')):
                L.append('  %4.1f-%-4.1f %s ' % (m['lo'], m['hi'], lab) + '  '.join(
                    '%.3f[%s]' % (m[side][c][0], ('%.2f' % m[side][c][1][0]) if m[side][c][1] else ' -  ')
                    for c in CLASSES))
        L.append('clustering per Mvir bin: n_F n_P | b_F b_P b_F/b_P (k<0.1) | b_F/b_P (k<0.2) | b1 means F/P |'
                 ' P_hh F/P (k<0.2) | r_FP raw (k<0.2) | RSD P0, P2 ratio (k<0.2)')
        for c, bb in zip(r['clustering'], r['b1_bins']):
            s = c['summary']
            if s is None:
                continue
            b1 = (bb['F'][0] / bb['P'][0]) if bb['F'] and bb['P'] else np.nan
            si = c.get('summary_iso')
            L.append('  %4.1f-%-4.1f %7d %7d | %.3f %.3f %.3f | %.3f | %.3f | %.3f | %.4f | %.3f %.3f | not nested %s' % (
                c['lo'], c['hi'], c['spec']['nF'], c['spec']['nP'], s['bF_0.1'], s['bP_0.1'], s['bratio_0.1'],
                s['bratio_0.2'], b1, s['autoratio_0.2'], s['rFP_0.2'], s['s0ratio_0.2'], s['s2ratio_0.2'],
                fmt(si['bratio_0.1'] if si else None)))
        L.append('abundance matched (top N FastPM hosts, N = pkdgrav3 count above thr): thr N thr_F | b_F/b_P k<0.1,'
                 ' k<0.2 | P_hh ratio | r_FP  ||  same mass threshold: N_F/N_P, b_F/b_P k<0.1')
        for m in r['abundance']:
            s, t = m['summary'], m['summary_same']
            if s is None:
                continue
            L.append('  >%4.1f %8d %.3f | %.3f %.3f | %.3f | %.4f || %.3f %s' % (
                m['thr'], m['n'], m['thr_F'], s['bratio_0.1'], s['bratio_0.2'], s['autoratio_0.2'], s['rFP_0.2'],
                m['n_F_same'] / max(m['n'], 1), fmt(t['bratio_0.1'] if t else None)))
        sec = r['secondary']
        L.append('secondary bias: mean b1 top - bottom quartile, per bin ' + ' '.join(
            '[%.1f,%.1f)' % tuple(b) for b in sec['bins']))
        for key, lab in (('P_c', 'pkdgrav3, c'), ('F_c', 'FastPM, painted c'), ('F_c_own', 'FastPM, own c'),
                         ('P_alpha', 'pkdgrav3, alpha'), ('F_alpha', 'FastPM, alpha'),
                         ('pair_P_c', 'pairs: pkdgrav3 c'), ('pair_F_c', 'pairs: FastPM painted c'),
                         ('pair_F_c_own', 'pairs: FastPM own c'), ('pair_P_alpha', 'pairs: pkdgrav3 alpha'),
                         ('pair_F_alpha', 'pairs: FastPM alpha'), ('unmatched_P_c', 'pkdgrav3 unmatched, c')):
            L.append('  %-26s ' % lab + '  '.join(('%+.3f+-%.3f' % (x['d'], x['err'])) if x else '      -      '
                                                   for x in sec[key]))
    return '\n'.join(L)


def main():
    global A
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pp', required=True)
    ap.add_argument('--fpm-pq', required=True)
    ap.add_argument('--pkd-pq', required=True)
    ap.add_argument('--fpm-pkc', required=True)
    ap.add_argument('--pkd-pkc', required=True)
    ap.add_argument('--steps', required=True, help='output_steps.txt of the pkdgrav3 run (output = data line - 1)')
    ap.add_argument('--fmass', help='directory of out_<snap>_Mcam.npy: FastPM Mvir per basic row (cam_mass.py); '
                                    'out_<snap>_host.npy there, if present, gives the hosts')
    ap.add_argument('--snaps', default='100,90,70,52,40,30,20')
    ap.add_argument('--box', type=float, default=200.0)
    ap.add_argument('--ng', type=int, default=512)
    ap.add_argument('--nproc', type=int, default=1)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    A = ap.parse_args()
    sys.path.insert(0, A.pp)
    rows = [l.split() for l in open(A.steps) if l.strip() and not l.startswith('#')]
    A.stepmap = {i: (int(r[0]), float(r[2])) for i, r in enumerate(rows)}
    snaps = [int(s) for s in A.snaps.split(',')]
    if A.nproc > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(A.nproc) as pool:
            res = pool.map(one_snap, snaps, chunksize=1)
    else:
        res = [one_snap(s) for s in snaps]
    with open(A.out + '.json', 'w') as f:
        json.dump(dict(snaps=res, MB=MB, ABB=ABB, TH=TH), f)
    txt = report(res)
    open(A.out + '.txt', 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
