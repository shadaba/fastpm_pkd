"""Concentration painting for FastPM halo catalogues.

FastPM does not resolve the NFW scale radius of its halos (rs is below the force-mesh cell at all masses of the
production spacing), but it does resolve their mass and tidal environment, which carry the concentration-dependent
clustering (notes, Section "What FastPM can and cannot give"). So c_NFW is drawn from P(log c | M, environment),
fitted per output on pkdgrav3 Rockstar hosts (pid = -1, c = rvir / rs) of matched-IC reference runs. The environment
E is the tidal anisotropy log10 alpha and overdensity log10(1 + delta) at 2, 4, 8 R200b and the per-halo bias b1,
from the .vahc of the same output (lam<i>_R<n>R200b eigenvalues of the tidal tensor, b1), so the FastPM halos need
the in-run vahc. Halos without vahc values get the mass-only model. FastPM masses are first mapped to the
pkdgrav3-equivalent mass (per-output abundance-matching map 'mmap').

Two models, set by the calibration (cal['model']):

'ns' (normal-score, i.e. Gaussian-copula, model; the default of cpaint_fit.py):
    z_E     = Phi^-1(mid-rank of each E column among the hosts within +-0.1 dex of M)
    z_c     = beta(M) . (1, z_E) + sqrt(s2(M)) N(0, 1)
    log10 c = Q_M(Phi(z_c)),   Q_M = quantile function of log10 c of the pkdgrav3 hosts at mass M
beta and s2 are tabulated on the 0.25-dex mass centres NS_CEN, smooth in mass (second-difference penalty NS_LAM)
and held constant in sparse mass tails. The dependence on E enters only through ranks at fixed mass, so the
one-point distribution of log c at fixed mass is pkdgrav3's by construction (no mean shift needed), and a
monotone code-to-code bias of an environment variable drops out: FastPM halos are ranked among FastPM hosts
(paint(..., host=...)).

'ols' (calibrations of version <= 2):
    log10 c = w . f + sigma(M) z
with features f = 1, m, m^2, E and m x E, m = log10(Mvir / 1e11 Msun/h); z Gaussian or from the empirical residual
quantiles; a per-mass-bin mean shift from FastPM twins. Features are clipped to the training range.

The calibration depends on the vahc grid spacing (L / pp_grid) through the smoothed fields: use a calibration made
with the same spacing as the target run (stored in its metadata).
"""
import json
import os
import re
import numpy as np

ENV = ['a2', 'a4', 'a8', 'd2', 'd4', 'd8', 'b1']
FULL = ['m', 'm2'] + ENV + ['m*' + e for e in ENV]
MONLY = ['m', 'm2']
MEDGES = np.arange(9.5, 15.01, 0.25)       # log10 Mvir bins of the residual scatter
MIN_FIT = 1000                               # hosts needed to fit an output; else the nearest fitted one
VERSION = 2
MKNOTS = np.arange(9.5, 15.001, 0.1)         # log10 Mvir knots of the FastPM -> pkdgrav3 mass map
UQ = np.array([0.001, 0.003, 0.01, 0.02, 0.05] + list(np.arange(0.1, 0.91, 0.05)) + [0.95, 0.98, 0.99, 0.997, 0.999])
RRANGES = (11.0, 12.0)                       # log10 Mvir limits of the ranges with their own residual quantiles
NSCALE = np.log([2.0, 4.0, 6.0, 8.0])        # n R200b scales of the vahc used for the radius correction
VAHC_COLS = ['lam%d_R%dR200b' % (i, n) for n in (2, 4, 6, 8) for i in (1, 2, 3)]


def log10p(x):
    return np.log10(np.maximum(np.asarray(x, float), 1e-30))


def _parquet_paths(d, snap):
    for base in (os.path.join(d, 'parquet'), d):
        b, v = (os.path.join(base, 'out_%d_%s.parquet' % (snap, t)) for t in ('basic', 'vahc'))
        if os.path.exists(b) and os.path.exists(v):
            return b, v
    return None


def has_hosts(d, snap):
    """a pkdgrav3 halo directory has the host catalogue and vahc of this output (read_hosts formats)"""
    return _parquet_paths(d, snap) is not None or all(
        os.path.exists(os.path.join(d, 'out_%d.%s' % (snap, t))) for t in ('trees', 'vahc'))


def read_hosts(d, snap, names=None, mmin=0.0, pos=False):
    """Rockstar hosts (pid = -1, rs > 0, Mvir > mmin) of a pkdgrav3 halo directory with their vahc values, row
    aligned: (k, v) DataFrames, k: ID, mvir, rvir, rs (+ x, y, z with pos); v: lam<i>_R<n>R200b, b1 (as .vahc).
    Formats:
      - sahyadri production archive: <d>/parquet/out_<snap>_{basic,vahc}.parquet (or in <d>), the Parquet copy of
        the FITS tables of compress_halo_outputs.py; b1 is in basic; rows of basic and vahc are the same halos
        (checked: id == haloID);
      - pipeline outputs: <d>/out_<snap>.trees (consistent-trees ASCII; names = rockstar_names(pp)) and
        <d>/out_<snap>.vahc (halo_table_io; the sahyadri post-process directory must be on sys.path)."""
    import pandas as pd
    pqp = _parquet_paths(d, snap)
    if pqp is not None:
        import pyarrow.parquet as pq
        b = pq.read_table(pqp[0], columns=['id', 'pid', 'Mvir', 'Rvir', 'rs', 'b1'] + (['x', 'y', 'z'] if pos else []))
        col = lambda t, c: t.column(c).to_numpy()  # noqa: E731
        mv, rs = col(b, 'Mvir').astype(np.float64), col(b, 'rs').astype(np.float64)
        sel = (col(b, 'pid') == -1) & (rs > 0) & (mv > mmin)
        k = pd.DataFrame({'ID': col(b, 'id')[sel], 'mvir': mv[sel], 'rvir': col(b, 'Rvir')[sel].astype(np.float64),
                          'rs': rs[sel]})
        for c in ('xyz' if pos else ''):
            k[c] = col(b, c)[sel]
        b1 = col(b, 'b1')[sel].astype(np.float64)
        nrow = b.num_rows
        del b
        t = pq.read_table(pqp[1], columns=['haloID'] + VAHC_COLS)
        if t.num_rows != nrow or not np.array_equal(col(t, 'haloID')[sel], k['ID'].values):
            raise RuntimeError('%s: rows of basic and vahc are not the same halos' % pqp[1])
        v = pd.DataFrame({c: col(t, c)[sel].astype(np.float64) for c in VAHC_COLS})
        v['b1'] = b1
        return k, v
    import halo_table_io as hti
    k = pd.read_csv(os.path.join(d, 'out_%d.trees' % snap), sep=r'\s+', comment='#', header=None, names=names,
                    usecols=['ID', 'pid', 'mvir', 'rvir', 'rs'] + (['x', 'y', 'z'] if pos else []), engine='c')
    k = k[(k['pid'] == -1) & (k['rs'] > 0) & (k['mvir'] > mmin)].drop(columns='pid').reset_index(drop=True)
    v = pd.DataFrame(hti.read_records(os.path.join(d, 'out_%d.vahc' % snap))).set_index('haloID')
    return k, v.reindex(k['ID'].values).reset_index(drop=True)


def tidal(v, n):
    l1, l2, l3 = (np.asarray(v['lam%d_R%dR200b' % (i, n)], float) for i in (1, 2, 3))
    d = l1 + l2 + l3
    q = np.sqrt(0.5 * ((l1 - l2)**2 + (l2 - l3)**2 + (l3 - l1)**2))
    al = np.where(1 + d > 0, q / np.maximum(1 + d, 1e-30), np.nan)
    return al, d


def tidal_at(v, n, dm):
    """alpha, delta at n R200b' where R200b' = R200b 10^(dm/3) (mass corrected by dm dex): each eigenvalue
    interpolated in log n between the stored 2, 4, 6, 8 R200b scales (linear extrapolation by at most half a step)"""
    t = np.log(n) + np.log(10.0) * np.asarray(dm, float) / 3
    j = np.clip(np.searchsorted(NSCALE, t) - 1, 0, len(NSCALE) - 2)
    w = np.clip((t - NSCALE[j]) / (NSCALE[j + 1] - NSCALE[j]), -0.5, 1.5)
    lam = []
    for i in (1, 2, 3):
        a = np.stack([np.asarray(v['lam%d_R%dR200b' % (i, k)], float) for k in (2, 4, 6, 8)])
        r = np.arange(a.shape[1])
        lam.append(a[j, r] + w * (a[j + 1, r] - a[j, r]))
    l1, l2, l3 = lam
    d = l1 + l2 + l3
    q = np.sqrt(0.5 * ((l1 - l2)**2 + (l2 - l3)**2 + (l3 - l1)**2))
    al = np.where(1 + d > 0, q / np.maximum(1 + d, 1e-30), np.nan)
    return al, d


def features(mvir, vahc, dm=None):
    """dict of feature arrays; vahc: structured array / DataFrame aligned with mvir (rows may be nan).
    dm (dex, per halo): mvir is already the mapped mass and the n R200b environment is taken at the radius of
    that mass (tidal_at); None: environment as stored"""
    f = {'m': log10p(mvir) - 11}
    f['m2'] = f['m']**2
    for n in (2, 4, 8):
        al, dl = tidal(vahc, n) if dm is None else tidal_at(vahc, n, dm)
        f['a%d' % n] = np.where(np.isfinite(al) & (al > 0), np.log10(np.maximum(al, 1e-30)), np.nan)
        f['d%d' % n] = np.where(np.isfinite(dl), np.log10(np.maximum(1 + dl, 1e-3)), np.nan)
    f['b1'] = np.asarray(vahc['b1'], float)
    return f


def design(f, cols, lo=None, hi=None):
    base = {}
    for c in cols:
        for u in c.split('*'):
            if u not in base:
                x = np.asarray(f[u], float)
                if lo is not None and u in lo:
                    x = np.clip(x, lo[u], hi[u])
                base[u] = x
    X = [np.ones(len(base[cols[0].split('*')[0]]))]
    for c in cols:
        if '*' in c:
            u, v = c.split('*')
            X.append(base[u] * base[v])
        elif c == 'm2':
            X.append(base['m']**2)
        else:
            X.append(base[c])
    return np.column_stack(X)


def fit_output(f, logc, mvir):
    """least squares for the full and mass-only models; scatter per MEDGES bin (empty bins: nearest filled)"""
    ok = np.all([np.isfinite(f[u]) for u in ['m'] + ENV], axis=0) & np.isfinite(logc)
    lo = {u: float(np.percentile(f[u][ok], 0.5)) for u in ['m'] + ENV}
    hi = {u: float(np.percentile(f[u][ok], 99.5)) for u in ['m'] + ENV}
    lo['m'], hi['m'] = float(f['m'][ok].min()), float(f['m'][ok].max())
    out = {'n': int(ok.sum()), 'lo': lo, 'hi': hi}
    lm = log10p(mvir)[ok]
    for name, cols in (('full', FULL), ('monly', MONLY)):
        X = design({k: v[ok] for k, v in f.items()}, cols, lo, hi)
        w = np.linalg.lstsq(X, logc[ok], rcond=None)[0]
        r = logc[ok] - X @ w
        sg = np.full(len(MEDGES) - 1, np.nan)
        for i in range(len(MEDGES) - 1):
            b = (lm >= MEDGES[i]) & (lm < MEDGES[i + 1])
            if b.sum() >= 50:
                sg[i] = np.sqrt(np.mean(r[b]**2))
        good = np.where(np.isfinite(sg))[0]
        for i in range(len(sg)):
            if not np.isfinite(sg[i]):
                sg[i] = sg[good[np.argmin(np.abs(good - i))]]
        out[name] = {'cols': cols, 'w': [float(v) for v in w], 'sigma': [float(v) for v in sg],
                     'rms': float(np.sqrt(np.mean(r**2)))}
        if name == 'full':          # shape of the residual: quantiles of r / sigma per mass range
            ib = np.clip(np.searchsorted(MEDGES, lm) - 1, 0, len(MEDGES) - 2)
            t = r / sg[ib]
            zq = []
            for rlo, rhi in zip((-np.inf,) + RRANGES, RRANGES + (np.inf,)):
                b = (lm >= rlo) & (lm < rhi)
                zq.append([float(v) for v in np.quantile(t[b] if b.sum() >= 300 else t, UQ)])
            out[name]['zq'] = zq
    return out


def mass_map_am(m_otf, m_pkd, nmin=20):
    """abundance matching of host Mvir per output, pooled over boxes (lists, one array per box of each code):
    dm(knot) = log10 M_pkd - log10 M_otf at equal cumulative count n(> M); knots with fewer than nmin halos above
    keep the last reliable value; returns dm on MKNOTS"""
    lo = np.sort(np.concatenate([log10p(x) for x in m_otf]))[::-1]
    lk = np.sort(np.concatenate([log10p(x) for x in m_pkd]))[::-1]
    dm = np.full(len(MKNOTS), np.nan)
    for i, mk in enumerate(MKNOTS):
        n = np.searchsorted(-lo, -mk)          # FastPM hosts with log M >= mk
        if n < nmin or n > len(lk):
            continue
        dm[i] = 0.5 * (lk[n - 1] + lk[min(n, len(lk) - 1)]) - mk
    return _fill(dm)


def mass_map_pairs(m_otf, m_pkd, nmin=30):
    """median log10(M_pkd / M_otf) of matched pairs per FastPM-mass knot (+-0.05 dex); returns dm on MKNOTS"""
    lo, lk = log10p(m_otf), log10p(m_pkd)
    dm = np.full(len(MKNOTS), np.nan)
    for i, mk in enumerate(MKNOTS):
        b = np.abs(lo - mk) < 0.05
        if b.sum() >= nmin:
            dm[i] = np.median(lk[b] - lo[b])
    return _fill(dm)


def _fill(dm):
    good = np.where(np.isfinite(dm))[0]
    if good.size == 0:
        return [0.0] * len(dm)
    sm = dm.copy()
    for i in good:                              # 3-knot running median against noise
        w = [j for j in (i - 1, i, i + 1) if 0 <= j < len(dm) and np.isfinite(dm[j])]
        sm[i] = np.median(dm[w])
    for i in range(len(dm)):
        if not np.isfinite(dm[i]):
            sm[i] = sm[good[np.argmin(np.abs(good - i))]]
    return [float(v) for v in sm]


def match(o_pos, o_m, o_r, k_pos, k_m, L, ratio=4.0):
    """FastPM host -> nearest pkdgrav3 host within 0.5 Rvir (FastPM, kpc/h) with mass ratio in [1/ratio, ratio];
    returns indices (FastPM, pkd)"""
    from scipy.spatial import cKDTree
    dd, j = cKDTree(np.asarray(k_pos, float) % L, boxsize=L).query(np.asarray(o_pos, float) % L)
    r = np.asarray(k_m, float)[j] / np.asarray(o_m, float)
    m = (dd < 0.5 * np.asarray(o_r, float) / 1000) & (r > 1 / ratio) & (r < ratio)
    return np.where(m)[0], j[m]


def map_mass(e, mvir):
    """mapped mass and dm (dex) from the output's mass map; identity if the calibration has none"""
    lm = log10p(mvir)
    if 'mmap' not in e:
        return np.asarray(mvir, float), np.zeros(len(lm))
    dm = np.interp(lm, MKNOTS, np.asarray(e['mmap']['dm']))
    return 10**(lm + dm), dm


def hosts(o, L):
    """Rockstar host rule: pid = -1 if the catalogue has pid (halo_otf), else centre outside Rvir of every more
    massive halo among the 33 nearest"""
    if 'pid' in o.dtype.names:
        return np.asarray(o['pid']) < 0
    from scipy.spatial import cKDTree
    mo = np.asarray(o['Mvir'], float)
    pos = np.stack([o['x'], o['y'], o['z']], 1).astype(float) % L
    dn, jn = cKDTree(pos, boxsize=L).query(pos, k=min(33, len(mo)))
    rn = np.asarray(o['Rvir'], float)[jn] / 1000
    return ~np.any((mo[jn] > mo[:, None]) & (dn < rn), axis=1)


def host_parents(x, m, r, L, workers=8, chunk=1 << 20):
    """Rockstar's host rule as halo_otf.c applies it in the run: a halo whose centre lies inside r of a more massive
    halo (m; equal mass: the lower row is the bigger) is a subhalo. Returns the rows of the least (pid) and of the most
    (upid) massive such halo, -1 for hosts; among parents of equal mass pid takes the higher row, upid the lower.
    x (n, 3) Mpc/h (any frame, periodic box L), r Mpc/h (halos with r <= 0 hold nothing)."""
    import itertools
    from scipy.spatial import cKDTree
    n = len(m)
    m = np.asarray(m, np.float64)
    r = np.asarray(r, np.float64)
    xx = np.mod(np.asarray(x, np.float64), L)
    xx[xx >= L] = 0.0
    pid, upid = np.full(n, -1, np.int64), np.full(n, -1, np.int64)
    pm, um = np.full(n, np.inf), np.full(n, -np.inf)
    if n == 0:
        return pid, upid
    t = cKDTree(xx, boxsize=L)
    par = np.where(r > 0)[0]
    for s in range(0, len(par), chunk):
        P = par[s:s + chunk]
        lst = t.query_ball_point(xx[P], r[P], workers=workers, return_sorted=False)
        cnt = np.fromiter((len(a) for a in lst), np.int64, len(lst))
        C = np.fromiter(itertools.chain.from_iterable(lst), np.int64, int(cnt.sum()))
        Q = np.repeat(P, cnt)
        del lst, cnt
        ok = (m[Q] > m[C]) | ((m[Q] == m[C]) & (Q < C))
        Q, C = Q[ok], C[ok]
        d = xx[C] - xx[Q]
        d -= L * np.round(d / L)
        ok = np.einsum('ij,ij->i', d, d) < r[Q] ** 2          # strictly inside, as in halo_otf.c
        Q, C = Q[ok], C[ok]
        if len(C) == 0:
            continue
        o = np.lexsort((-Q, m[Q], C))                           # least massive first; ties: higher row
        f = o[np.r_[True, C[o][1:] != C[o][:-1]]]
        c, q = C[f], Q[f]
        w = (m[q] < pm[c]) | ((m[q] == pm[c]) & (q > pid[c]))
        pm[c[w]], pid[c[w]] = m[q[w]], q[w]
        o = np.lexsort((Q, -m[Q], C))                           # most massive first; ties: lower row
        f = o[np.r_[True, C[o][1:] != C[o][:-1]]]
        c, q = C[f], Q[f]
        w = (m[q] > um[c]) | ((m[q] == um[c]) & ((q < upid[c]) | (upid[c] < 0)))
        um[c[w]], upid[c[w]] = m[q[w]], q[w]
    return pid, upid


def cal_mass_radius(e, mvir, rvir_kpc):
    """calibrated Mvir (the output's mass map, rounded to float32 as stored in the tables) and Rvir in Mpc/h
    (Rvir (M / Mvir)^(1/3)) of FastPM halos with their own Mvir and Rvir (kpc/h)"""
    mf = np.asarray(mvir, np.float64)
    mv = map_mass(e, mf)[0]
    mc = np.where(mf > 0, mv, 0.0).astype(np.float32).astype(np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        rc = np.where(mf > 0, np.asarray(rvir_kpc, np.float64) * np.cbrt(mc / np.where(mf > 0, mf, 1.0)), 0.0)
    return mc, rc / 1000.0


def mass_shift(logc_pkd, m_pkd, mu_otf, m_otf, nmin=20):
    """per MEDGES bin: mean log c of pkdgrav3 hosts - mean model log c of FastPM hosts (the model applied to
    FastPM's M and environment); bins with fewer than nmin of either: the nearest filled bin, 0 if none"""
    lk, lo = log10p(m_pkd), log10p(m_otf)
    sh = np.full(len(MEDGES) - 1, np.nan)
    for i in range(len(MEDGES) - 1):
        a = (lk >= MEDGES[i]) & (lk < MEDGES[i + 1]) & np.isfinite(logc_pkd)
        b = (lo >= MEDGES[i]) & (lo < MEDGES[i + 1]) & np.isfinite(mu_otf)
        if a.sum() >= nmin and b.sum() >= nmin:
            sh[i] = logc_pkd[a].mean() - mu_otf[b].mean()
    good = np.where(np.isfinite(sh))[0]
    if good.size == 0:
        return [0.0] * len(sh)
    for i in range(len(sh)):
        if not np.isfinite(sh[i]):
            sh[i] = sh[good[np.argmin(np.abs(good - i))]]
    return [float(v) for v in sh]


# ---------------------------------------------------------------------------------------------------------------
# Normal-score (Gaussian copula) model, per mass bin.
#
# The quartile split of b1 by c is a rank statistic of c at fixed mass, and the one-point distribution of c is a
# marginal: the two separate. Ranks: every variable x (log c and each ENV variable) becomes its normal score
# z = Phi^-1(P(X < x | M)), the mid-rank among hosts within +-NS_H dex in mass. In each 0.25-dex mass bin (merged
# with neighbours until NS_NREG hosts) z_c is regressed on the z_ENV: z_c = beta . (1, z_ENV) + s N(0, 1)
# (with het=True, log s^2 linear in z_ENV). Marginal: painted z_c -> u = Phi(z_c) -> log c from the conditional
# quantiles of log c given M of pkdgrav3 hosts (table on the bin centres at levels UQB, interpolated in M and u).
# On application the ENV normal scores of a halo are its ranks among the hosts of the target catalogue at its
# (mapped) mass, so a monotone bias of an ENV variable between codes drops out, and the painted log c has the
# pkdgrav3 marginal at every mass by construction (no shift needed).
# ---------------------------------------------------------------------------------------------------------------
NS_H = 0.1            # half width (dex) of the mass window of the conditional ranks
NS_KMIN = 50          # the window is widened to hold at least this many hosts
NS_FINE = 0.02        # windows are evaluated on fine mass bins of this width
NS_NREG = 1500        # hosts in a regression window (0.25-dex bins merged until reached)
NS_NQ = 300           # hosts in a quantile window
NS_LAM = 300.0        # second-difference penalty across mass bins of the varying-coefficient fit (method='vc')
NS_KNOTS = (-1.0, 0.0, 1.0)  # hinge knots of the additive basis in each normal score (basis='hinge')
UQB = np.array([0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075] + list(np.arange(0.1, 0.91, 0.05)) +
               [0.925, 0.95, 0.965, 0.98, 0.99, 0.995, 0.9975, 0.999, 0.9995])
NS_CEN = 0.5 * (MEDGES[1:] + MEDGES[:-1])


def ndtr(z):
    """standard normal CDF, numpy only (erfc of Numerical Recipes, fractional error < 1.2e-7)"""
    x = -np.asarray(z, float) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.5 * np.abs(x))
    y = t * np.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (
        -0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    return 0.5 * np.where(x >= 0, y, 2.0 - y)


def ndtri(p):
    """inverse standard normal CDF, numpy only (Acklam's rational approximation, relative error < 1.2e-9)"""
    p = np.clip(np.asarray(p, float), 1e-300, 1 - 1e-16)
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    plo = 0.02425
    z = np.empty_like(p)
    lo, hi = p < plo, p > 1 - plo
    mid = ~(lo | hi)
    q = np.sqrt(-2 * np.log(p[lo]))
    z[lo] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = np.sqrt(-2 * np.log(1 - p[hi]))
    z[hi] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p[mid] - 0.5
    r = q * q
    z[mid] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    return z


def cond_u(lm, x, lm_ref, x_ref, h=NS_H, kmin=NS_KMIN):
    """P(X < x | M) of every (lm, x) from the reference hosts (lm_ref, x_ref): mid-rank of x among the reference
    values within +-h dex of mass (widened to >= kmin values), evaluated on NS_FINE mass bins; nan if x is nan"""
    lm, x = np.asarray(lm, float), np.asarray(x, float)
    lm_ref, x_ref = np.asarray(lm_ref, float), np.asarray(x_ref, float)
    u = np.full(len(lm), np.nan)
    okr = np.isfinite(lm_ref) & np.isfinite(x_ref)
    o = np.argsort(lm_ref[okr], kind='stable')
    ms, xs = lm_ref[okr][o], x_ref[okr][o]
    ok = np.isfinite(lm) & np.isfinite(x)
    if len(ms) == 0 or not ok.any():
        return u
    idx = np.where(ok)[0]
    fb = np.floor(lm[idx] / NS_FINE).astype(np.int64)
    for b in np.unique(fb):
        sel = idx[fb == b]
        mc = (b + 0.5) * NS_FINE
        hh = h
        while True:
            i0, i1 = np.searchsorted(ms, mc - hh), np.searchsorted(ms, mc + hh)
            if i1 - i0 >= kmin or (i0 == 0 and i1 == len(ms)):
                break
            hh *= 1.5
        w = np.sort(xs[i0:i1])
        n = len(w)
        if n == 0:
            continue
        cl, cr = np.searchsorted(w, x[sel], 'left'), np.searchsorted(w, x[sel], 'right')
        u[sel] = np.clip((cl + cr) / (2.0 * n), 0.5 / n, 1 - 0.5 / n)
    return u


def nscores(lm, X, lm_ref=None, X_ref=None):
    """normal scores of the columns of X given mass, ranked against the reference hosts (default: themselves)"""
    X = np.atleast_2d(np.asarray(X, float).T).T
    if lm_ref is None:
        lm_ref, X_ref = lm, X
    X_ref = np.atleast_2d(np.asarray(X_ref, float).T).T
    return np.column_stack([ndtri(cond_u(lm, X[:, j], lm_ref, X_ref[:, j])) for j in range(X.shape[1])])


def _windows(ib, nmin):
    """for every 0.25-dex bin the bin range (b - k, b + k), k smallest with >= nmin hosts; None for empty bins"""
    nb = np.bincount(ib, minlength=len(NS_CEN))
    out = []
    for b in range(len(NS_CEN)):
        if nb[b] == 0:
            out.append(None)
            continue
        k = 0
        while nb[max(0, b - k):b + k + 1].sum() < nmin and (b - k > 0 or b + k < len(NS_CEN) - 1):
            k += 1
        out.append((b - k, b + k))
    return out


def _fill_rows(A):
    """rows of nan (empty bins) take the nearest filled row"""
    A = np.asarray(A, float)
    good = np.where(np.all(np.isfinite(A.reshape(len(A), -1)), axis=1))[0]
    for i in range(len(A)):
        if i not in good:
            A[i] = A[good[np.argmin(np.abs(good - i))]]
    return A


def ns_design(zE, basis='lin'):
    """design matrix of the normal-score regression: 1, z_j, and for basis='hinge' max(z_j - k, 0) per knot k"""
    cols = [np.ones(len(zE))]
    for j in range(zE.shape[1]):
        cols.append(zE[:, j])
        if basis == 'hinge':
            cols += [np.maximum(zE[:, j] - k, 0.0) for k in NS_KNOTS]
    return np.column_stack(cols)


def _hat(lm):
    """bin-centre index j and weight w: lm lies between NS_CEN[j] and NS_CEN[j+1] (clamped at the ends)"""
    j = np.clip(np.searchsorted(NS_CEN, lm) - 1, 0, len(NS_CEN) - 2)
    w = np.clip((lm - NS_CEN[j]) / (NS_CEN[j + 1] - NS_CEN[j]), 0.0, 1.0)
    return j, w


def _vc_fit(lm, X, y, lam, wt=None):
    """varying-coefficient least squares: y = sum_b hat_b(lm) beta_b . x with beta piecewise linear in log M between
    the bin centres (exactly as applied), penalty lam * |second difference of beta across bins|^2, weights wt.
    Returns beta (one row per bin centre; beyond the well-populated range, hat weight >= NS_KMIN: the nearest
    well-populated row, so sparse tails are held constant, not extrapolated) and the hat weight at every centre."""
    nb, p = len(NS_CEN), X.shape[1]
    j, w = _hat(lm)
    wt = np.ones(len(lm)) if wt is None else np.asarray(wt, float)
    A = np.zeros((nb, p, nb, p))
    rhs = np.zeros((nb, p))
    for b in np.unique(j):
        s = j == b
        Xs, ws, ys = X[s], w[s], y[s]
        a0, a1 = (1 - ws) * wt[s], ws * wt[s]
        A[b, :, b, :] += (Xs * ((1 - ws) * a0)[:, None]).T @ Xs
        A[b, :, b + 1, :] += (Xs * (ws * a0)[:, None]).T @ Xs
        A[b + 1, :, b, :] += (Xs * ((1 - ws) * a1)[:, None]).T @ Xs
        A[b + 1, :, b + 1, :] += (Xs * (ws * a1)[:, None]).T @ Xs
        rhs[b] += Xs.T @ (a0 * ys)
        rhs[b + 1] += Xs.T @ (a1 * ys)
    D2 = np.diff(np.eye(nb), 2, axis=0)
    A = A.reshape(nb * p, nb * p) + lam * np.kron(D2.T @ D2, np.eye(p)) + 1e-8 * np.eye(nb * p)
    beta = np.linalg.solve(A, rhs.reshape(-1)).reshape(nb, p)
    hw = np.bincount(j, weights=1 - w, minlength=nb) + np.bincount(j + 1, weights=w, minlength=nb)
    pop = np.where(hw >= NS_KMIN)[0]
    if len(pop) == 0:
        pop = np.where(hw > 0.5)[0]
    beta[:pop[0]] = beta[pop[0]]
    beta[pop[-1] + 1:] = beta[pop[-1]]
    return beta, hw


def _vc_eval(lm, X, beta):
    j, w = _hat(lm)
    return np.sum(X * ((1 - w)[:, None] * beta[j] + w[:, None] * beta[j + 1]), axis=1)


def _hat_mean(lm, x):
    """hat-weighted mean of x at every bin centre (nan where no data)"""
    j, w = _hat(lm)
    nb = len(NS_CEN)
    hw = np.bincount(j, weights=1 - w, minlength=nb) + np.bincount(j + 1, weights=w, minlength=nb)
    hx = np.bincount(j, weights=(1 - w) * x, minlength=nb) + np.bincount(j + 1, weights=w * x, minlength=nb)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(hw > 0.5, hx / hw, np.nan)


def fit_ns(lm, E, logc, het=False, basis='lin', method='vc', lam=NS_LAM, s2mode='unit', group=None):
    """fit the normal-score model on hosts (lm = log10 Mvir, E = ENV columns, logc); returns a dict of tables.
    method 'vc': coefficients smooth in mass (varying-coefficient fit, _vc_fit); 'win': separate fits in mass windows
    merged to NS_NREG hosts (one-sided at the ends of the mass range).
    s2mode 'unit': residual variance s2 = 1 - <zbar^2 | M>, so the painted normal score of c has unit variance at
    fixed mass, as the normal scores it stands for (a shrunk fit otherwise paints too narrow a distribution and too
    tight a dependence); 'resid': s2 = <(z_c - zbar)^2 | M>. Key '_diag' (both variances per centre) is for logging
    and is not meant to be saved.
    group (one label per host, e.g. the box): normal scores of E and log c are ranks within each group, as paint()
    ranks a catalogue among its own hosts; None: ranks among all hosts. The quantiles of log c are always pooled."""
    lm, E, logc = np.asarray(lm, float), np.asarray(E, float), np.asarray(logc, float)
    ok = np.isfinite(lm) & np.isfinite(logc) & np.all(np.isfinite(E), axis=1)
    lm, E, logc = lm[ok], E[ok], logc[ok]
    if group is None:
        zE = nscores(lm, E)
        zc = nscores(lm, logc)[:, 0]
    else:
        g = np.asarray(group)[ok]
        zE, zc = np.empty(E.shape), np.empty(len(lm))
        for gg in np.unique(g):
            s = g == gg
            zE[s] = nscores(lm[s], E[s])
            zc[s] = nscores(lm[s], logc[s])[:, 0]
    ib = np.clip(np.searchsorted(MEDGES, lm) - 1, 0, len(NS_CEN) - 1)
    D = ns_design(zE, basis)
    XL = np.column_stack([np.ones(len(lm)), zE])
    gam = None
    one = np.ones((len(lm), 1))
    if method == 'vc':
        beta, _ = _vc_fit(lm, D, zc, lam)
        r = zc - _vc_eval(lm, D, beta)
        if het:
            for _ in range(2):
                gam, _ = _vc_fit(lm, XL, np.log(r**2 + 1e-8), lam)
                v = np.exp(np.clip(_vc_eval(lm, XL, gam), -10, 10))
                corr = np.log(_hat_mean(lm, r**2) / _hat_mean(lm, v))
                gam[:, 0] += np.where(np.isfinite(corr), corr, 0.0)
                v = np.exp(np.clip(_vc_eval(lm, XL, gam), -10, 10))
                beta, _ = _vc_fit(lm, D, zc, lam, wt=1 / v)
                r = zc - _vc_eval(lm, D, beta)
        s2r = np.clip(_vc_fit(lm, one, r**2, lam)[0][:, 0], 0.05, 1.0)            # smooth in mass like beta
        vp = _vc_fit(lm, one, (zc - r)**2, lam)[0][:, 0]                            # <zbar^2 | M>
        s2u = np.clip(1.0 - vp, 0.05, 1.0)
        s2 = s2u if s2mode == 'unit' else s2r
    else:
        beta = np.full((len(NS_CEN), D.shape[1]), np.nan)
        gam = np.full((len(NS_CEN), E.shape[1] + 1), np.nan) if het else None
        s2 = np.full(len(NS_CEN), np.nan)
        vp = np.full(len(NS_CEN), np.nan)
        for b, wb in enumerate(_windows(ib, NS_NREG)):
            if wb is None:
                continue
            w = (ib >= wb[0]) & (ib <= wb[1])
            X, Xl = D[w], XL[w]
            co = np.linalg.lstsq(X, zc[w], rcond=None)[0]
            r = zc[w] - X @ co
            if het:                          # log-variance linear in z_ENV, then weighted mean fit, twice
                for _ in range(2):
                    g = np.linalg.lstsq(Xl, np.log(r**2 + 1e-8), rcond=None)[0]
                    v = np.exp(np.clip(Xl @ g, -10, 10))
                    g[0] += np.log(np.mean(r**2) / np.mean(v))
                    v = np.exp(np.clip(Xl @ g, -10, 10))
                    sw = 1 / np.sqrt(v)
                    co = np.linalg.lstsq(X * sw[:, None], zc[w] * sw, rcond=None)[0]
                    r = zc[w] - X @ co
                gam[b] = g
            beta[b] = co
            vp[b] = np.mean((zc[w] - r)**2)
            s2[b] = min(np.mean(r**2), 1.0)
        s2r = s2.copy()
        if s2mode == 'unit':
            s2 = np.clip(1.0 - vp, 0.05, 1.0)
    q = np.full((len(NS_CEN), len(UQB)), np.nan)
    t = np.full(len(NS_CEN), np.nan)
    for b, wb in enumerate(_windows(ib, NS_NQ)):
        if wb is None:
            continue
        w = (ib >= wb[0]) & (ib <= wb[1])
        t[b] = np.polyfit(lm[w] - NS_CEN[b], logc[w], 1)[0] if wb[1] > wb[0] else 0.0
        q[b] = np.quantile(logc[w] - t[b] * (lm[w] - NS_CEN[b]), UQB)
    out = {'beta': _fill_rows(beta).tolist(), 's2': _fill_rows(s2[:, None])[:, 0].tolist(),
           'q': _fill_rows(q).tolist(), 't': _fill_rows(t[:, None])[:, 0].tolist(),
           'n': np.bincount(ib, minlength=len(NS_CEN)).tolist(), 'basis': basis, 'method': method,
           's2mode': s2mode, 'rank': 'pooled' if group is None else 'group',
           '_diag': {'s2resid': _fill_rows(np.asarray(s2r, float)[:, None])[:, 0],
                     'vpred': _fill_rows(np.asarray(vp, float)[:, None])[:, 0]}}
    if method == 'vc':
        out['lam'] = lam
    if het:
        out['gam'] = _fill_rows(gam).tolist()
    return out


def _interp_coef(lm, T):
    T = np.asarray(T, float)
    return np.column_stack([np.interp(lm, NS_CEN, T[:, j]) for j in range(T.shape[1])])


def ns_mean_var(ns, lm, zE):
    """mean and variance of the painted normal score of c; rows with any nan in zE: mass only (0, 1)"""
    zE = np.asarray(zE, float)
    ok = np.all(np.isfinite(zE), axis=1)
    z0 = np.where(np.isfinite(zE), zE, 0.0)
    zbar = np.sum(ns_design(z0, ns.get('basis', 'lin')) * _interp_coef(lm, ns['beta']), axis=1)
    var = np.interp(lm, NS_CEN, np.asarray(ns['s2']))
    if 'gam' in ns:
        XL = np.column_stack([np.ones(len(lm)), z0])
        v = np.exp(np.clip(np.sum(XL * _interp_coef(lm, ns['gam']), axis=1), -10, 10))
        var = np.clip(v, 0.1 * var, 4.0 * var)
    return np.where(ok, zbar, 0.0), np.where(ok, var, 1.0)


def ns_logc(ns, lm, u):
    """log c at level u of the conditional distribution of log c given mass (table interpolated in u and M)"""
    Q, T = np.asarray(ns['q'], float), np.asarray(ns['t'], float)
    lm, u = np.asarray(lm, float), np.asarray(u, float)
    j = np.clip(np.searchsorted(NS_CEN, lm) - 1, 0, len(NS_CEN) - 2)
    w = np.clip((lm - NS_CEN[j]) / (NS_CEN[j + 1] - NS_CEN[j]), 0.0, 1.0)
    k = np.clip(np.searchsorted(UQB, u) - 1, 0, len(UQB) - 2)
    f = np.clip((u - UQB[k]) / (UQB[k + 1] - UQB[k]), 0.0, 1.0)

    def row(jj):
        return Q[jj, k] + f * (Q[jj, k + 1] - Q[jj, k]) + T[jj] * (lm - NS_CEN[jj])
    return (1 - w) * row(j) + w * row(j + 1)


def env_matrix(f):
    return np.column_stack([np.asarray(f[u], float) for u in ENV])


def _round(x):
    if isinstance(x, float):
        return float('%.5g' % x)
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v) for v in x]
    return x


def save(path, cal):
    with open(path, 'w') as fh:
        json.dump(_round(cal), fh, indent=None, separators=(',', ':'))
        fh.write('\n')


def load(path):
    with open(path) as fh:
        return json.load(fh)


def model_for(cal, snap):
    s = str(snap)
    e = cal['outputs'].get(s)
    if e is None:
        raise KeyError('calibration has no output %s' % s)
    if 'use' in e:                     # too few hosts at this output: the nearest fitted output
        e = cal['outputs'][str(e['use'])]
    return e


def _splitmix(x):
    """splitmix64 finalizer (full avalanche): independent uniform bits for every input, also sequential IDs"""
    with np.errstate(over='ignore'):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _uniforms(seed, snap, halo_id):
    """two uniform deviates per halo from (seed, output, haloID): independent of row order and rank count"""
    key = _splitmix(np.array([(seed * 1000003 + snap) & 0xffffffffffffffff], np.uint64))[0]
    h1 = _splitmix(np.asarray(halo_id).astype(np.uint64) ^ key)
    h2 = _splitmix(h1)
    return (((h1 >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53,
            ((h2 >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53)


def _ns_moments(e, mvir, vahc, host):
    """normal-score model at the (mapped) masses: log10 M, mean and variance of the normal score of c, and the rows
    with all ENV values; ENV ranks among the rows that are hosts"""
    lm = log10p(mvir)
    Em = env_matrix(features(mvir, vahc))
    ok = np.all(np.isfinite(Em), axis=1)
    ref = ok if host is None else ok & np.asarray(host, bool)
    zE = nscores(lm, Em, lm[ref], Em[ref])
    zbar, var = ns_mean_var(e['ns'], lm, zE)
    return lm, zbar, var, ok


def paint_draws(cal, snap, mvir, vahc, halo_id, seeds, mapmass=True, host=None, **kw):
    """log10 c painted with every seed of seeds (list of arrays, each equal to log10 of paint(..., seed=s)[0]) and the
    mapped Mvir. Normal-score model: the mass map, the ranks and the conditional moments are computed once; other
    models call paint per seed (kw: its further arguments)."""
    e = model_for(cal, snap)
    if 'ns' not in e:
        P = [paint(cal, snap, mvir, vahc, halo_id, seed=sd, mapmass=mapmass, host=host, **kw) for sd in seeds]
        return [np.log10(p[0]) for p in P], P[0][3]
    mo = np.asarray(mvir, float)
    mv = map_mass(e, mo)[0] if mapmass and 'mmap' in e else mo
    lm, zbar, var, _ = _ns_moments(e, mv, vahc, host)
    out = []
    for sd in seeds:
        u1, u2 = _uniforms(sd, snap, halo_id)
        g = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
        out.append(ns_logc(e['ns'], lm, ndtr(zbar + np.sqrt(var) * g)))
    return out, mv


def paint(cal, snap, mvir, vahc, halo_id, seed=12345, shift=True, mapmass=True, resid=None, host=None):
    """painted c_NFW, mean log c (normal-score model: the conditional median), model used (1 mass + environment,
    0 mass only), mapped Mvir; deterministic for (seed, snap, haloID). mapmass: use the output's FastPM -> pkdgrav3
    mass map (and, for the OLS model with cal['envrad'], take the environment at the mapped radius); resid: 'gauss' or
    'emp' (OLS model only); host: rows that are hosts (the reference of the environment ranks of the normal-score
    model; default all rows)"""
    e = model_for(cal, snap)
    mo = np.asarray(mvir, float)
    if mapmass and 'mmap' in e:
        mvir, dm = map_mass(e, mo)
    else:
        mvir, dm = mo, np.zeros(len(mo))
    u1, u2 = _uniforms(seed, snap, halo_id)
    if 'ns' in e:
        lm, zbar, var, ok = _ns_moments(e, mvir, vahc, host)
        g = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
        logc = ns_logc(e['ns'], lm, ndtr(zbar + np.sqrt(var) * g))
        return 10**logc, ns_logc(e['ns'], lm, ndtr(zbar)), ok.astype(np.int64), mvir
    f = features(mvir, vahc, dm if (cal.get('envrad') and mapmass and 'mmap' in e) else None)
    full_ok = np.all([np.isfinite(f[u]) for u in ENV], axis=0)
    mu = np.empty(len(mvir))
    sg = np.empty(len(mvir))
    lm = log10p(mvir)
    ib = np.clip(np.searchsorted(MEDGES, lm) - 1, 0, len(MEDGES) - 2)
    for name, sel in (('full', full_ok), ('monly', ~full_ok)):
        if not sel.any():
            continue
        m = e[name]
        X = design({k: v[sel] for k, v in f.items()}, m['cols'], e['lo'], e['hi'])
        mu[sel] = X @ np.asarray(m['w'])
        sg[sel] = np.asarray(m['sigma'])[ib[sel]]
    if shift and 'shift' in e:          # FastPM-vs-pkdgrav3 offset of the mean, per mass bin
        mu = mu + np.asarray(e['shift'])[ib]
    resid = resid or cal.get('resid', 'gauss')
    if resid == 'emp' and 'zq' in e['full']:
        z = np.empty(len(lm))
        ir = np.searchsorted(np.asarray(RRANGES), lm, side='right')
        for k, q in enumerate(e['full']['zq']):
            b = ir == k
            z[b] = np.interp(u1[b], UQ, np.asarray(q))
    else:
        z = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
    return 10**(mu + sg * z), mu, full_ok.astype(np.int64), mvir


def rockstar_names(pp):
    src = open(os.path.join(pp, 'readers.py')).read()
    return list(eval(re.search(r'self\.halodatatype = (\{.*?\})\n', src, re.S).group(1),
                     {'int': int, 'float': float}).keys())
