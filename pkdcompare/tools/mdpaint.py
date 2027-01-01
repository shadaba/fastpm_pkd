"""Painted spherical-overdensity masses M200b, M200c, M500c, M2500c for FastPM halos: cpaint's normal-score model
(Gaussian copula at fixed mass) extended to the four masses.

FastPM's own SO masses are biased low, the more so the higher the overdensity (PM force resolution; at z = 0 the
abundance of FastPM's own above 1e13 Msun/h is 0.92, 0.84, 0.67 and 0.14 of pkdgrav3's for 200b, 200c, 500c, 2500c;
mdelta_check.py). Here they are drawn instead from the pkdgrav3 distribution given the calibrated Mvir, the painted
concentration and the environment, as the concentration is drawn (cpaint.paint).

Variables, per output: the chained log ratios
    y1 = log10 M200b/Mvir, y2 = log10 M200c/M200b, y3 = log10 M500c/M200c, y4 = log10 M2500c/M500c
(-inf where a mass is 0, and for every ratio after it), and their normal scores z_Y at fixed Mvir (mid-ranks among the
hosts within +-0.1 dex, zeros ranked lowest, within each pkdgrav3 box as cpaint ranks log c and the ENV columns).
Model: (z_c, z_E, z_Y) jointly normal at fixed mass, z_c the normal score of log c and z_E those of cpaint.ENV. In
mass windows of >= cpaint.NS_NREG hosts the correlation matrix C of the 12 scores is measured (then averaged over
adjacent windows, weighted by hosts); from it the conditional normal of z_Y given (z_c, z_E),
    z_Y = B (z_c, z_E) + L n,   B = C_YX C_XX^-1,   L L^T = C_YY - B C_XY,   n ~ N(0, 1)^4,
and given z_c alone (rows without every ENV value: Bc, Lc). The painted z_Y has unit variance and the pkdgrav3
correlations with z_c, z_E and among the four ratios (at z = 0, 10^12: y1-y2 residual correlation -0.89 given c and
the environment; y3 = log M500c/M200c has R^2 0.77 on z_c). Each y is then its pkdgrav3 quantile at fixed mass:
u = Phi(z_Y); u < f0 (the fraction of zeros) gives a zero mass, else the table of the finite values at
(u - f0) / (1 - f0) (cpaint.ns_logc's tables: cpaint.UQB levels on cpaint.NS_CEN, with the local mass trend).
Painting (paint_all): cpaint.paint's normal-score branch, operation for operation (the same c, mean log c, model flag
and mapped Mvir), with the painted z_c kept; the four normal deviates n come from four uniforms of (seed, output,
haloID) in a stream of their own (MD_DOMAIN), independent of the concentration's. M200b = Mvir 10^y1, M200c =
M200b 10^y2, M500c = M200c 10^y3, M2500c = M500c 10^y4, with the calibrated Mvir (as stored, float32).
Fitted by mdelta_fit.py on pkdgrav3 Rockstar hosts (the calibration's sources); stored per output as
cal['outputs'][<snap>]['mdelta']. Subhalos are painted with the host model, as the concentration.
"""
import numpy as np

import cpaint

MD = ['M200b', 'M200c', 'M500c', 'M2500c']
YN = ['y1_200b_vir', 'y2_200c_200b', 'y3_500c_200c', 'y4_2500c_500c']
ZLOW = -99.0                       # log10 0 in the ranks: zeros rank lowest
MD_DOMAIN = 0x6d64656c7461         # 'mdelta': the uniforms' stream
MD_VERSION = 1


def chain(mvir, m200b, m200c, m500c, m2500c):
    """the chained log ratios (N, 4); -inf where a mass is 0 and for every ratio after it"""
    M = [np.asarray(x, float) for x in (mvir, m200b, m200c, m500c, m2500c)]
    Y = np.full((len(M[0]), 4), -np.inf)
    ok = M[0] > 0
    for i in range(4):
        ok = ok & (M[i + 1] > 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            Y[:, i] = np.where(ok, np.log10(M[i + 1] / M[i]), -np.inf)
    return Y


def _scores(lm, E, logc, Y, group):
    """normal scores at fixed mass (ranks within each group): z_c, z_E (N, 7), z_Y (N, 4)"""
    Yr = np.where(np.isfinite(Y), Y, ZLOW)
    X = np.column_stack([logc, E, Yr])
    if group is None:
        Z = cpaint.nscores(lm, X)
    else:
        Z = np.empty(X.shape)
        for g in np.unique(group):
            s = group == g
            Z[s] = cpaint.nscores(lm[s], X[s])
    return Z[:, 0], Z[:, 1:1 + E.shape[1]], Z[:, 1 + E.shape[1]:]


def _cond(C, nx):
    """conditional normal of the last block given the first nx variables of the correlation matrix C: (B, L)"""
    Cxx, Cxy, Cyy = C[:nx, :nx], C[:nx, nx:], C[nx:, nx:]
    B = np.linalg.solve(Cxx, Cxy).T
    S = Cyy - B @ Cxy
    w, V = np.linalg.eigh(0.5 * (S + S.T))
    S = (V * np.maximum(w, 1e-4)) @ V.T
    return B, np.linalg.cholesky(S)


def _nearest_fill(A, good):
    """rows of A without data take the nearest row with data"""
    A = np.array(A, float)
    g = np.flatnonzero(good)
    if len(g) == 0:
        return A
    for b in range(len(A)):
        if not good[b]:
            A[b] = A[g[np.argmin(np.abs(g - b))]]
    return A


def fit(lm, E, logc, Y, group=None, smooth=1):
    """fit the model on hosts: lm = log10 Mvir, E = cpaint.ENV columns, logc = log10 c, Y = chain(...); group: one
    label per host (the box) for the ranks. smooth: windows averaged on each side. Returns the JSON-able dict."""
    lm, E, logc, Y = (np.asarray(x, float) for x in (lm, E, logc, Y))
    ok = np.isfinite(lm) & np.isfinite(logc) & np.all(np.isfinite(E), axis=1) & ~np.any(np.isnan(Y), axis=1)
    lm, E, logc, Y = lm[ok], E[ok], logc[ok], Y[ok]
    g = None if group is None else np.asarray(group)[ok]
    zc, zE, zY = _scores(lm, E, logc, Y, g)
    Z = np.column_stack([zc, zE, zY])
    nv, nx = Z.shape[1], 1 + zE.shape[1]
    cen = cpaint.NS_CEN
    nb = len(cen)
    ib = np.clip(np.searchsorted(cpaint.MEDGES, lm) - 1, 0, nb - 1)
    Cw, nw = np.full((nb, nv, nv), np.nan), np.zeros(nb)
    for b, wb in enumerate(cpaint._windows(ib, cpaint.NS_NREG)):
        if wb is None:
            continue
        w = (ib >= wb[0]) & (ib <= wb[1])
        Cw[b] = np.corrcoef(Z[w].T)
        nw[b] = w.sum()
    good = np.isfinite(Cw[:, 0, 0])
    Cs = np.full_like(Cw, np.nan)
    for b in np.flatnonzero(good):
        j = [i for i in range(b - smooth, b + smooth + 1) if 0 <= i < nb and good[i]]
        wt = nw[j] / nw[j].sum()
        Cs[b] = np.tensordot(wt, Cw[j], axes=1)
    B, L = np.full((nb, 4, nx), np.nan), np.full((nb, 4, 4), np.nan)
    Bc, Lc = np.full((nb, 4, 1), np.nan), np.full((nb, 4, 4), np.nan)
    for b in np.flatnonzero(good):
        B[b], L[b] = _cond(Cs[b], nx)
        sel = [0] + list(range(nx, nv))
        Bc[b], Lc[b] = _cond(Cs[b][np.ix_(sel, sel)], 1)
    # quantiles of the finite values and zero fractions, in windows of >= NS_NQ hosts (as cpaint.fit_ns for log c)
    q = np.full((4, nb, len(cpaint.UQB)), np.nan)
    t = np.full((4, nb), np.nan)
    f0 = np.full((4, nb), np.nan)
    for b, wb in enumerate(cpaint._windows(ib, cpaint.NS_NQ)):
        if wb is None:
            continue
        w = (ib >= wb[0]) & (ib <= wb[1])
        for i in range(4):
            y, m = Y[w, i], lm[w]
            fin = np.isfinite(y)
            f0[i, b] = 1.0 - fin.mean()
            if fin.sum() < 20:
                continue
            t[i, b] = np.polyfit(m[fin] - cen[b], y[fin], 1)[0] if wb[1] > wb[0] else 0.0
            q[i, b] = np.quantile(y[fin] - t[i, b] * (m[fin] - cen[b]), cpaint.UQB)
    out = {'version': MD_VERSION, 'names': MD, 'ratios': YN, 'env': cpaint.ENV, 'smooth': smooth,
           'n': np.bincount(ib, minlength=nb).tolist(),
           'B': _nearest_fill(B.reshape(nb, -1), good).reshape(nb, 4, nx).tolist(),
           'L': _nearest_fill(L.reshape(nb, -1), good).reshape(nb, 4, 4).tolist(),
           'Bc': _nearest_fill(Bc.reshape(nb, -1), good).reshape(nb, 4, 1).tolist(),
           'Lc': _nearest_fill(Lc.reshape(nb, -1), good).reshape(nb, 4, 4).tolist(),
           'q': [cpaint._fill_rows(q[i]).tolist() for i in range(4)],
           't': [cpaint._fill_rows(t[i][:, None])[:, 0].tolist() for i in range(4)],
           'f0': [_nearest_fill(f0[i][:, None], np.isfinite(f0[i]))[:, 0].tolist() for i in range(4)],
           '_corr': Cs}                  # (for diagnostics; not saved)
    return out


def _affine(lm, T, X):
    """sum_j T[b](lm)[i, j] X[:, j] with the per-bin matrices T (nb, 4, m) interpolated linearly in lm between the
    bin centres (clamped at the ends, as np.interp), one pair of adjacent bins at a time"""
    T, cen = np.asarray(T, float), cpaint.NS_CEN
    j = np.clip(np.searchsorted(cen, lm) - 1, 0, len(cen) - 2)
    w = np.clip((lm - cen[j]) / (cen[j + 1] - cen[j]), 0.0, 1.0)
    out = np.empty((len(lm), T.shape[1]))
    for jj in np.unique(j):
        s = j == jj
        ws = w[s][:, None]
        out[s] = (1 - ws) * (X[s] @ T[jj].T) + ws * (X[s] @ T[jj + 1].T)
    return out


def _uniforms4(seed, snap, halo_id):
    """four uniform deviates per halo from (seed, output, haloID), a stream apart from cpaint._uniforms'"""
    key = cpaint._splitmix(np.array([((seed * 1000003 + snap) ^ MD_DOMAIN) & 0xffffffffffffffff], np.uint64))[0]
    h = cpaint._splitmix(np.asarray(halo_id).astype(np.uint64) ^ key)
    out = []
    for _ in range(4):
        out.append(((h >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53)
        h = cpaint._splitmix(h)
    return np.column_stack(out)


def ratios(md, lm, zc, zE, ok, u4):
    """painted chained ratios (N, 4) from the painted z_c, z_E (rows ok have every ENV value) and four uniforms"""
    lm, zc = np.asarray(lm, float), np.asarray(zc, float)
    n = len(lm)
    g = cpaint.ndtri(np.asarray(u4, float))
    zY = np.empty((n, 4))
    X = np.column_stack([zc, np.where(np.isfinite(zE), zE, 0.0)])
    if ok.any():
        zY[ok] = _affine(lm[ok], md['B'], X[ok]) + _affine(lm[ok], md['L'], g[ok])
    if (~ok).any():
        zY[~ok] = _affine(lm[~ok], md['Bc'], X[~ok, :1]) + _affine(lm[~ok], md['Lc'], g[~ok])
    u = cpaint.ndtr(zY)
    Y = np.empty((n, 4))
    for i in range(4):
        f0 = np.interp(lm, cpaint.NS_CEN, np.asarray(md['f0'][i], float))
        uf = np.clip((u[:, i] - f0) / np.maximum(1.0 - f0, 1e-12), 0.0, 1.0)
        y = cpaint.ns_logc({'q': md['q'][i], 't': md['t'][i]}, lm, uf)
        Y[:, i] = np.where(u[:, i] < f0, -np.inf, y)
    return Y


def masses(mvir, Y):
    """M200b, M200c, M500c, M2500c (N, 4) from the (calibrated) Mvir and the chained ratios"""
    m = np.asarray(mvir, float)
    out = np.empty((len(m), 4))
    with np.errstate(over='ignore'):
        for i in range(4):
            m = np.where(np.isfinite(Y[:, i]), m * 10.0**np.where(np.isfinite(Y[:, i]), Y[:, i], 0.0), 0.0)
            out[:, i] = m
    return out


def paint_all(cal, snap, mvir, vahc, halo_id, seed=12345, host=None, mvir_store=None, want_ratios=False):
    """cpaint.paint (normal-score model, mass map on) and the painted SO masses: (c, mean log c, model, mapped Mvir,
    M (N, 4) with columns MD). The first four are cpaint.paint's, computed the same way. mvir_store: the calibrated
    Mvir as stored (float32 values) that the SO masses scale; default the mapped Mvir. want_ratios=True: the chained log
    ratios Y (N, 4) in place of M (masses(Mvir, Y) gives M)."""
    e = cpaint.model_for(cal, snap)
    if 'ns' not in e or 'mdelta' not in e:
        raise ValueError('output %s: paint_all needs the normal-score model and the mdelta model' % snap)
    mo = np.asarray(mvir, float)
    if 'mmap' in e:
        mvir, dm = cpaint.map_mass(e, mo)
    else:
        mvir, dm = mo, np.zeros(len(mo))
    u1, u2 = cpaint._uniforms(seed, snap, halo_id)
    # cpaint._ns_moments, keeping z_E
    lm = cpaint.log10p(mvir)
    Em = cpaint.env_matrix(cpaint.features(mvir, vahc))
    ok = np.all(np.isfinite(Em), axis=1)
    ref = ok if host is None else ok & np.asarray(host, bool)
    zE = cpaint.nscores(lm, Em, lm[ref], Em[ref])
    zbar, var = cpaint.ns_mean_var(e['ns'], lm, zE)
    g = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
    zc = zbar + np.sqrt(var) * g
    logc = cpaint.ns_logc(e['ns'], lm, cpaint.ndtr(zc))
    c, mu, model = 10**logc, cpaint.ns_logc(e['ns'], lm, cpaint.ndtr(zbar)), ok.astype(np.int64)
    Y = ratios(e['mdelta'], lm, zc, zE, ok, _uniforms4(seed, snap, halo_id))
    if want_ratios:
        return c, mu, model, mvir, Y
    ms = mvir if mvir_store is None else np.asarray(mvir_store, float)
    return c, mu, model, mvir, masses(ms, Y)
