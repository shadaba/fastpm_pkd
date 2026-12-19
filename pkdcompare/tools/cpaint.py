"""Concentration painting for FastPM halo catalogues.

FastPM does not resolve the NFW scale radius of its halos (rs is below the force-mesh cell at all masses of the
production spacing), but it does resolve their mass and tidal environment, which carry the concentration-dependent
clustering (notes, Section "What FastPM can and cannot give"). So c_NFW is drawn from P(log c | M, environment),
fitted per output on pkdgrav3 Rockstar hosts (pid = -1, c = rvir / rs) of matched-IC reference runs:

    log10 c = w . f + sigma(M) N(0, 1)

with features f = 1, m, m^2, the tidal anisotropy log10 alpha and overdensity log10(1 + delta) at 2, 4, 8 R200b,
the per-halo bias b1, and m x (each of those); m = log10(Mvir / 1e11 Msun/h). alpha, delta, b1 come from the .vahc
of the same output (lam<i>_R<n>R200b eigenvalues of the tidal tensor, b1), so the FastPM halos need the in-run vahc.
Halos without vahc values get the mass-only model. Features are clipped to the training range.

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


def log10p(x):
    return np.log10(np.maximum(np.asarray(x, float), 1e-30))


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


def paint(cal, snap, mvir, vahc, halo_id, seed=12345, shift=True, mapmass=True, resid=None):
    """painted c_NFW, mean log c, model used (1 full, 0 mass only), mapped Mvir; deterministic for
    (seed, snap, haloID). mapmass: use the output's FastPM -> pkdgrav3 mass map (and, if cal['envrad'], take the
    environment at the mapped radius); resid: 'gauss' or 'emp' (residual quantiles); default from cal"""
    e = model_for(cal, snap)
    mo = np.asarray(mvir, float)
    if mapmass and 'mmap' in e:
        mvir, dm = map_mass(e, mo)
    else:
        mvir, dm = mo, np.zeros(len(mo))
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
    # one normal deviate per halo from its ID, independent of row order and rank count
    key = _splitmix(np.array([(seed * 1000003 + snap) & 0xffffffffffffffff], np.uint64))[0]
    h1 = _splitmix(np.asarray(halo_id).astype(np.uint64) ^ key)
    h2 = _splitmix(h1)
    u1 = ((h1 >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53
    u2 = ((h2 >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53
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
