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
VERSION = 1


def log10p(x):
    return np.log10(np.maximum(np.asarray(x, float), 1e-30))


def tidal(v, n):
    l1, l2, l3 = (np.asarray(v['lam%d_R%dR200b' % (i, n)], float) for i in (1, 2, 3))
    d = l1 + l2 + l3
    q = np.sqrt(0.5 * ((l1 - l2)**2 + (l2 - l3)**2 + (l3 - l1)**2))
    al = np.where(1 + d > 0, q / np.maximum(1 + d, 1e-30), np.nan)
    return al, d


def features(mvir, vahc):
    """dict of feature arrays; vahc: structured array / DataFrame aligned with mvir (rows may be nan)"""
    f = {'m': log10p(mvir) - 11}
    f['m2'] = f['m']**2
    for n in (2, 4, 8):
        al, dl = tidal(vahc, n)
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
    return out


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
        return float('%.6g' % x)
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


def paint(cal, snap, mvir, vahc, halo_id, seed=12345, shift=True):
    """painted c_NFW, mean log c, model used (1 full, 0 mass only); deterministic for (seed, snap, haloID)"""
    e = model_for(cal, snap)
    f = features(mvir, vahc)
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
    h = (np.asarray(halo_id, np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ np.uint64((seed * 1000003 + snap) & 0xffffffffffff)
    u1 = ((h >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53
    h2 = h * np.uint64(0xBF58476D1CE4E5B9) ^ (h >> np.uint64(31))
    u2 = ((h2 >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53
    z = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
    return 10**(mu + sg * z), mu, full_ok.astype(np.int64)


def rockstar_names(pp):
    src = open(os.path.join(pp, 'readers.py')).read()
    return list(eval(re.search(r'self\.halodatatype = (\{.*?\})\n', src, re.S).group(1),
                     {'int': int, 'float': float}).keys())
