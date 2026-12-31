#!/usr/bin/env python3
"""Clustering statistics of point sets in a periodic box with delete-one-octant jackknife realisations, for the
FastPM / pkdgrav3 galaxy tests (gal_tests.py). Line of sight: the z axis (plane parallel) for redshift space.

Every statistic is returned as an array of shape (NJ + 1, ...): row 0 the full box, row 1 + j the box without
octant j (NJ = 8; the convention of halo_pk_bins.py, whose jk() gives value and error of a derived number).

Fourier, on the sub-cube of modes k < kmax of the Ng^3 CIC FFT (halo_pk_bins.SubCube and Sample: octant windows,
CIC window deconvolved, Poisson noise (V/N) S(k)):
  Fourier.spectra   P_l(k) about z, l = 0, 2, 4, noise removed from l = 0; cross spectra of two samples (raw).
  Bispec            B(k1, k2, k3) for shells of width 2 k_f (centres 2, 4, ... k_f): the shell fields
                    f_i(x) = sum_{k in i} delta_k e^{ikx} on an M^3 mesh, M > 3 n_max, so that
                    sum_x f_i f_j f_l = M^3 sum_{k1+k2+k3=0} delta delta delta exactly (no aliasing);
                    B = V^2 / Ng^9 sum f f f / sum g g g (g: the shells' indicator fields). Poisson terms
                    (P1 + P2 + P3) / n + 1 / n^2 removed; reduced Q = B / (P1 P2 + P2 P3 + P3 P1).
                    Jackknife fields are windowed: B and P divided by the kept fraction f_W = 7/8, n -> N_j / (f_W V).
Pair counts (Corrfunc theory, periodic; a cKDTree fallback for small tests): ordered pairs of every octant with
  itself and with every other octant, so that each jackknife realisation is a sum of these. Estimator DD / RR - 1
  with RR for uniform points under the realisation's window:
      RR_j = N_j (N_j - 1) / V_j^2  int_bin Q_j(r) d^3r,   Q_j(r) = int W_j(x) W_j(x + r) d^3x = V - 2 a^3 + G(r),
  W_j = 1 - 1_cube (octant j, side a = L/2), G(r) = prod_i (a - |r_i|) the cube's covariogram (|r_i| < a). Bin
  integrals of G: shells, from its angular mean a^3 - 3/2 a^2 r + 2/pi a r^2 - r^3 / (4 pi); (rp, pi) cells, from
  its azimuthal integral (a - |pi|)(2 pi a^2 - 8 a rp + 2 rp^2); (s, mu) cells, Gauss-Legendre in s and mu of
  (a - s mu)(2 pi a^2 - 8 a s_perp + 2 s_perp^2). Full box: RR = N (N - 1) / V  V_bin.
  xi(r); wp(rp) = 2 sum_pi xi(rp, pi) dpi; xi_l(s) = (2l + 1) sum_mu xi(s, mu) int_bin L_l(mu) dmu.
Counts in cells: spheres of radius R about the centres of an n_c^3 grid (cKDTree counts); factorial moments
  F_k = <N (N-1)...(N-k+1)> give xi2bar = F2/N^2 - 1, xi3bar = F3/N^3 - 1 - 3 xi2bar,
  xi4bar = F4/N^4 - 1 - 6 xi2bar - 3 xi2bar^2 - 4 xi3bar, S3 = xi3bar / xi2bar^2, S4 = xi4bar / xi2bar^3 and the
  void probability P0; jackknife: cells whose centre lies in octant j removed. Matter (many points): top-hat
  smoothed CIC density sampled at the same centres (FFT), moments of delta_R (no Poisson correction).
Position-dependent power (Chiang et al. 2014): ns^3 sub-boxes, each a CIC mesh of its own, delta relative to the
  global mean, P_i(k) with the noise (V_s N_i / Nbar^2) S(k) removed; response R(k) = d ln P / d delta_L by
  regression of P_i / <P_i> - 1 on the sub-box matter overdensity delta_L,i; jackknife: the sub-boxes of octant j
  removed.

  gal_stats.py --selftest       (uniform and lognormal points: estimators, windows, noise terms)
"""
import os
import sys

import numpy as np
import scipy.fft as sfft

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_pk_bins as hpb  # noqa: E402
import meshpk  # noqa: E402

NJ = hpb.NJ


# ---------------------------------------------------------------------------------------------- Fourier
class Fourier:
    """halo_pk_bins.SubCube with Legendre weights (2l + 1) L_l(mu), mu = k_z / k, for l = 0, 2, 4"""

    def __init__(self, L, Ng, edges):
        self.S = S = hpb.SubCube(L, Ng, edges)
        nmax = len(S.iz) - 1
        n = np.r_[0:nmax + 1, -nmax:0].astype(float)
        nz = np.arange(nmax + 1, dtype=float)
        k2 = n[:, None, None] ** 2 + n[None, :, None] ** 2 + nz[None, None, :] ** 2
        mu = (np.broadcast_to(nz[None, None, :], k2.shape) / np.sqrt(np.maximum(k2, 1.0)))[S.ok]
        self.leg = {0: np.ones_like(mu), 2: 2.5 * (3 * mu ** 2 - 1), 4: 9.0 * (35 * mu ** 4 - 30 * mu ** 2 + 3) / 8}

    def sample(self, pos, workers):
        return hpb.Sample(np.mod(pos, self.S.L), self.S, workers)

    def power(self, a, b, ell):
        S = self.S
        p = (a.real * b.real + a.imag * b.imag)[S.ok]
        return np.bincount(S.ib, weights=S.w * self.leg[ell] * p, minlength=S.nb) / np.maximum(S.nmodes, 1) * S.norm

    def spectra(self, samples, autos, crosses, ells=(0,)):
        """autos: names of samples whose P_l (l in ells) are wanted, Poisson noise removed from l = 0 (the raw
        monopole kept as 'raw:<name>'); crosses: {name: (a, b)} monopoles of two samples (raw).
        Returns {name: (NJ + 1, nb)}; auto names '<sample>:<l>'."""
        S = self.S
        out = {}
        for r in range(-1, NJ):
            f = 1.0 if r < 0 else S.fW
            d = {}
            need = set(autos) | set(x for ab in crosses.values() for x in ab)
            for s in need:
                d[s] = samples[s].delta(r)
            for s in autos:
                for ell in ells:
                    out.setdefault('%s:%d' % (s, ell), np.zeros((NJ + 1, S.nb)))[r + 1] = self.power(d[s], d[s], ell) / f
            for nm, (a, b) in crosses.items():
                out.setdefault(nm, np.zeros((NJ + 1, S.nb)))[r + 1] = self.power(d[a], d[b], 0) / f
        for s in autos:
            out['raw:%s' % s] = out['%s:0' % s].copy()
            out['%s:0' % s] = out['%s:0' % s] - hpb.noise(samples[s], S)
        return out


class Bispec:
    """FFT shell estimator of the bispectrum from a Fourier sub-cube (module docstring)"""

    def __init__(self, F, nedges=tuple(range(1, 21, 2)), M=64):
        S = F.S
        self.F, self.S, self.M = F, S, int(M)
        self.nedges = np.asarray(nedges, float)
        nmax = len(S.iz) - 1
        if self.nedges[-1] - 1 > nmax:
            raise ValueError('bispectrum shells beyond the sub-cube')
        if 3 * int(np.ceil(self.nedges[-1])) >= self.M:
            raise ValueError('mesh %d too small for shells to |n| < %g' % (self.M, self.nedges[-1]))
        n = np.r_[0:nmax + 1, -nmax:0]
        nz = np.arange(nmax + 1)
        nn = np.sqrt(n[:, None, None] ** 2 + n[None, :, None] ** 2 + nz[None, None, :] ** 2)
        sh = np.searchsorted(self.nedges, nn, side='right') - 1
        nsh = len(self.nedges) - 1
        sh[(sh < 0) | (sh >= nsh) | (nn == 0)] = -1
        self.nsh = nsh
        self.kc = 0.5 * (self.nedges[:-1] + self.nedges[1:]) * 2 * np.pi / S.L
        dst = (np.mod(n, self.M)[:, None, None] * self.M + np.mod(n, self.M)[None, :, None]) * (self.M // 2 + 1) \
            + nz[None, None, :]
        self.src = [np.flatnonzero(sh == i) for i in range(nsh)]
        self.dst = [np.broadcast_to(dst, sh.shape).ravel()[s] for s in self.src]
        self.g = [self._field(np.ones(sh.size), i) for i in range(nsh)]
        tri = []
        for i in range(nsh):
            for j in range(i, nsh):
                for l in range(j, nsh):
                    t = float(np.sum(self.g[i] * self.g[j] * self.g[l]))
                    if t > 0.5 * self.M ** 3:
                        tri.append((i, j, l, t))
        self.tri = np.array([t[:3] for t in tri], int)
        self.ntri = np.array([t[3] for t in tri]) / self.M ** 3          # number of (k1, k2, k3) triples
        self.gg = np.array([np.sum(g * g) for g in self.g])

    def _field(self, vals, i):
        a = np.zeros(self.M * self.M * (self.M // 2 + 1), np.complex128)
        a[self.dst[i]] = np.asarray(vals).ravel()[self.src[i]]
        return np.fft.irfftn(a.reshape(self.M, self.M, self.M // 2 + 1), s=(self.M,) * 3, axes=(0, 1, 2)) * self.M ** 3

    def measure(self, sample):
        """(B, Q, P per shell), each (NJ + 1, .), Poisson terms removed"""
        S = self.S
        V, Ng = S.L ** 3, float(S.Ng)
        nt = len(self.tri)
        B, Q, P = np.zeros((NJ + 1, nt)), np.zeros((NJ + 1, nt)), np.zeros((NJ + 1, self.nsh))
        for r in range(-1, NJ):
            fw = 1.0 if r < 0 else S.fW
            d = sample.delta(r)
            f = [self._field(d, i) for i in range(self.nsh)]
            nbar = sample.count(r) / (fw * V)
            ps = np.array([np.sum(x * x) for x in f]) / self.gg * V / Ng ** 6 / fw - 1.0 / nbar
            b = np.array([np.sum(f[i] * f[j] * f[l]) for i, j, l in self.tri]) / (self.ntri * self.M ** 3)
            b = b * V ** 2 / Ng ** 9 / fw
            p1, p2, p3 = ps[self.tri[:, 0]], ps[self.tri[:, 1]], ps[self.tri[:, 2]]
            b -= (p1 + p2 + p3) / nbar + 1.0 / nbar ** 2
            B[r + 1], P[r + 1] = b, ps
            with np.errstate(invalid='ignore', divide='ignore'):
                Q[r + 1] = b / (p1 * p2 + p2 * p3 + p3 * p1)
        return B, Q, P


# ---------------------------------------------------------------------------------------------- pair counts
def _corrfunc_counts(kind, threads, L, edges, X1, X2=None, pimax=None, npi=None, nmu=None):
    """ordered pair counts per bin: auto (X2 None; each pair twice) or between two sets"""
    from Corrfunc.theory import DD, DDrppi, DDsmu
    a = [np.ascontiguousarray(X1[:, i], np.float64) for i in range(3)]
    b = [None] * 3 if X2 is None else [np.ascontiguousarray(X2[:, i], np.float64) for i in range(3)]
    ac = 1 if X2 is None else 0
    kw = dict(periodic=True, boxsize=L, X2=b[0], Y2=b[1], Z2=b[2])
    e = np.asarray(edges, np.float64)
    if kind == 'r':
        r = DD(ac, threads, e, a[0], a[1], a[2], **kw)
        return r['npairs'].astype(np.float64)
    if kind == 'rppi':
        r = DDrppi(ac, threads, e, float(pimax), int(npi), a[0], a[1], a[2], **kw)
        return r['npairs'].astype(np.float64).reshape(len(e) - 1, int(npi))
    if kind == 'smu':
        r = DDsmu(ac, threads, e, 1.0, int(nmu), a[0], a[1], a[2], **kw)
        return r['npairs'].astype(np.float64).reshape(len(e) - 1, int(nmu))
    raise ValueError(kind)


def _kdtree_counts(kind, threads, L, edges, X1, X2=None, pimax=None, npi=None, nmu=None):
    """the same with scipy's cKDTree (small tests only: holds every pair)"""
    from scipy.spatial import cKDTree
    e = np.asarray(edges, float)
    rmax = e[-1] if kind != 'rppi' else np.hypot(e[-1], pimax)
    t1 = cKDTree(np.mod(X1, L), boxsize=L)
    if X2 is None:
        p = t1.query_pairs(rmax * (1 + 1e-12), output_type='ndarray')
        i, j, w = p[:, 0], p[:, 1], 2.0
        Y = X1
    else:
        t2 = cKDTree(np.mod(X2, L), boxsize=L)
        m = t1.sparse_distance_matrix(t2, rmax * (1 + 1e-12), output_type='ndarray')
        i, j, w = m['i'], m['j'], 1.0
        Y = X2
    d = Y[j] - X1[i]
    d -= L * np.round(d / L)
    if kind == 'r':
        h, _ = np.histogram(np.sqrt((d ** 2).sum(1)), e)
        return w * h
    if kind == 'rppi':
        h, _, _ = np.histogram2d(np.hypot(d[:, 0], d[:, 1]), np.abs(d[:, 2]), [e, np.linspace(0, pimax, npi + 1)])
        return w * h
    s = np.sqrt((d ** 2).sum(1))
    with np.errstate(invalid='ignore', divide='ignore'):
        mu = np.where(s > 0, np.abs(d[:, 2]) / s, 0.0)
    h, _, _ = np.histogram2d(s, mu, [e, np.linspace(0, 1, nmu + 1)])
    return w * h


def pair_counter():
    try:
        import Corrfunc.theory  # noqa: F401
        return _corrfunc_counts
    except Exception:
        return _kdtree_counts


def octant_counts(kind, pos, L, edges, threads, counter=None, **kw):
    """ordered pair counts (NJ + 1, ...) of the full box and of each jackknife realisation, and the point counts"""
    counter = counter or pair_counter()
    pos = np.mod(pos, L)
    oc = hpb.octant_of(pos, L)
    parts = [pos[oc == j] for j in range(NJ)]
    auto = [counter(kind, threads, L, edges, parts[j], **kw) if len(parts[j]) > 1 else 0.0 for j in range(NJ)]
    cross = {}
    for a in range(NJ):
        for b in range(a + 1, NJ):
            cross[(a, b)] = (counter(kind, threads, L, edges, parts[a], parts[b], **kw)
                             if len(parts[a]) and len(parts[b]) else 0.0)
    total = sum(auto) + 2 * sum(cross.values())
    rows = [total]
    for j in range(NJ):
        c = sum(cross[(min(j, b), max(j, b))] for b in range(NJ) if b != j)
        rows.append(total - auto[j] - 2 * c)
    N = np.array([len(pos)] + [len(pos) - len(parts[j]) for j in range(NJ)], np.float64)
    return np.array(rows, np.float64), N


def _rr(kind, L, edges, N, pimax=None, npi=None, nmu=None, ngl=12):
    """RR (NJ + 1, ...) of uniform points for the full box and the jackknife windows (module docstring)"""
    V, a = L ** 3, 0.5 * L
    e = np.asarray(edges, float)
    if kind == 'r':
        vb = 4 * np.pi / 3 * np.diff(e ** 3)
        G = lambda r: 4 * np.pi * (a ** 3 * r ** 3 / 3 - 3.0 / 8 * a ** 2 * r ** 4 + 2 / (5 * np.pi) * a * r ** 5  # noqa
                                   - r ** 6 / (24 * np.pi))
        gb = np.diff(G(e))
    elif kind == 'rppi':
        p = np.linspace(0, pimax, npi + 1)
        vb = np.outer(np.pi * np.diff(e ** 2), 2 * np.diff(p))
        grp = np.pi * a ** 2 * np.diff(e ** 2) - 8.0 / 3 * a * np.diff(e ** 3) + 0.5 * np.diff(e ** 4)
        gpi = 2 * (a * np.diff(p) - 0.5 * np.diff(p ** 2))
        gb = np.outer(grp, gpi)
    else:
        m = np.linspace(0, 1, nmu + 1)
        vb = np.outer(4 * np.pi / 3 * np.diff(e ** 3), np.diff(m))
        x, w = np.polynomial.legendre.leggauss(ngl)
        gb = np.zeros((len(e) - 1, nmu))
        for i in range(len(e) - 1):
            s = 0.5 * (e[i + 1] - e[i]) * x + 0.5 * (e[i + 1] + e[i])
            ws = 0.5 * (e[i + 1] - e[i]) * w
            for j in range(nmu):
                u = 0.5 * (m[j + 1] - m[j]) * x + 0.5 * (m[j + 1] + m[j])
                wu = 0.5 * (m[j + 1] - m[j]) * w
                S, U = np.meshgrid(s, u, indexing='ij')
                sp = S * np.sqrt(1 - U ** 2)
                f = (a - S * U) * (2 * np.pi * a ** 2 - 8 * a * sp + 2 * sp ** 2) * S ** 2
                gb[i, j] = 2 * np.sum(f * np.outer(ws, wu))
    out = np.zeros((NJ + 1,) + vb.shape)
    out[0] = N[0] * (N[0] - 1) / V * vb
    Vj = V * (1 - 1.0 / NJ)
    for j in range(NJ):
        out[j + 1] = N[j + 1] * (N[j + 1] - 1) / Vj ** 2 * ((V - 2 * a ** 3) * vb + gb)
    return out


def xi_r(pos, L, edges, threads, counter=None):
    dd, N = octant_counts('r', pos, L, edges, threads, counter)
    return dd / _rr('r', L, edges, N) - 1


def wp_rp(pos, L, edges, pimax, threads, counter=None, dpi=1.0):
    npi = int(round(pimax / dpi))
    dd, N = octant_counts('rppi', pos, L, edges, threads, counter, pimax=pimax, npi=npi)
    xi = dd / _rr('rppi', L, edges, N, pimax=pimax, npi=npi) - 1
    return 2 * xi.sum(-1) * (pimax / npi)


def xi_ell(pos, L, edges, threads, nmu=40, ells=(0, 2, 4), counter=None):
    dd, N = octant_counts('smu', pos, L, edges, threads, counter, nmu=nmu)
    xi = dd / _rr('smu', L, edges, N, nmu=nmu) - 1
    m = np.linspace(0, 1, nmu + 1)
    ints = {0: np.diff(m), 2: np.diff(0.5 * (m ** 3 - m)), 4: np.diff((7 * m ** 5 - 10 * m ** 3 + 3 * m) / 8)}
    return {ell: (2 * ell + 1) * (xi * ints[ell]).sum(-1) for ell in ells}


# ---------------------------------------------------------------------------------------------- counts in cells
def cell_centres(L, nc):
    c = (np.arange(nc) + 0.5) * L / nc
    return np.stack(np.meshgrid(c, c, c, indexing='ij'), -1).reshape(-1, 3)


def sphere_counts(pos, L, radii, nc=64, workers=16):
    """{R: counts in spheres of radius R about the n_c^3 grid centres}"""
    from scipy.spatial import cKDTree
    t = cKDTree(np.mod(pos, L), boxsize=L)
    C = cell_centres(L, nc)
    return {R: np.asarray(t.query_ball_point(C, R, return_length=True, workers=workers), np.float64)
            for R in radii}


def count_moments(n, oc):
    """(NJ + 1, 7): mean, xi2bar, xi3bar, xi4bar, S3, S4, P0 from counts n of cells in octants oc"""
    rows = []
    for r in range(-1, NJ):
        x = n if r < 0 else n[oc != r]
        m = x.mean()
        f2, f3, f4 = (x * (x - 1)).mean(), (x * (x - 1) * (x - 2)).mean(), (x * (x - 1) * (x - 2) * (x - 3)).mean()
        x2 = f2 / m ** 2 - 1
        x3 = f3 / m ** 3 - 1 - 3 * x2
        x4 = f4 / m ** 4 - 1 - 6 * x2 - 3 * x2 ** 2 - 4 * x3
        rows.append([m, x2, x3, x4, x3 / x2 ** 2, x4 / x2 ** 3, (x == 0).mean()])
    return np.array(rows)


def field_moments(d, oc):
    """(NJ + 1, 4): variance, S3, S4 of a smoothed density contrast d at the centres, and its mean"""
    rows = []
    for r in range(-1, NJ):
        x = d if r < 0 else d[oc != r]
        x = x - x.mean()
        v = (x ** 2).mean()
        rows.append([v, (x ** 3).mean() / v ** 2, ((x ** 4).mean() - 3 * v ** 2) / v ** 3, d.mean()])
    return np.array(rows)


def corr_rows(a, b, oc):
    """(NJ + 1,) Pearson correlation of a and b over the cells of each realisation"""
    return np.array([np.corrcoef(a if r < 0 else a[oc != r], b if r < 0 else b[oc != r])[0, 1]
                     for r in range(-1, NJ)])


def tophat_fields(pos, L, Ng, radii, nc=64, workers=16):
    """{R: top-hat smoothed CIC density contrast at the n_c^3 centres} (Ng a multiple of n_c, centres on mesh
    nodes (Ng / n_c)(i + 1/2))"""
    q = Ng // nc
    if q * nc != Ng or q % 2:
        raise ValueError('Ng must be an even multiple of n_c')
    rho = hpb.cic_counts(np.mod(pos, L), L, Ng)
    rho /= rho.mean()
    rho -= 1.0
    dk = sfft.rfftn(rho, workers=workers)
    del rho
    n = np.fft.fftfreq(Ng) * Ng
    nz = np.fft.rfftfreq(Ng) * Ng
    k = np.sqrt(n[:, None, None] ** 2 + n[None, :, None] ** 2 + nz[None, None, :] ** 2) * 2 * np.pi / L
    out = {}
    idx = np.arange(nc) * q + q // 2
    for R in radii:
        x = k * R
        with np.errstate(invalid='ignore', divide='ignore'):
            W = np.where(x > 1e-6, 3 * (np.sin(x) - x * np.cos(x)) / np.maximum(x, 1e-6) ** 3, 1.0)
        f = sfft.irfftn(dk * W, s=(Ng,) * 3, workers=workers)
        out[R] = f[np.ix_(idx, idx, idx)].ravel().copy()
        del f, W
    return out


# ---------------------------------------------------------------------------------------------- response
def subbox_power(pos, L, ns, M, kedges, workers=8):
    """per sub-box P_i(k) (ns^3, nb) relative to the global mean, noise removed; sub-box counts N_i; k, nmodes"""
    Ls = L / ns
    pos = np.mod(pos, L)
    ib = np.minimum((pos // Ls).astype(np.int64), ns - 1)
    isub = (ib[:, 0] * ns + ib[:, 1]) * ns + ib[:, 2]
    order = np.argsort(isub, kind='stable')
    cnt = np.bincount(isub, minlength=ns ** 3)
    start = np.r_[0, np.cumsum(cnt)]
    nbar = len(pos) / float(ns ** 3)
    Bn = meshpk.Binner(Ls, M, kedges)
    geo = Bn.geometry()
    P = np.zeros((ns ** 3, Bn.nb))
    for s in range(ns ** 3):
        sel = order[start[s]:start[s + 1]]
        i, j, l = s // (ns * ns), (s // ns) % ns, s % ns
        loc = pos[sel] - np.array([i, j, l]) * Ls
        rho = hpb.cic_counts(np.clip(loc, 0, np.nextafter(Ls, 0)), Ls, M)
        d = meshpk.delta_k(rho, workers=workers, mean=nbar / M ** 3)
        P[s] = Bn.power(d, d)['P0'] - Ls ** 3 * cnt[s] / nbar ** 2 * geo['shape']
    return P, cnt.astype(np.float64), geo['k'], geo['nmodes']


def subbox_octants(ns):
    h = ns // 2
    s = np.arange(ns ** 3)
    i, j, l = s // (ns * ns), (s // ns) % ns, s % ns
    return (i // h) + 2 * (j // h) + 4 * (l // h)


def response(P, dL, ns):
    """(NJ + 1, nb) slope of P_i / <P_i> - 1 on delta_L,i; and (NJ + 1,) variance of delta_L"""
    oc = subbox_octants(ns)
    R, s2 = [], []
    for r in range(-1, NJ):
        keep = np.ones(len(dL), bool) if r < 0 else oc != r
        d = dL[keep] - dL[keep].mean()
        y = P[keep] / P[keep].mean(0) - 1
        R.append((d[:, None] * y).sum(0) / (d ** 2).sum())
        s2.append((d ** 2).mean())
    return np.array(R), np.array(s2)


# ---------------------------------------------------------------------------------------------- self test
def lognormal(rng, L, Ng, npts, sig=0.8, slope=-0.9, kc=1.5):
    g = rng.normal(size=(Ng, Ng, Ng))
    gk = sfft.rfftn(g)
    n = np.fft.fftfreq(Ng) * Ng
    nz = np.fft.rfftfreq(Ng) * Ng
    kk = np.sqrt(n[:, None, None] ** 2 + n[None, :, None] ** 2 + nz[None, None, :] ** 2) * 2 * np.pi / L
    with np.errstate(divide='ignore'):
        gk *= np.where(kk > 0, (kk / 0.1) ** slope * np.exp(-(kk / kc) ** 2), 0)
    f = sfft.irfftn(gk, s=g.shape)
    f *= sig / f.std()
    dens = np.exp(f - sig ** 2 / 2)
    cnt = rng.poisson(dens / dens.sum() * npts)
    cells = np.repeat(np.arange(Ng ** 3), cnt.ravel())
    ijk = np.stack(np.unravel_index(cells, (Ng,) * 3), 1)
    return (ijk + rng.uniform(0, 1, ijk.shape)) * (L / Ng)


def selftest():
    rng = np.random.default_rng(11)
    L = 200.0
    counter = pair_counter()
    print('pair counter:', counter.__name__)
    U = rng.uniform(0, L, (40000, 3))
    re = np.logspace(-0.5, np.log10(40), 10)
    x = xi_r(U, L, re, 8, counter)
    sd = 1 / np.sqrt(0.5 * len(U) ** 2 / L ** 3 * 4 * np.pi / 3 * np.diff(re ** 3))
    print('uniform xi(r) / Poisson sd, full box: %s' % np.array2string(x[0] / sd, precision=2))
    print('  jackknife rows (7/8 of the points): max |xi| / sd over rows %s'
          % np.array2string(np.abs(x[1:]).max(0) / (sd * np.sqrt(64 / 49.)), precision=2))
    rp = np.logspace(-0.5, np.log10(30), 8)
    w = wp_rp(U, L, rp, 40.0, 8, counter)
    print('uniform wp(rp), pimax 40: full %s; jackknife rows max |wp| %.3f'
          % (np.array2string(w[0], precision=3), np.abs(w[1:]).max()))
    xl = xi_ell(U, L, np.logspace(0, np.log10(40), 8), 8, 20, counter=counter)
    print('uniform xi_0, xi_2: max |.| over rows %.4f %.4f' % (np.abs(xl[0]).max(), np.abs(xl[2]).max()))
    try:
        from Corrfunc.theory import wp as cf_wp, xi as cf_xi
        G = lognormal(rng, L, 128, 60000)
        a = wp_rp(G, L, rp, 40.0, 8, counter)[0]
        b = cf_wp(boxsize=L, nthreads=8, binfile=rp, pimax=40.0, X=G[:, 0].copy(), Y=G[:, 1].copy(), Z=G[:, 2].copy())['wp']
        print('lognormal wp: octant sums / Corrfunc wp - 1: %s' % np.array2string(a / b - 1, precision=2))
        a = xi_r(G, L, re, 8, counter)[0]
        b = cf_xi(boxsize=L, nthreads=8, binfile=re, X=G[:, 0].copy(), Y=G[:, 1].copy(), Z=G[:, 2].copy())['xi']
        print('lognormal xi: octant sums / Corrfunc xi - 1: %s' % np.array2string(a / b - 1, precision=2))
    except ImportError:
        G = lognormal(rng, L, 128, 60000)
    # Fourier: uniform points -> P0 ~ 0 after the noise; bispectrum ~ 0 after the Poisson terms
    F = Fourier(L, 256, meshpk.edges_lin_log(L, 0.3, 1.0, 6))
    su, sg = F.sample(U, 4), F.sample(G, 4)
    sp = F.spectra({'u': su, 'g': sg}, ['u', 'g'], {'ug': ('u', 'g')}, ells=(0, 2))
    print('uniform P0 / (V/N) (should scatter about 0, sd ~ 1/sqrt(modes)): %s'
          % np.array2string(sp['u:0'][0, :6] / (L ** 3 / len(U)), precision=3))
    Bs = Bispec(F)
    B, Q, P = Bs.measure(su)
    nb = len(U) / L ** 3
    print('uniform bispectrum: %d triangles, mean B n^2 = %.4f, sd of B n^2 %.4f (shot terms ~ 1)'
          % (len(B[0]), (B[0] * nb ** 2).mean(), (B[0] * nb ** 2).std()))
    Bg, Qg, Pg = Bs.measure(sg)
    eq = Bs.tri[:, 0] == Bs.tri[:, 2]
    print('lognormal Q, equilateral: %s' % np.array2string(Qg[0][eq], precision=2))
    print('lognormal shell P / sub-cube P0 at the shell centres: %s' % np.array2string(
        Pg[0] / np.interp(Bs.kc, F.S.k, sp['g:0'][0]), precision=3))
    # counts in cells: Poisson
    c = sphere_counts(U, L, [4.0, 8.0], nc=32, workers=4)
    oc = hpb.octant_of(cell_centres(L, 32), L)
    for R, n in c.items():
        m = count_moments(n, oc)
        print('uniform counts R = %g: mean %.3f (expected %.3f), xi2bar %.4f, P0 %.4f (e^-mean %.4f)'
              % (R, m[0, 0], len(U) / L ** 3 * 4 * np.pi / 3 * R ** 3, m[0, 1], m[0, 6], np.exp(-m[0, 0])))
    t = tophat_fields(G, L, 128, [8.0], nc=32, workers=4)
    cg = sphere_counts(G, L, [8.0], nc=32, workers=4)[8.0]
    print('lognormal R = 8: top-hat field variance %.3f, counts xi2bar %.3f; correlation %.3f'
          % (field_moments(t[8.0], oc)[0, 0], count_moments(cg, oc)[0, 1], corr_rows(t[8.0], cg, oc)[0]))
    # sub-box noise: uniform points have P_i = 0 after the noise, at any sub-box count
    Pu, Nu, k, nm = subbox_power(U, L, 4, 64, np.array([1.5, 2.5, 4.5, 8.5]) * 2 * np.pi / 50)
    du = Nu / Nu.mean() - 1
    nz = (50.0 ** 3) / Nu.mean()
    print('uniform sub-boxes: <P_i> / noise %s (sd of a mean ~ %.3f); slope dP_i/d delta / noise %s; var delta_L %.2e '
          '(Poisson %.2e)' % (np.array2string(Pu.mean(0) / nz, precision=3),
                              np.sqrt(2.0 / nm.min() / len(Nu)), np.array2string(
                                  ((du - du.mean())[:, None] * Pu).sum(0) / ((du - du.mean()) ** 2).sum() / nz,
                                  precision=2), du.var(), 1 / Nu.mean()))
    Pg_, Ng_, k, nm = subbox_power(G, L, 4, 64, np.array([1.5, 2.5, 4.5, 8.5]) * 2 * np.pi / 50)
    R, s2 = response(Pg_, Ng_ / Ng_.mean() - 1, 4)
    print('lognormal sub-box response: %s, jackknife sd %s' % (
        np.array2string(R[0], precision=2), np.array2string(np.sqrt((NJ - 1) / NJ * ((R[1:] - R[1:].mean(0)) ** 2).sum(0)),
                                                         precision=2)))


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    else:
        print(__doc__)
