#!/usr/bin/env python3
"""Mesh power spectra for the FastPM / pkdgrav3 comparison.

Cloud-in-cell assignment, FFT with the CIC window deconvolved, and binned auto and cross power: Hermitian mode
weights, Legendre multipoles about the z axis (the line of sight of redshift-space positions), and the CIC
shot-noise shape of Jing (2005, ApJ 620, 559). After deconvolution, Poisson noise of N points in volume V is
    (V / N) S(k),  S(k) = prod_i [1 - (2/3) sin^2(pi n_i / Ng)] / W(k)^2,  W(k) = prod_i sinc^2(n_i / Ng),
with n_i the integer wave numbers (np.sinc(x) = sin(pi x) / (pi x)). Binner.power returns the mode average of
S(k) per bin as 'shape'.

  from meshpk import cic, delta_k, Binner
  d = delta_k(cic(pos, L, Ng), workers=16)        # overdensity field, CIC window deconvolved
  B = Binner(L, Ng, edges)                        # bin edges in h/Mpc
  r = B.power(d, d, ells=(0, 2))                  # dict: k, nmodes, shape, P0, P2  [(Mpc/h)^3]
"""
import numpy as np
import scipy.fft as sfft


def cic(pos, L, Ng, w=None, chunk=1 << 23):
    """CIC sum of the weights w (1 if None) of points pos (N, 3) on an Ng^3 periodic mesh of side L.
    Coordinates may lie outside [0, L) (wrapped). Returns float64 (Ng, Ng, Ng), axes x, y, z."""
    n3 = Ng ** 3
    rho = np.zeros(n3)
    for s in range(0, len(pos), chunk):
        x = np.asarray(pos[s:s + chunk], np.float64) * (Ng / L)
        i0 = np.floor(x).astype(np.int64)
        f = x - i0
        del x
        i0 %= Ng
        i1 = (i0 + 1) % Ng
        ww = None if w is None else np.asarray(w[s:s + chunk], np.float64)
        for dx in (0, 1):
            wx = f[:, 0] if dx else 1 - f[:, 0]
            ix = (i1 if dx else i0)[:, 0] * Ng
            for dy in (0, 1):
                wy = wx * (f[:, 1] if dy else 1 - f[:, 1])
                iy = (ix + (i1 if dy else i0)[:, 1]) * Ng
                for dz in (0, 1):
                    wz = wy * (f[:, 2] if dz else 1 - f[:, 2])
                    if ww is not None:
                        wz = wz * ww
                    np.add.at(rho, iy + (i1 if dz else i0)[:, 2], wz)
    return rho.reshape(Ng, Ng, Ng)


def _freq(Ng):
    n = np.fft.fftfreq(Ng) * Ng                    # integer wave numbers, axes x and y
    nz = np.fft.rfftfreq(Ng) * Ng                  # z: non-negative half
    return n, nz


def delta_k(rho, workers=8, mean=None):
    """FFT of the overdensity rho / mean - 1 (mean: of rho if None), divided by the CIC window. complex128
    (Ng, Ng, Ng // 2 + 1); P(k) = |delta_k|^2 L^3 / Ng^6 (Binner.power applies the normalisation).
    rho is overwritten."""
    Ng = rho.shape[0]
    m = rho.mean() if mean is None else mean
    rho /= m
    rho -= 1.0
    d = sfft.rfftn(rho, workers=workers, overwrite_x=True)
    n, nz = _freq(Ng)
    wx = np.sinc(n / Ng) ** 2
    wz = np.sinc(nz / Ng) ** 2
    d /= wx[:, None, None]
    d /= wx[None, :, None]
    d /= wz[None, None, :]
    return d


def field_k(sumw, nbar_cell, workers=8):
    """FFT of a weighted CIC sum divided by the mean point count per cell (e.g. a momentum field
    sum(v) / nbar), CIC window deconvolved; no mean subtracted. sumw is overwritten."""
    Ng = sumw.shape[0]
    sumw /= nbar_cell
    d = sfft.rfftn(sumw, workers=workers, overwrite_x=True)
    n, nz = _freq(Ng)
    wx = np.sinc(n / Ng) ** 2
    wz = np.sinc(nz / Ng) ** 2
    d /= wx[:, None, None]
    d /= wx[None, :, None]
    d /= wz[None, None, :]
    return d


class Binner:
    """Spherical k bins (edges in h/Mpc) of an rfftn mesh; power(a, b) averages Re(a b*) over the modes of each bin
    (each mode of the half-complex z axis counted twice except n_z = 0 and Nyquist), with Legendre multipoles
    P_l = (2l + 1) < Re(a b*) L_l(mu) >, mu = k_z / k."""

    def __init__(self, L, Ng, edges, slab=16):
        self.L, self.Ng, self.edges, self.slab = float(L), int(Ng), np.asarray(edges, float), int(slab)
        self.nb = len(self.edges) - 1
        n, nz = _freq(self.Ng)
        self.n, self.nz = n, nz
        kf = 2 * np.pi / self.L
        self.kf = kf
        w = np.full(len(nz), 2.0)
        w[0] = 1.0
        if self.Ng % 2 == 0:
            w[-1] = 1.0
        self.wz = w
        s = np.sin(np.pi * n / self.Ng) ** 2
        sz = np.sin(np.pi * nz / self.Ng) ** 2
        wx = np.sinc(n / self.Ng) ** 2
        wzz = np.sinc(nz / self.Ng) ** 2
        self.cx, self.cz = (1 - 2.0 / 3 * s) / wx ** 2, (1 - 2.0 / 3 * sz) / wzz ** 2
        # per-bin mode counts, mean k and mean shot-noise shape (field independent)
        self._geom = None

    def _slabs(self):
        Ng, kf = self.Ng, self.kf
        for i0 in range(0, Ng, self.slab):
            i1 = min(Ng, i0 + self.slab)
            nx = self.n[i0:i1]
            k2 = (nx[:, None, None] ** 2 + self.n[None, :, None] ** 2 + self.nz[None, None, :] ** 2)
            k = np.sqrt(k2) * kf
            ib = np.searchsorted(self.edges, k, side='right') - 1
            ok = (ib >= 0) & (ib < self.nb)
            wt = np.broadcast_to(self.wz[None, None, :], k.shape)
            with np.errstate(invalid='ignore', divide='ignore'):
                mu = np.where(k2 > 0, self.nz[None, None, :] / np.sqrt(k2), 0.0)
            yield i0, i1, ib[ok], wt[ok], k[ok], mu[ok], ok

    def geometry(self):
        if self._geom is None:
            nm = np.zeros(self.nb)
            ks = np.zeros(self.nb)
            sh = np.zeros(self.nb)
            for i0, i1, ib, wt, k, mu, ok in self._slabs():
                c = (self.cx[i0:i1, None, None] * self.cx[None, :, None] * self.cz[None, None, :])
                c = np.broadcast_to(c, ok.shape)[ok]
                nm += np.bincount(ib, weights=wt, minlength=self.nb)
                ks += np.bincount(ib, weights=wt * k, minlength=self.nb)
                sh += np.bincount(ib, weights=wt * c, minlength=self.nb)
            g = np.maximum(nm, 1)
            self._geom = dict(k=ks / g, nmodes=nm, shape=sh / g)
        return self._geom

    def powers(self, pairs, ells=(0,)):
        """several spectra in one pass over the modes: pairs = {name: (a, b)} (b may be a itself);
        returns {name: dict(k, nmodes, shape, P<l> for l in ells)}, P = binned Re(a b*) L^3 / Ng^6"""
        g = self.geometry()
        acc = {nm: {l: np.zeros(self.nb) for l in ells} for nm in pairs}
        for i0, i1, ib, wt, k, mu, ok in self._slabs():
            lws = {}
            for l in ells:
                if l == 0:
                    lws[l] = wt
                elif l == 2:
                    lws[l] = wt * 2.5 * (3 * mu ** 2 - 1)
                elif l == 4:
                    lws[l] = wt * 9.0 * (35 * mu ** 4 - 30 * mu ** 2 + 3) / 8
                else:
                    raise ValueError('multipole %d' % l)
            for nm, (a, b) in pairs.items():
                if b is a:
                    p = (a[i0:i1].real ** 2 + a[i0:i1].imag ** 2)[ok]
                else:
                    p = (a[i0:i1].real * b[i0:i1].real + a[i0:i1].imag * b[i0:i1].imag)[ok]
                for l in ells:
                    acc[nm][l] += np.bincount(ib, weights=lws[l] * p, minlength=self.nb)
        norm = self.L ** 3 / float(self.Ng) ** 6
        out = {}
        for nm in pairs:
            o = dict(k=g['k'].copy(), nmodes=g['nmodes'].copy(), shape=g['shape'].copy())
            for l in ells:
                o['P%d' % l] = acc[nm][l] / np.maximum(g['nmodes'], 1) * norm
            out[nm] = o
        return out

    def power(self, a, b, ells=(0,)):
        """binned Re(a b*) L^3 / Ng^6 and multipoles; returns dict(k, nmodes, shape, P<l> for l in ells)"""
        return self.powers({'x': (a, b)}, ells)['x']


def edges_lin_log(L, kmax_lin, kmax, nlog):
    """bin edges: width k_f from 0.5 k_f up to kmax_lin, then nlog log-spaced bins up to kmax"""
    kf = 2 * np.pi / L
    e = list((np.arange(int(kmax_lin / kf) + 1) + 0.5) * kf)
    if kmax > e[-1]:
        e += list(np.logspace(np.log10(e[-1]), np.log10(kmax), nlog + 1)[1:])
    return np.array(e)


def j0_mean(k, dist, nbins=400):
    """< sin(k d) / (k d) > over the distances d (any length) for every k: the factor by which the shot noise
    of a cross spectrum of the same points, displaced by d between the two fields, is reduced"""
    d = np.asarray(dist, float)
    d = d[np.isfinite(d)]
    if d.size == 0 or d.max() <= 0:
        return np.ones(len(k))
    hi = d.max()
    e = np.concatenate([[0.0], np.logspace(np.log10(hi * 1e-6), np.log10(hi * 1.0001), nbins)])
    h, _ = np.histogram(d, e)
    sd, _ = np.histogram(d, e, weights=d)
    c = np.where(h > 0, sd / np.maximum(h, 1), 0.0)          # mean distance in each bin
    p = h / max(h.sum(), 1)
    return np.array([np.sum(p * np.sinc(kk * c / np.pi)) for kk in np.asarray(k, float)])
