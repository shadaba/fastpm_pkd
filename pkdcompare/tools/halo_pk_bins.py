#!/usr/bin/env python3
"""Halo auto and cross power spectra in mass bins: FastPM against pkdgrav3 at matched initial conditions.

  halo_pk_bins.py --pp POSTPROCESS --fpm-pq DIR --pkd-pq DIR --fpm-pkc DIR --pkd-pkc DIR --steps output_steps.txt
                  [--snaps 100,90,80,70,60,52,40,30,20,10] [--fmass DIR] [--box 200] [--ng 512] [--workers 48]
                  --out PREFIX                        (writes PREFIX.json and PREFIX.txt)
  halo_pk_bins.py --selftest

Samples: hosts (pid = -1, Mvir > 0) in bins of Mvir (edges MEDGES; FastPM: the tables' Mvir, i.e. the calibrated
mass, or the --fmass masses and hosts as in halo_cmp_pq.py), in two binnings:
  mass: the same Mvir edges in both codes;
  am:   abundance matched: FastPM hosts ranked by Mvir, the bins hold as many hosts as pkdgrav3's (equal number
        densities and Poisson noise; the FastPM mass at each edge is reported).
Bins with fewer than NMIN hosts in either code are left out.

Spectra, per code and binning: auto P_ii of every bin (raw, and with the Poisson noise (V/N) S(k) removed), cross
P_ij of every pair of bins (disjoint samples: no Poisson term), halo-matter P_im, P_mm, and per bin the cross of the
two codes' hosts P_i^FP (raw). Matter: FastPM's 0.8 % subsample and the same particle IDs in pkdgrav3's s01.
CIC on Ng^3 with the window deconvolved and the CIC noise shape S(k) of Jing (2005), as meshpk.py; only the modes
with k < kmax are kept (a sub-cube of each FFT). k bins: width k_f to 0.3 h/Mpc, then 6 logarithmic to 1 h/Mpc
(those of halo_cmp_pq.py).

Errors: delete-one jackknife over the 8 octants of the box. Removing octant j leaves the window W_j = 1 - T_j, with
T_j the expected CIC field of uniform points in the octant (product of 1-D trapezoids). Each field is
delta = (C - nbar W) / (w_cic nbar) with C the CIC count field of the points outside octant j, nbar their mean per
cell over the kept volume; spectra are normalised by the kept fraction (7/8), and the Poisson noise of a jackknife
auto is S(k) V_W / N_W. FFTs are linear, so each octant of each sample is painted and transformed once; the full
field is the sum over octants and a jackknife field the full one minus an octant. Every derived number (ratios of
band-averaged spectra, bias ratios, correlation coefficients) is computed per realisation j; its error is
sqrt((n - 1) / n sum_j (x_j - xbar)^2), n = 8, and its value is the full-box one.

Band averages are mode weighted: sum_k N_k P(k) over the band, ratios of such sums. Bands BANDS (h/Mpc).
Derived numbers per band (summary in the JSON and the text report):
  auto_ratio[i]   = P_ii^F / P_ii^P, Poisson noise removed (and raw_ratio[i] with the noise kept)
  cross_ratio[i,j] = P_ij^F / P_ij^P                    (i < j)
  bias_ratio[i]   = (P_im / P_mm)^F / (P_im / P_mm)^P
  r_FP[i]         = P_i^FP / sqrt(P_ii^F P_ii^P), raw   (1 for identical catalogues)
  r_in[c][i,j]    = P_ij / sqrt(P_ii P_jj) within code c, Poisson noise removed
  det[i,j]        = cross_ratio[i,j] / sqrt(auto_ratio[i] auto_ratio[j]): 1 if FastPM's bins differ from pkdgrav3's
                    by deterministic bias factors only
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import scipy.fft as sfft

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import meshpk  # noqa: E402

MEDGES = [10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 15.0]
BANDS = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0)]
NMIN = 100
NJ = 8
A = None


# ---------------------------------------------------------------------------------------------- mesh
def cic_counts(pos, L, Ng, chunk=1 << 22):
    """CIC counts of points pos (N, 3) on an Ng^3 periodic mesh (the convention of meshpk.cic), via bincount"""
    rho = np.zeros(Ng ** 3)
    for s in range(0, len(pos), chunk):
        x = np.asarray(pos[s:s + chunk], np.float64) * (Ng / L)
        i0 = np.floor(x).astype(np.int64)
        f = x - i0
        del x
        i0 %= Ng
        i1 = (i0 + 1) % Ng
        idx, wts = [], []
        for dx in (0, 1):
            ix = (i1 if dx else i0)[:, 0] * Ng
            wx = f[:, 0] if dx else 1 - f[:, 0]
            for dy in (0, 1):
                iy = (ix + (i1 if dy else i0)[:, 1]) * Ng
                wy = wx * (f[:, 1] if dy else 1 - f[:, 1])
                for dz in (0, 1):
                    idx.append(iy + (i1 if dz else i0)[:, 2])
                    wts.append(wy * (f[:, 2] if dz else 1 - f[:, 2]))
        rho += np.bincount(np.concatenate(idx), weights=np.concatenate(wts), minlength=Ng ** 3)
    return rho.reshape(Ng, Ng, Ng)


class SubCube:
    """the modes |n_x|, |n_y|, n_z <= nmax of an rfftn mesh (k < edges[-1]), their bins, Hermitian weights,
    CIC window and noise shape, and the FFTs of the octant windows"""

    def __init__(self, L, Ng, edges):
        self.L, self.Ng, self.edges = float(L), int(Ng), np.asarray(edges, float)
        kf = 2 * np.pi / self.L
        nmax = int(np.ceil(self.edges[-1] / kf))
        if nmax >= Ng // 2:
            raise ValueError('kmax beyond the Nyquist frequency')
        self.ix = np.r_[0:nmax + 1, Ng - nmax:Ng]
        self.iz = np.arange(nmax + 1)
        n = np.r_[0:nmax + 1, -nmax:0].astype(float)
        nz = np.arange(nmax + 1, dtype=float)
        k2 = n[:, None, None] ** 2 + n[None, :, None] ** 2 + nz[None, None, :] ** 2
        k = np.sqrt(k2) * kf
        ib = np.searchsorted(self.edges, k, side='right') - 1
        self.nb = len(self.edges) - 1
        ok = (ib >= 0) & (ib < self.nb) & (k2 > 0)
        w = np.broadcast_to(np.where(nz == 0, 1.0, 2.0)[None, None, :], k.shape)
        wx, wz = np.sinc(n / Ng) ** 2, np.sinc(nz / Ng) ** 2
        self.wcic = wx[:, None, None] * wx[None, :, None] * wz[None, None, :]
        cx = (1 - 2.0 / 3 * np.sin(np.pi * n / Ng) ** 2) / wx ** 2
        cz = (1 - 2.0 / 3 * np.sin(np.pi * nz / Ng) ** 2) / wz ** 2
        c = cx[:, None, None] * cx[None, :, None] * cz[None, None, :]
        self.ok, self.ib, self.w = ok, ib[ok], w[ok]
        self.nmodes = np.bincount(self.ib, weights=self.w, minlength=self.nb)
        g = np.maximum(self.nmodes, 1)
        self.k = np.bincount(self.ib, weights=self.w * k[ok], minlength=self.nb) / g
        self.shape = np.bincount(self.ib, weights=self.w * c[ok], minlength=self.nb) / g
        self.norm = self.L ** 3 / float(Ng) ** 6
        # 1-D trapezoids of the two halves (the expected CIC field of uniform points in [h L/2, (h+1) L/2)) and
        # their DFTs at the sub-cube's wave numbers; octant j = hx + 2 hy + 4 hz
        m = np.arange(Ng)
        H = Ng // 2
        t = np.zeros((2, Ng))
        t[0, 1:H] = 1.0
        t[1, H + 1:] = 1.0
        t[:, 0] = t[:, H] = 0.5
        e = lambda nn: np.exp(-2j * np.pi * np.outer(nn, m) / Ng)  # noqa: E731
        Dxy, Dz = e(n) @ t.T, e(nz) @ t.T                          # (len(n), 2), (len(nz), 2)
        self.T = np.stack([Dxy[:, j & 1][:, None, None] * Dxy[:, (j >> 1) & 1][None, :, None]
                           * Dz[:, (j >> 2) & 1][None, None, :] for j in range(NJ)])
        self.fW = 1.0 - 1.0 / NJ

    def take(self, F):
        return F[np.ix_(self.ix, self.ix, self.iz)]

    def power(self, a, b):
        p = (a.real * b.real + a.imag * b.imag)[self.ok]
        return np.bincount(self.ib, weights=self.w * p, minlength=self.nb) / np.maximum(self.nmodes, 1) * self.norm


def octant_of(pos, L):
    h = np.minimum((np.mod(pos, L) // (0.5 * L)).astype(np.int64), 1)
    return h[:, 0] + 2 * h[:, 1] + 4 * h[:, 2]


class Sample:
    """count-field FFT sub-cubes of the points of each octant; delta(r) for r = -1 (full box) or the jackknife
    realisation without octant r"""

    def __init__(self, pos, S, workers):
        oc = octant_of(pos, S.L)
        self.S = S
        self.Nj = np.bincount(oc, minlength=NJ).astype(np.int64)
        self.Cj = np.zeros((NJ,) + S.wcic.shape, np.complex128)
        for j in range(NJ):
            if self.Nj[j]:
                rho = cic_counts(pos[oc == j], S.L, S.Ng)
                self.Cj[j] = S.take(sfft.rfftn(rho, workers=workers, overwrite_x=True))
                del rho
        self.C = self.Cj.sum(0)
        self.N = int(self.Nj.sum())

    def delta(self, r):
        S = self.S
        if r < 0:
            nb = self.N / float(S.Ng) ** 3
            return self.C / (S.wcic * nb)
        n = self.N - self.Nj[r]
        nb = n / (S.fW * float(S.Ng) ** 3)
        return (self.C - self.Cj[r] + nb * S.T[r]) / (S.wcic * nb)

    def count(self, r):
        return self.N if r < 0 else int(self.N - self.Nj[r])


def spectra(samples, pairs, S):
    """{name: (sample a, sample b)} -> {name: array (NJ + 1, nb)}: row 0 the full box, row 1 + j without octant j"""
    out = {nm: np.zeros((NJ + 1, S.nb)) for nm in pairs}
    for r in range(-1, NJ):
        f = 1.0 if r < 0 else S.fW
        d = {}
        for nm, (a, b) in pairs.items():
            for s in (a, b):
                if s not in d:
                    d[s] = samples[s].delta(r)
            out[nm][r + 1] = S.power(d[a], d[b]) / f
    return out


def noise(sample, S):
    """Poisson noise V_W / N_W S(k) per realisation, (NJ + 1, nb)"""
    out = np.zeros((NJ + 1, S.nb))
    for r in range(-1, NJ):
        f = 1.0 if r < 0 else S.fW
        out[r + 1] = S.shape * f * S.L ** 3 / max(sample.count(r), 1)
    return out


# ---------------------------------------------------------------------------------------------- statistics
def band(P, S, lo, hi):
    """mode-weighted band sums of (NJ + 1, nb) spectra -> (NJ + 1,)"""
    m = (S.k >= lo) & (S.k < hi) & (S.nmodes > 0)
    return (P[:, m] * S.nmodes[m]).sum(1)


def jk(x):
    """value (row 0) and delete-one jackknife error (rows 1..NJ)"""
    x = np.asarray(x, float)
    xj = x[1:]
    return float(x[0]), float(np.sqrt((NJ - 1) / NJ * np.sum((xj - xj.mean()) ** 2)))


def summarize(sp, keys, S):
    """the derived numbers of the module docstring, per band: {band: {quantity: ...}}"""
    nbin = len(keys)
    out = {}
    for lo, hi in BANDS:
        B = {nm: band(P, S, lo, hi) for nm, P in sp.items()}
        res = dict(auto_ratio={}, raw_ratio={}, cross_ratio={}, bias_ratio={}, r_FP={}, det={},
                   r_in=dict(F={}, P={}))
        for i in range(nbin):
            a = keys[i]
            res['auto_ratio'][a] = jk(B['F:%s:%s' % (a, a)] / B['P:%s:%s' % (a, a)])
            res['raw_ratio'][a] = jk(B['rawF:%s' % a] / B['rawP:%s' % a])
            res['bias_ratio'][a] = jk((B['F:%s:m' % a] / B['F:m:m']) / (B['P:%s:m' % a] / B['P:m:m']))
            res['r_FP'][a] = jk(B['FP:%s' % a] / np.sqrt(B['rawF:%s' % a] * B['rawP:%s' % a]))
            for j in range(i + 1, nbin):
                b = keys[j]
                key = '%s|%s' % (a, b)
                cr = B['F:%s:%s' % (a, b)] / B['P:%s:%s' % (a, b)]
                res['cross_ratio'][key] = jk(cr)
                ar = (B['F:%s:%s' % (a, a)] / B['P:%s:%s' % (a, a)]) * (B['F:%s:%s' % (b, b)] / B['P:%s:%s' % (b, b)])
                with np.errstate(invalid='ignore'):
                    res['det'][key] = jk(cr / np.sqrt(ar))
                for c in ('F', 'P'):
                    with np.errstate(invalid='ignore'):
                        res['r_in'][c][key] = jk(B['%s:%s:%s' % (c, a, b)]
                                                 / np.sqrt(B['%s:%s:%s' % (c, a, a)] * B['%s:%s:%s' % (c, b, b)]))
        out['%g-%g' % (lo, hi)] = res
    return out


# ---------------------------------------------------------------------------------------------- inputs
def read_hosts(d, snap, fastpm):
    """positions (pkdgrav3 frame, Mpc/h), Mvir and id of the hosts (pid = -1, Mvir > 0) of a Parquet basic table"""
    import pyarrow.parquet as pq
    b = pq.read_table(os.path.join(d, 'out_%d_basic.parquet' % snap), columns=['id', 'pid', 'Mvir', 'x', 'y', 'z'])
    T = {c: b.column(c).to_numpy() for c in b.column_names}
    nrow = b.num_rows
    del b
    if fastpm and A is not None and A.fmass:
        m = np.load(os.path.join(A.fmass, 'out_%d_Mcam.npy' % snap)).astype(np.float64)
        if len(m) != nrow:
            raise RuntimeError('--fmass out_%d: %d rows, basic %d' % (snap, len(m), nrow))
        ok = T['Mvir'] > 0
        T['Mvir'] = np.where(ok, m, T['Mvir'])
        hp = os.path.join(A.fmass, 'out_%d_host.npy' % snap)
        if os.path.exists(hp):
            h = np.load(hp)
            if len(h) != nrow:
                raise RuntimeError('%s: %d rows, basic %d' % (hp, len(h), nrow))
            T['pid'] = np.where(h, -1, np.where(T['pid'] == -1, -2, T['pid']))
    sel = (T['pid'] == -1) & (T['Mvir'] > 0)
    return dict(pos=np.stack([T['x'][sel], T['y'][sel], T['z'][sel]], 1).astype(np.float64),
                lm=np.log10(T['Mvir'][sel].astype(np.float64)), id=T['id'][sel], rows=nrow)


def read_matter(step):
    """FastPM's 0.8 % subsample and the same IDs in pkdgrav3's s01 (positions, Mpc/h)"""
    from pk_pkc import read_files
    ff = sorted(glob.glob(os.path.join(A.fpm_pkc, 'snap.%05d.s*.pkc' % step)))
    fp = sorted(glob.glob(os.path.join(A.pkd_pkc, 'snap.%05d.s01.*.pkc' % step)))
    xf, _, idf, _ = read_files(ff)
    xp, _, idp, _ = read_files(fp)
    o = np.argsort(idp)
    j = np.minimum(np.searchsorted(idp[o], idf), len(o) - 1)
    if not np.array_equal(idp[o][j], idf):
        raise RuntimeError('step %d: FastPM IDs missing in pkdgrav3 s01' % step)
    xpm = xp[o[j]]
    return xf, xpm


def bins_of(F, P):
    """{binning: (list of (name, FastPM mask, pkdgrav3 mask), edges info)}"""
    out = {}
    e = np.asarray(MEDGES)
    sm = []
    for lo, hi in zip(e[:-1], e[1:]):
        sm.append(('%.1f-%.1f' % (lo, hi), (F['lm'] >= lo) & (F['lm'] < hi), (P['lm'] >= lo) & (P['lm'] < hi)))
    out['mass'] = (sm, dict(F=e.tolist(), P=e.tolist()))
    # abundance matching: FastPM's N_e most massive hosts above each edge, N_e = pkdgrav3's count above it
    o = np.lexsort((F['id'], -F['lm']))
    rank = np.empty(len(o), np.int64)
    rank[o] = np.arange(len(o))
    ne = [int((P['lm'] >= x).sum()) for x in e]
    fe = [float(F['lm'][o[n - 1]]) if 0 < n <= len(o) else float('nan') for n in ne]
    sa = []
    for i, (lo, hi) in enumerate(zip(e[:-1], e[1:])):
        sa.append(('%.1f-%.1f' % (lo, hi), (rank >= ne[i + 1]) & (rank < ne[i]), (P['lm'] >= lo) & (P['lm'] < hi)))
    out['am'] = (sa, dict(F=fe, P=e.tolist(), counts=ne))
    return out


# ---------------------------------------------------------------------------------------------- one output
def one_binning(F, P, MF, MP, bins, S, workers):
    keys, samples = [], {'F:m': MF, 'P:m': MP}
    nF, nP = {}, {}
    for name, mF, mP in bins:
        if mF.sum() < NMIN or mP.sum() < NMIN:
            continue
        keys.append(name)
        samples['F:' + name] = Sample(F['pos'][mF], S, workers)
        samples['P:' + name] = Sample(P['pos'][mP], S, workers)
        nF[name], nP[name] = int(mF.sum()), int(mP.sum())
    pairs = {'F:m:m': ('F:m', 'F:m'), 'P:m:m': ('P:m', 'P:m'), 'FP:m': ('F:m', 'P:m')}
    for i, a in enumerate(keys):
        pairs['FP:%s' % a] = ('F:' + a, 'P:' + a)
        for c in ('F', 'P'):
            pairs['%s:%s:m' % (c, a)] = ('%s:%s' % (c, a), '%s:m' % c)
            for b in keys[i:]:
                pairs['%s:%s:%s' % (c, a, b)] = ('%s:%s' % (c, a), '%s:%s' % (c, b))
    sp = spectra(samples, pairs, S)
    for c in ('F', 'P'):
        sp['%s:m:m' % c] = sp['%s:m:m' % c] - noise(samples['%s:m' % c], S)
        for a in keys:
            raw = sp['%s:%s:%s' % (c, a, a)]
            sp['raw%s:%s' % (c, a)] = raw
            sp['%s:%s:%s' % (c, a, a)] = raw - noise(samples['%s:%s' % (c, a)], S)
    return dict(keys=keys, nF=nF, nP=nP, summary=summarize(sp, keys, S),
                spectra={nm: P.tolist() for nm, P in sp.items()})


def one_snap(snap, S):
    t0 = time.time()
    step, zz = A.stepmap[snap]
    F = read_hosts(A.fpm_pq, snap, True)
    P = read_hosts(A.pkd_pq, snap, False)
    xf, xp = read_matter(step)
    MF, MP = Sample(xf, S, A.workers), Sample(xp, S, A.workers)
    del xf, xp
    t1 = time.time()
    res = dict(snap=snap, step=step, z=zz, hosts_F=len(F['lm']), hosts_P=len(P['lm']), npart=MF.N,
               k=S.k.tolist(), nmodes=S.nmodes.tolist(), shape=S.shape.tolist(), binnings={})
    for name, (bins, info) in bins_of(F, P).items():
        r = one_binning(F, P, MF, MP, bins, S, A.workers)
        r['edges'] = info
        res['binnings'][name] = r
    res['t_s'] = dict(read_and_matter=round(t1 - t0, 1), total=round(time.time() - t0, 1))
    print('output %d (z = %.3f) done in %.0f s' % (snap, zz, time.time() - t0), flush=True)
    return res


def report(res):
    L = ['# FastPM / pkdgrav3 host spectra in mass bins; value +- octant-jackknife error, per k band (h/Mpc)']
    for r in res:
        for bn, B in r['binnings'].items():
            L.append('=== output %d (z = %.3f), binning %s; hosts F/P per bin: %s' % (
                r['snap'], r['z'], bn, ' '.join('%s %d/%d' % (k, B['nF'][k], B['nP'][k]) for k in B['keys'])))
            if bn == 'am':
                L.append('    FastPM log Mvir at the pkdgrav3 edges: ' + ' '.join(
                    '%.1f->%.3f' % (p, f) for p, f in zip(B['edges']['P'], B['edges']['F'])))
            for q, lab in (('auto_ratio', 'auto P_ii F/P (noise removed)'), ('raw_ratio', 'auto P_ii F/P (raw)'),
                           ('bias_ratio', 'b F/P from P_hm/P_mm'), ('r_FP', 'r of F and P hosts (raw)')):
                L.append('  %s' % lab)
                for k in B['keys']:
                    L.append('    %-9s ' % k + '  '.join('%.3f+-%.3f' % tuple(B['summary'][bd][q][k])
                                                       for bd in B['summary']))
            L.append('  cross P_ij F/P, adjacent bins and with the lowest bin   [det = cross / sqrt(auto_i auto_j)]')
            ks = B['keys']
            pairs = sorted(set([(ks[i], ks[i + 1]) for i in range(len(ks) - 1)] +
                               [(ks[0], ks[j]) for j in range(2, len(ks))]), key=lambda p: (ks.index(p[0]),
                                                                                           ks.index(p[1])))
            for a, b in pairs:
                key = '%s|%s' % (a, b)
                L.append('    %-19s ' % key + '  '.join(
                    '%.3f+-%.3f [%.3f]' % (*B['summary'][bd]['cross_ratio'][key], B['summary'][bd]['det'][key][0])
                    for bd in B['summary']))
    return '\n'.join(L)


# ---------------------------------------------------------------------------------------------- self test
def selftest():
    """synthetic checks: CIC against meshpk.cic, sub-cube power against meshpk.Binner, the jackknife windowing on a
    lognormal field (identical catalogues give ratio 1 with zero error; a diluted copy keeps the ratio within errors)"""
    rng = np.random.default_rng(3)
    L, Ng = 200.0, 128
    edges = meshpk.edges_lin_log(L, 0.3, 1.0, 6)
    S = SubCube(L, Ng, edges)
    pos = rng.uniform(0, L, (20000, 3))
    a, b = cic_counts(pos, L, Ng), meshpk.cic(pos, L, Ng)
    print('cic: max |bincount - meshpk.cic| = %.2e' % np.abs(a - b).max())
    d = meshpk.delta_k(b.copy(), workers=4)
    Bn = meshpk.Binner(L, Ng, edges)
    p1 = Bn.power(d, d)['P0']
    sm = Sample(pos, S, 4)
    p2 = S.power(sm.delta(-1), sm.delta(-1))
    print('sub-cube power / Binner power: max |ratio - 1| = %.2e (nmodes equal: %s)'
          % (np.nanmax(np.abs(p2 / p1 - 1)), np.array_equal(S.nmodes, Bn.geometry()['nmodes'])))
    # lognormal field: points with clustering, noise check on jackknife autos
    g = rng.normal(size=(Ng, Ng, Ng))
    gk = sfft.rfftn(g)
    kk = np.sqrt(sum(np.meshgrid(*(np.fft.fftfreq(Ng) * Ng,) * 2, np.fft.rfftfreq(Ng) * Ng, indexing='ij')[i] ** 2
                     for i in range(3))) * 2 * np.pi / L
    with np.errstate(divide='ignore'):
        gk *= np.where(kk > 0, (kk / 0.1) ** -0.9 * np.exp(-(kk / 1.5) ** 2), 0)
    f = sfft.irfftn(gk, s=g.shape)
    f *= 0.8 / f.std()
    dens = np.exp(f - 0.32)
    lam = dens / dens.sum() * 300000
    cnt = rng.poisson(lam)
    cells = np.repeat(np.arange(Ng ** 3), cnt.ravel())
    ijk = np.stack(np.unravel_index(cells, (Ng,) * 3), 1)
    pts = (ijk + rng.uniform(0, 1, ijk.shape)) * (L / Ng)
    keep = rng.uniform(size=len(pts)) < 0.5
    samples = {'a': Sample(pts, S, 4), 'b': Sample(pts.copy(), S, 4), 'c': Sample(pts[keep], S, 4)}
    sp = spectra(samples, {'aa': ('a', 'a'), 'bb': ('b', 'b'), 'cc': ('c', 'c'), 'ac': ('a', 'c')}, S)
    for nm in ('aa', 'bb', 'cc'):
        sp[nm] = sp[nm] - noise(samples[nm[0]], S)
    for lo, hi in BANDS:
        r_same = jk(band(sp['aa'], S, lo, hi) / band(sp['bb'], S, lo, hi))
        r_dil = jk(band(sp['cc'], S, lo, hi) / band(sp['aa'], S, lo, hi))
        r_x = jk(band(sp['ac'], S, lo, hi) / band(sp['aa'], S, lo, hi))
        full_jk = [jk(band(sp['aa'], S, lo, hi) / band(sp['aa'][:1].repeat(NJ + 1, 0), S, lo, hi))[0]]
        print('band %g-%g: identical %.4f+-%.4f; half-diluted auto/auto %.4f+-%.4f; cross/auto %.4f+-%.4f; '
              'jackknife mean / full %.4f' % (lo, hi, *r_same, *r_dil, *r_x,
                                              np.mean(band(sp['aa'], S, lo, hi)[1:]) / band(sp['aa'], S, lo, hi)[0]))
        del full_jk
    # calibration of the jackknife errors: independent random halves of the same points; the scatter of the
    # ratio over the draws against the mean jackknife error
    R = {bd: [] for bd in BANDS}
    for it in range(16):
        keep = rng.uniform(size=len(pts)) < 0.5
        sc = Sample(pts[keep], S, 4)
        smp = {'a': samples['a'], 'c': sc}
        q = spectra(smp, {'aa': ('a', 'a'), 'cc': ('c', 'c')}, S)
        q['aa'] = q['aa'] - noise(samples['a'], S)
        q['cc'] = q['cc'] - noise(sc, S)
        for lo, hi in BANDS:
            R[(lo, hi)].append(jk(band(q['cc'], S, lo, hi) / band(q['aa'], S, lo, hi)))
    for bd, v in R.items():
        v = np.array(v)
        print('band %g-%g: 16 random halves: ratio mean %.4f, scatter %.4f, mean jackknife error %.4f'
              % (bd[0], bd[1], v[:, 0].mean(), v[:, 0].std(ddof=1), v[:, 1].mean()))


def main():
    global A
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--pp')
    ap.add_argument('--fpm-pq')
    ap.add_argument('--pkd-pq')
    ap.add_argument('--fpm-pkc')
    ap.add_argument('--pkd-pkc')
    ap.add_argument('--steps', help='output_steps.txt of the pkdgrav3 run (output = data line - 1)')
    ap.add_argument('--fmass', help='directory of out_<snap>_Mcam.npy [and out_<snap>_host.npy] (halo_cmp_pq.py)')
    ap.add_argument('--snaps', default='100,90,80,70,60,52,40,30,20,10')
    ap.add_argument('--box', type=float, default=200.0)
    ap.add_argument('--ng', type=int, default=512)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out')
    A = ap.parse_args()
    if A.selftest:
        return selftest()
    for k in ('pp', 'fpm_pq', 'pkd_pq', 'fpm_pkc', 'pkd_pkc', 'steps', 'out'):
        if getattr(A, k) is None:
            ap.error('--%s is required' % k.replace('_', '-'))
    sys.path.insert(0, A.pp)
    rows = [ln.split() for ln in open(A.steps) if ln.strip() and not ln.startswith('#')]
    A.stepmap = {i: (int(r[0]), float(r[2])) for i, r in enumerate(rows)}
    S = SubCube(A.box, A.ng, meshpk.edges_lin_log(A.box, 0.3, 1.0, 6))
    res = []
    for s in [int(x) for x in A.snaps.split(',')]:
        res.append(one_snap(s, S))
        with open(A.out + '.json', 'w') as f:
            json.dump(dict(snaps=res, MEDGES=MEDGES, BANDS=BANDS, NMIN=NMIN, njack=NJ, fmass=A.fmass,
                           fpm_pq=A.fpm_pq), f)
    txt = report(res)
    open(A.out + '.txt', 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
