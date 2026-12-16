#!/usr/bin/env python3
"""Compare a FastPM snapshot with the matched pkdgrav3 snapshot (converted by pkc_to_bigfile.py).

Matter: CIC density on an Ng^3 mesh (window deconvolved), P(k) of both, ratio, cross-correlation
r(k) = P_fp / sqrt(P_f P_p). Halos (if both have FOF output 'LL-0.200' from fastpm-fof): mass functions
and their ratio in bins of particle number.

usage: compare_snap.py <fastpm snap dir> <pkdgrav3 bigfile dir> <out .npz> [Ng]
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bigfile_np import read_block, read_attrs


def cic_k(pos, L, Ng):
    """Fourier transform of the CIC overdensity, window deconvolved."""
    x = pos / (L / Ng)
    i0 = np.floor(x).astype(np.int64)
    f = x - i0
    rho = np.zeros(Ng ** 3)
    for dx in (0, 1):
        wx = f[:, 0] if dx else 1 - f[:, 0]
        ix = (i0[:, 0] + dx) % Ng
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1 - f[:, 1]
            iy = (i0[:, 1] + dy) % Ng
            for dz in (0, 1):
                wz = f[:, 2] if dz else 1 - f[:, 2]
                iz = (i0[:, 2] + dz) % Ng
                rho += np.bincount((ix * Ng + iy) * Ng + iz, weights=wx * wy * wz, minlength=Ng ** 3)
    rho = rho.reshape(Ng, Ng, Ng)
    rho /= rho.mean()
    dk = np.fft.rfftn(rho - 1)
    k = np.fft.fftfreq(Ng) * Ng
    kz = np.fft.rfftfreq(Ng) * Ng
    w = (np.sinc(k / Ng)[:, None, None] * np.sinc(k / Ng)[None, :, None] * np.sinc(kz / Ng)[None, None, :]) ** 2
    return dk / w


def pk_bins(dk1, dk2, L, Ng, nb=40):
    k = np.fft.fftfreq(Ng) * Ng
    kz = np.fft.rfftfreq(Ng) * Ng
    kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)
    wt = np.full(kk.shape, 2.0)
    wt[..., 0] = 1
    if Ng % 2 == 0:
        wt[..., -1] = 1
    edges = np.concatenate([[0.5], np.logspace(np.log10(1.5), np.log10(Ng / 2), nb)])
    ib = np.digitize(kk.ravel(), edges) - 1
    ok = (ib >= 0) & (ib < nb)
    norm = L ** 3 / Ng ** 6
    def avg(v):
        s = np.bincount(ib[ok], weights=(v * wt).ravel()[ok], minlength=nb)
        n = np.bincount(ib[ok], weights=wt.ravel()[ok], minlength=nb)
        return s / np.maximum(n, 1), n
    p12, n = avg(np.real(dk1 * np.conj(dk2)))
    kmean, _ = avg(kk)
    return kmean * 2 * np.pi / L, p12 * norm, n


def read_snap(d):
    pos = read_block(os.path.join(d, '1/Position')).astype('f8')
    a = read_attrs(os.path.join(d, 'Header'))
    L = float(a['BoxSize'].strip('[] ').split()[0])
    return pos, L


def halo_counts(d, edges):
    p = os.path.join(d, 'LL-0.200', 'Length')
    if not os.path.exists(p):
        return None
    n = read_block(p)
    return np.histogram(n, edges)[0]


def main():
    fdir, pdir, out = sys.argv[1:4]
    Ng = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    pf, L = read_snap(fdir)
    pp, _ = read_snap(pdir)
    df = cic_k(pf, L, Ng)
    dp = cic_k(pp, L, Ng)
    k, Pff, n = pk_bins(df, df, L, Ng)
    _, Ppp, _ = pk_bins(dp, dp, L, Ng)
    _, Pfp, _ = pk_bins(df, dp, L, Ng)
    sn = L ** 3 / len(pp)
    r = Pfp / np.sqrt(Pff * Ppp)
    edges = np.unique(np.round(np.logspace(np.log10(20), 6, 25))).astype(int)
    hf, hp = halo_counts(fdir, edges), halo_counts(pdir, edges)
    np.savez(out, k=k, Pff=Pff, Ppp=Ppp, Pfp=Pfp, nmodes=n, shot=sn, r=r, nedges=edges,
             hf=hf if hf is not None else [], hp=hp if hp is not None else [])
    print('# k[h/Mpc]  P_fastpm/P_pkd  r(k)   (shot noise %.3g)' % sn)
    for i in range(len(k)):
        if n[i] > 0:
            print('%8.4f  %8.4f  %8.5f' % (k[i], Pff[i] / Ppp[i], r[i]))
    if hf is not None and hp is not None:
        print('# Npart range   N_halo fastpm   pkd   ratio')
        for i in range(len(hf)):
            if hp[i] > 0:
                print('%7d-%-7d %7d %7d  %.3f' % (edges[i], edges[i + 1], hf[i], hp[i], hf[i] / hp[i]))


if __name__ == '__main__':
    main()
