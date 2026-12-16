#!/usr/bin/env python3
"""Halo clustering per mass bin, FastPM vs matched pkdgrav3 (both with fastpm-fof 'LL-0.200').

For each bin in particle number: halo auto power of each code, halo-matter cross power of each code
(with its own matter field), and the cross power between FastPM and pkdgrav3 halos.
Derived: bias b = P_hm / P_mm per code, b_fastpm / b_pkd, and r_hh = P_fp / sqrt(P_ff P_pp)
(halo P(k) include shot noise; r_hh therefore < 1 even for identical clustering).

usage: compare_halos.py <fastpm snap dir> <pkdgrav3 bigfile dir> <out .npz> [Ng=128]
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bigfile_np import read_block
from compare_snap import cic_k, pk_bins, read_snap

NBINS = [(20, 50), (50, 150), (150, 500), (500, 2000), (2000, 10 ** 9)]


def halos(d):
    L = read_block(os.path.join(d, 'LL-0.200', 'Length'))
    x = read_block(os.path.join(d, 'LL-0.200', 'Position')).astype('f8')
    return L, x


def main():
    fdir, pdir, out = sys.argv[1:4]
    Ng = int(sys.argv[4]) if len(sys.argv) > 4 else 128
    pf, Lbox = read_snap(fdir)
    pp, _ = read_snap(pdir)
    mf, mp = cic_k(pf % Lbox, Lbox, Ng), cic_k(pp % Lbox, Lbox, Ng)
    del pf, pp
    k, Pmm_f, nm = pk_bins(mf, mf, Lbox, Ng, nb=20)
    _, Pmm_p, _ = pk_bins(mp, mp, Lbox, Ng, nb=20)
    nf, xf = halos(fdir)
    np_, xp = halos(pdir)
    res = dict(k=k, nmodes=nm, Pmm_f=Pmm_f, Pmm_p=Pmm_p, bins=np.array(NBINS))
    print('# Npart bin   N_f    N_p   | k<0.6 h/Mpc: b_f/b_p  r_hh(f,p)  | k=0.6-2: b_f/b_p  r_hh')
    lo_k, mid_k = (k < 0.6) & (nm > 0), (k >= 0.6) & (k < 2) & (nm > 0)
    for j, (a, b) in enumerate(NBINS):
        sf = (nf >= a) & (nf < b)
        sp = (np_ >= a) & (np_ < b)
        Nf, Np = int(sf.sum()), int(sp.sum())
        if Nf < 50 or Np < 50:
            print('%5d-%-6d %6d %6d   (too few halos)' % (a, min(b, 99999999), Nf, Np))
            continue
        hf, hp = cic_k(xf[sf] % Lbox, Lbox, Ng), cic_k(xp[sp] % Lbox, Lbox, Ng)
        _, Pff, _ = pk_bins(hf, hf, Lbox, Ng, nb=20)
        _, Ppp, _ = pk_bins(hp, hp, Lbox, Ng, nb=20)
        _, Pfp, _ = pk_bins(hf, hp, Lbox, Ng, nb=20)
        _, Phm_f, _ = pk_bins(hf, mf, Lbox, Ng, nb=20)
        _, Phm_p, _ = pk_bins(hp, mp, Lbox, Ng, nb=20)
        bf, bp = Phm_f / Pmm_f, Phm_p / Pmm_p
        rhh = Pfp / np.sqrt(Pff * Ppp)
        res.update({'N%d_f' % j: Nf, 'N%d_p' % j: Np, 'Pff%d' % j: Pff, 'Ppp%d' % j: Ppp, 'Pfp%d' % j: Pfp,
                    'Phmf%d' % j: Phm_f, 'Phmp%d' % j: Phm_p})
        w = lambda s, v: np.sum(v[s] * nm[s]) / np.sum(nm[s])
        print('%5d-%-6d %6d %6d   %8.3f  %8.3f     %8.3f  %8.3f' % (
            a, min(b, 99999999), Nf, Np, w(lo_k, bf) / w(lo_k, bp), w(lo_k, rhh),
            w(mid_k, bf) / w(mid_k, bp), w(mid_k, rhh)))
    np.savez(out, **res)


if __name__ == '__main__':
    main()
