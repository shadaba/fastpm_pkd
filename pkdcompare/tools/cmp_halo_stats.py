#!/usr/bin/env python3
"""Compare halo_otf output directories with a reference statistically, for runs that are not the same byte for byte.

Two FastPM runs that differ only by rounding (another domain decomposition, an arithmetic change at the last bit)
find the same halos, with small differences that grow by chaos. For each test directory and each output
out_<s>.fofso this reports, against the reference:
  ident   the fraction of reference halos with >= NMIN particles found in the test with the same Nfof, x, y, z and
          Mvir, bit for bit;
  match   the fraction of reference halos with >= NMIN particles that have a mutual nearest neighbour in the test,
          within DMAX and a factor 2 in Mfof (periodic box);
  dlogM   median and rms of log10(Mvir_test / Mvir_ref) over the matched halos (Mvir > 0 in both);
  dx      rms distance of the matched halos [kpc/h];
  hmf     the largest |N_test / N_ref - 1| over bins of 0.25 in log10 Mvir with N_ref >= 100, and its bin.

    cmp_halo_stats.py --box 50 REF TEST [TEST ...] [--outputs 100,80,...] [--a outputs_a.txt] [--nmin 100]

Prints one table per test directory and a last line with the largest values over the outputs.
"""
import argparse, glob, os, re, sys
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cmp_halo_sets import read  # noqa: E402


def outputs_of(d):
    return sorted(int(re.search(r'out_(\d+)\.fofso$', f).group(1)) for f in glob.glob(os.path.join(d, 'out_*.fofso')))


def compare(R, T, box, nmin, dmax):
    r = R[R['Nfof'] >= nmin]
    t = T[T['Nfof'] >= nmin // 2]
    out = {'n_ref': len(r), 'n_test': int((T['Nfof'] >= nmin).sum())}
    # bit-identical halos: the same Nfof, x, y, z, Mvir
    key = lambda X: np.rec.fromarrays([X['Nfof'], X['x'].view('<i4'), X['y'].view('<i4'), X['z'].view('<i4'),
                                       X['Mvir'].view('<i4')])
    kr, kt = key(r), key(T[T['Nfof'] >= nmin])
    out['ident'] = np.isin(kr, kt).mean() if len(kr) else np.nan
    # mutual nearest neighbours
    pr = np.stack([r['x'], r['y'], r['z']], 1).astype(np.float64) % box
    pt = np.stack([t['x'], t['y'], t['z']], 1).astype(np.float64) % box
    if len(pr) == 0 or len(pt) == 0:
        out.update(match=np.nan, dlogm_med=np.nan, dlogm_rms=np.nan, dx_rms=np.nan)
    else:
        dr, it = cKDTree(pt, boxsize=box).query(pr)
        _, ir = cKDTree(pr, boxsize=box).query(pt)
        mutual = ir[it] == np.arange(len(pr))
        q = np.log10(np.maximum(t['Mfof'][it], 1e-30) / np.maximum(r['Mfof'], 1e-30))
        ok = mutual & (dr < dmax) & (np.abs(q) < np.log10(2))
        out['match'] = ok.mean()
        mv = ok & (r['Mvir'] > 0) & (t['Mvir'][it] > 0)
        dm = np.log10(t['Mvir'][it][mv] / r['Mvir'][mv])
        out['dlogm_med'] = np.median(dm) if len(dm) else np.nan
        out['dlogm_rms'] = np.sqrt(np.mean(dm ** 2)) if len(dm) else np.nan
        out['dx_rms'] = 1e3 * np.sqrt(np.mean(dr[ok] ** 2)) if ok.any() else np.nan
    # mass function in 0.25 dex bins of Mvir, all halos (>= 20 particles)
    edges = np.arange(8.0, 16.01, 0.25)
    nr, _ = np.histogram(np.log10(R['Mvir'][R['Mvir'] > 0]), edges)
    nt, _ = np.histogram(np.log10(T['Mvir'][T['Mvir'] > 0]), edges)
    good = nr >= 100
    if good.any():
        g = np.flatnonzero(good)
        dev = np.abs(nt[g] / nr[g] - 1)
        j = g[int(np.argmax(dev))]
        out['hmf'] = dev.max()
        out['hmf_bin'] = '%.2f' % (edges[j] + 0.125)
    else:
        out['hmf'], out['hmf_bin'] = np.nan, '-'
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ref')
    ap.add_argument('tests', nargs='+')
    ap.add_argument('--box', type=float, required=True, help='box size [Mpc/h]')
    ap.add_argument('--outputs', default='', help='output numbers, comma separated (default: all of the reference)')
    ap.add_argument('--a', default='', help='file of output scale factors, one per line, for the redshift column')
    ap.add_argument('--nmin', type=int, default=100, help='least Nfof of the matched halos (default 100)')
    ap.add_argument('--dmax', type=float, default=0.5, help='largest distance of a match [Mpc/h] (default 0.5)')
    o = ap.parse_args()
    outs = [int(x) for x in o.outputs.split(',')] if o.outputs else outputs_of(o.ref)
    aa = None
    if o.a:
        aa = [float(x) for x in open(o.a) if x.strip() and not x.startswith('#')]
    for test in o.tests:
        print('== %s against %s (box %g, Nfof >= %d, matches within %g Mpc/h and a factor 2 in Mfof)'
              % (test, o.ref, o.box, o.nmin, o.dmax))
        print('%4s %6s %8s %8s %7s %7s %9s %9s %7s %7s %6s' % ('out', 'z', 'n_ref', 'n_test', 'ident', 'match',
              'dlogM_med', 'dlogM_rms', 'dx_rms', 'hmf', 'bin'))
        worst = {'ident': 1.0, 'match': 1.0, 'dlogm_rms': 0.0, 'dx_rms': 0.0, 'hmf': 0.0}
        for s in outs:
            fr, ft = os.path.join(o.ref, 'out_%d.fofso' % s), os.path.join(test, 'out_%d.fofso' % s)
            if not (os.path.exists(fr) and os.path.exists(ft)):
                print('%4d missing' % s)
                continue
            c = compare(read(fr), read(ft), o.box, o.nmin, o.dmax)
            z = '%6.2f' % (1 / aa[s] - 1) if aa and s < len(aa) else '%6s' % '-'
            print('%4d %s %8d %8d %7.4f %7.4f %9.5f %9.5f %7.2f %7.4f %6s' % (s, z, c['n_ref'], c['n_test'], c['ident'],
                  c['match'], c['dlogm_med'], c['dlogm_rms'], c['dx_rms'], c['hmf'], c['hmf_bin']))
            for k in ('ident', 'match'):
                if np.isfinite(c[k]): worst[k] = min(worst[k], c[k])
            for k in ('dlogm_rms', 'dx_rms', 'hmf'):
                if np.isfinite(c[k]): worst[k] = max(worst[k], c[k])
        print('worst over the outputs: ident %.4f match %.4f dlogM_rms %.5f dx_rms %.2f kpc/h hmf %.4f'
              % (worst['ident'], worst['match'], worst['dlogm_rms'], worst['dx_rms'], worst['hmf']))


if __name__ == '__main__':
    main()
