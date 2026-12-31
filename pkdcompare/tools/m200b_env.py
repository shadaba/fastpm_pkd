#!/usr/bin/env python3
"""Does the M200b recipe of fpm_hod_halos.py (median log M200b/Mvir at fixed log Mvir and log c, from another
realisation) lose a dependence on environment? On the pkdgrav3 hosts of the run under test, the residual
d = log10 M200b_Rockstar - log10 M200b_recipe is binned in Mvir and, within each bin, in quartiles of the host's
b1 (production basic table) and of T/|U|; also the fraction of hosts with |d| > 0.02 dex and the b1 mean of the
hosts with d < -0.02 and d > +0.02.

  m200b_env.py --pkd-pq DIR --cal-json m200b_82.json --snap 82 [--out m200b_env.json]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpm_hod_halos as fh  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkd-pq', required=True)
    ap.add_argument('--cal-json', required=True)
    ap.add_argument('--snap', type=int, default=82)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    cols = ['pid', 'Mvir', 'Rvir', 'rs', 'M200b', 'b1', 'T/|U|']
    t = pq.read_table(os.path.join(a.pkd_pq, 'out_%d_basic.parquet' % a.snap), columns=cols)
    T = {c: t.column(c).to_numpy() for c in cols}
    s = (T['pid'] == -1) & (T['Mvir'] > 0) & (T['M200b'] > 0) & (T['rs'] > 0)
    lm = np.log10(T['Mvir'][s].astype(float))
    lc = np.log10(T['Rvir'][s] / T['rs'][s])
    C = json.load(open(a.cal_json))
    Gf = np.asarray(C['g_cal'])
    d = np.log10(T['M200b'][s].astype(float)) - (lm + fh.apply_g(Gf, lm, lc))
    b1, tu = T['b1'][s].astype(float), T['T/|U|'][s].astype(float)
    out = []
    print('per log Mvir bin: n, median d, fraction |d|>0.02; median d in quartiles of b1 and of T/|U| (low -> high); '
          'mean b1 of hosts with d<-0.02, |d|<0.02, d>0.02')
    for lo in (11.0, 11.5, 12.0, 12.5, 13.0, 13.5):
        hi = lo + 0.5 if lo < 13.5 else 15.5
        m = (lm >= lo) & (lm < hi)
        dd, bb, uu = d[m], b1[m], tu[m]
        qb = np.quantile(bb, [0.25, 0.5, 0.75])
        qu = np.quantile(uu, [0.25, 0.5, 0.75])
        ib, iu = np.searchsorted(qb, bb), np.searchsorted(qu, uu)
        mb = [float(np.median(dd[ib == j])) for j in range(4)]
        mu = [float(np.median(dd[iu == j])) for j in range(4)]
        lo_, mid, hi_ = dd < -0.02, np.abs(dd) <= 0.02, dd > 0.02
        r = dict(lo=lo, hi=hi, n=int(m.sum()), med=float(np.median(dd)), tail=float((~mid).mean()),
                 b1_quart=mb, tu_quart=mu, b1_low=float(bb[lo_].mean()) if lo_.any() else None,
                 b1_mid=float(bb[mid].mean()), b1_high=float(bb[hi_].mean()) if hi_.any() else None,
                 frac_low=float(lo_.mean()), frac_high=float(hi_.mean()))
        out.append(r)
        print('  %.1f-%.1f n %7d med %+.4f tail %.3f (low %.3f high %.3f) | b1 q: %s | T/U q: %s | b1 of d<-.02 %s, '
              'mid %.3f, d>.02 %s' % (lo, hi, r['n'], r['med'], r['tail'], r['frac_low'], r['frac_high'],
                                       ' '.join('%+.4f' % x for x in mb), ' '.join('%+.4f' % x for x in mu),
                                       '%.3f' % r['b1_low'] if r['b1_low'] is not None else '-', r['b1_mid'],
                                       '%.3f' % r['b1_high'] if r['b1_high'] is not None else '-'))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(out, f)


if __name__ == '__main__':
    main()
