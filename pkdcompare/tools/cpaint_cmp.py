#!/usr/bin/env python
"""Compare normal-score calibrations (cpaint.py, model 'ns') output by output. Per mass centre and calibration:
hosts in the 0.25-dex bin, the variance of the normal score of c explained by the environment (1 - s2, s2mode unit),
the coefficients of the 7 environment normal scores, and the median and 16-84 % half width of log10 c from the
quantile tables.

usage: cpaint_cmp.py CAL1 CAL2 [...] [--snaps 100,52,20] [--masses 10.625,11.125,11.625,12.125,12.625,13.125]
"""
import argparse
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpaint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('cal', nargs='+')
ap.add_argument('--snaps', default='100,52,20')
ap.add_argument('--masses', default='10.625,11.125,11.625,12.125,12.625,13.125')
a = ap.parse_args()
CAL = [(os.path.basename(p).replace('.json', ''), cpaint.load(p)) for p in a.cal]
MS = [float(v) for v in a.masses.split(',')]
w = max(len(n) for n, _ in CAL)
for s in (int(v) for v in a.snaps.split(',')):
    print('\n== output %d (z = %.3f): per log10 Mvir centre and calibration: hosts in bin | 1 - s2 | coefficients of '
          'z(%s) | median log c, 16-84%% half width' % (s, cpaint.model_for(CAL[0][1], s)['z'], ', '.join(cpaint.ENV)))
    for lm in MS:
        ib = int(np.argmin(np.abs(cpaint.NS_CEN - lm)))
        for name, cal in CAL:
            e = cpaint.model_for(cal, s)
            if 'ns' not in e:
                print('  %.3f %-*s  (no normal-score model)' % (lm, w, name))
                continue
            ns = e['ns']
            b = cpaint._interp_coef(np.array([lm]), ns['beta'])[0]
            s2 = float(np.interp(lm, cpaint.NS_CEN, ns['s2']))
            q = [float(cpaint.ns_logc(ns, np.array([lm]), np.array([u]))[0]) for u in (0.16, 0.5, 0.84)]
            print('  %.3f %-*s %8d | %.3f | %s | %.3f %.3f' % (lm, w, name, ns['n'][ib], 1 - s2,
                                                          ' '.join('%+.3f' % x for x in b[1:]), q[1], 0.5 * (q[2] - q[0])))
