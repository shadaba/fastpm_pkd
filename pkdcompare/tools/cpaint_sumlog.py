#!/usr/bin/env python
"""Summarise cpaint_test.py logs made with --draws N (N = 20 by default) from their per-output rows: plain and
inverse-draw-variance weighted mean of the b1-split offset (painted - pkdgrav3), weighted offset per Mvir bin, the
mean predictive z = offset / (draw rms sqrt(1 + 1/N)), and the predictive chi2 in total and at z < 1.3 / z > 1.3.
Values are re-read from the printed rows (two decimals), so chi2 agrees with the log's own line to ~1 %.

usage: cpaint_sumlog.py [--draws 20] test_*.log
"""
import re
import sys
import numpy as np

ROW = re.compile(r'\[(\d+\.\d),(\d+\.\d)\)\s+\d+/\s*\d+ \| [\d.]+/[\d.]+ \| [\d.]+/[\d.]+ \| '
                 r'([+-][\d.]+)\+-([\d.]+) / ([+-][\d.]+)\+-([\d.]+) \(([\d.]+)\)')
ZED = re.compile(r'\(z = ([\d.]+)\)')
args = sys.argv[1:]
N = 20
if args and args[0] == '--draws':
    N, args = int(args[1]), args[2:]
print('%-24s %7s %7s | %-27s | %6s %6s | %6s %6s' % ('log', 'mean', 'wmean', 'wmean per bin (10.5 .. 12)', '<z>',
                                                    'chi2', 'z<1.3', 'z>1.3'))
for f in args:
    rows, z = [], None
    for line in open(f):
        m = ZED.search(line)
        if m:
            z = float(m.group(1))
        m = ROW.search(line)
        if m:
            lo, hi, sk, ek, sf, ef, dr = (float(x) for x in m.groups())
            rows.append((z, lo, sf - sk, dr))
    if not rows:
        continue
    R = np.array(rows)
    d, dr = R[:, 2], R[:, 3]
    w = 1 / dr**2
    zz = d / (dr * np.sqrt(1 + 1.0 / N))
    per = ' '.join('%+.3f' % (np.sum((w * d)[R[:, 1] == lo]) / np.sum(w[R[:, 1] == lo])) for lo in (10.5, 11.0, 11.5, 12.0))
    lz = R[:, 0] < 1.3
    name = f.split('/')[-1].replace('test_', '').replace('.log', '')
    print('%-24s %+7.3f %+7.3f | %s | %+6.2f %6.1f | %6.1f %6.1f' % (name, d.mean(), np.sum(w * d) / np.sum(w), per,
                                                                    zz.mean(), np.sum(zz**2), np.sum(zz[lz]**2), np.sum(zz[~lz]**2)))
