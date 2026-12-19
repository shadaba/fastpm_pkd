#!/usr/bin/env python
"""Summarise cpaint_test.py logs made with --draws N: plain and inverse-draw-variance weighted mean of the b1-split
offset (painted - pkdgrav3), the weighted offset per Mvir bin, the mean predictive z = offset / (draw rms
sqrt(1 + 1/N)), the predictive chi2 in total and at z < 1.3 / z > 1.3, and the median log c offset (mean / rms).
Values come from the log's own summary lines (full precision). Logs without them (older cpaint_test.py) are
re-read from the per-output rows, which have two or three decimals: with the small draw rms of large boxes
(0.01) that rounding changes chi2 by tens of percent.

usage: cpaint_sumlog.py [--draws 20] test_*.log
"""
import re
import sys
import numpy as np

ROW = re.compile(r'\[(\d+\.\d),(\d+\.\d)\)\s+\d+/\s*\d+ \| [\d.]+/[\d.]+ \| [\d.]+/[\d.]+ \| '
                 r'([+-][\d.]+)\+-([\d.]+) / ([+-][\d.]+)\+-([\d.]+) \(([\d.]+)\)')
ZED = re.compile(r'\(z = ([\d.]+)\)')
NUM = r'([+-]?[\d.]+)'
L_PLAIN = re.compile(r'^b1 split painted - pkdgrav3: mean ' + NUM + r' over (\d+) values')
L_PRED = re.compile(r'^b1 split, predictive check .*: chi2 ' + NUM + r' for (\d+) values')
L_W = re.compile(r'^b1 split painted - pkdgrav3 weighted by 1 / draw variance: mean ' + NUM + r'; per bin: (.*); '
                 r'mean z ' + NUM + r'; chi2 at z < 1.3: ' + NUM + r' for \d+ values, at z > 1.3: ' + NUM)
L_MED = re.compile(r'^median log c, painted - pkdgrav3, all outputs and bins: mean ' + NUM + r', rms ' + NUM)
BIN = re.compile(r'\[(\d+\.\d),(\d+\.\d)\) ' + NUM)
args = sys.argv[1:]
N = 20
if args and args[0] == '--draws':
    N, args = int(args[1]), args[2:]
print('%-18s %3s %7s %7s | %-41s | %6s %6s | %6s %6s | %s' % (
    'log', 'n', 'mean', 'wmean', 'wmean per bin [10.5,11) [11,11.5) .. [13,15)', '<z>', 'chi2', 'z<1.3', 'z>1.3',
    'median offset mean/rms'))
for f in args:
    rows, z, d = [], None, {}
    for line in open(f):
        m = ZED.search(line)
        if m:
            z = float(m.group(1))
        m = ROW.search(line)
        if m:
            lo, hi, sk, ek, sf, ef, dr = (float(x) for x in m.groups())
            rows.append((z, lo, sf - sk, dr))
        for key, rx in (('plain', L_PLAIN), ('pred', L_PRED), ('w', L_W), ('med', L_MED)):
            m = rx.search(line)
            if m:
                d[key] = m.groups()
    name = f.split('/')[-1].replace('test_', '').replace('.log', '')
    med = '%+.3f / %.3f' % tuple(float(x) for x in d['med']) if 'med' in d else ''
    if 'w' in d and 'pred' in d and 'plain' in d:
        per = ' '.join('%+.3f' % float(v) for _, _, v in BIN.findall(d['w'][1]))
        print('%-18s %3d %+7.3f %+7.3f | %-41s | %+6.2f %6.1f | %6.1f %6.1f | %s' % (
            name, int(d['pred'][1]), float(d['plain'][0]), float(d['w'][0]), per, float(d['w'][2]),
            float(d['pred'][0]), float(d['w'][3]), float(d['w'][4]), med))
        continue
    if not rows:
        continue
    R = np.array(rows)
    dd, dr = R[:, 2], R[:, 3]
    w = 1 / dr**2
    zz = dd / (dr * np.sqrt(1 + 1.0 / N))
    per = ' '.join('%+.3f' % (np.sum((w * dd)[R[:, 1] == lo]) / np.sum(w[R[:, 1] == lo])) for lo in np.unique(R[:, 1]))
    lz = R[:, 0] < 1.3
    print('%-18s %3d %+7.3f %+7.3f | %-41s | %+6.2f %6.1f | %6.1f %6.1f | %s (from rows)' % (
        name, len(R), dd.mean(), np.sum(w * dd) / np.sum(w), per, zz.mean(), np.sum(zz**2), np.sum(zz[lz]**2),
        np.sum(zz[~lz]**2), med))
