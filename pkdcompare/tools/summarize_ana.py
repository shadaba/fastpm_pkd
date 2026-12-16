#!/usr/bin/env python3
"""Summarise compare_snap.py results (ana/<run>_o<i>.npz) into one table per output.

Columns: P ratio and r(k) at a few k, halo-count ratio in a few particle-number ranges.
usage: summarize_ana.py <ana dir> [summary file with 'name ... wall' columns]
"""
import glob, os, re, sys
import numpy as np

KS = [0.5, 1.0, 2.0, 5.0, 10.0]
NR = [(20, 50), (50, 200), (200, 1000), (1000, 10 ** 7)]
ZOUT = {7: 6.07, 18: 3.11, 27: 2.06, 46: 1.0, 64: 0.5, 100: 0.0}


def interp(k, v, k0):
    return np.interp(np.log(k0), np.log(k), v)


def main():
    d = sys.argv[1]
    files = sorted([f for f in glob.glob(os.path.join(d, "*_o*.npz")) if not f.endswith("_h.npz")])
    rows = {}
    for f in files:
        m = re.match(r'(.*)_o(\d+)\.npz', os.path.basename(f))
        name, o = m.group(1), int(m.group(2))
        z = np.load(f)
        ok = z['nmodes'] > 0
        k, ratio, r = z['k'][ok], (z['Pff'] / z['Ppp'])[ok], z['r'][ok]
        row = ['%.3f' % interp(k, ratio, k0) for k0 in KS] + ['%.4f' % interp(k, r, k0) for k0 in KS]
        e, hf, hp = z['nedges'], z['hf'], z['hp']
        for a, b in NR:
            s = (e[:-1] >= a) & (e[1:] <= b)
            row.append('%.3f' % (hf[s].sum() / max(hp[s].sum(), 1)) if len(hf) and len(hp) else 'nan')
        rows.setdefault(o, []).append((name, row))
    for o in sorted(rows):
        print('\n## output %d (z = %.2f)' % (o, ZOUT.get(o, np.nan)))
        print('%-22s' % 'run' + ''.join('%8s' % ('P%.3g' % k) for k in KS) + ''.join('%8s' % ('r%.3g' % k) for k in KS)
              + ''.join('%9s' % ('n%d-%s' % (a, b if b < 1e6 else '')) for a, b in NR))
        for name, row in sorted(rows[o]):
            print('%-22s' % name + ''.join('%8s' % v for v in row[:10]) + ''.join('%9s' % v for v in row[10:]))


if __name__ == '__main__':
    main()
