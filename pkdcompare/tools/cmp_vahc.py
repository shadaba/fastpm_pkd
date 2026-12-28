#!/usr/bin/env python3
"""Compare two halo_otf output directories table by table, for a change that should reproduce the fields to rounding.

For every out_<snap>.<ext> of A (ext fofso, links, vahc, vpot, tens): byte identity with B, and for a table that differs,
per column: the largest |B - A| over the halos matched by haloID, that difference over the column rms in A, the
number of halos whose values differ, and NaN mismatches. A column group summary (by name prefix) follows per table.

    python3 cmp_vahc.py --pp <sahyadri post-process dir> A/halos B/halos [--tol 1e-4] [--json out.json]

--tol: a table "passes" when every float column has max|B - A| / rms(A) <= tol and no NaN mismatch (integer columns
must match exactly). Exit status 0 if all tables pass, 1 otherwise.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np


def md5(fn):
    h = hashlib.md5()
    with open(fn, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def group(name):
    """column group: the name without its scale suffix (lam1_R2R200b -> lam1)"""
    return re.split(r'_R|_[0-9]', name, maxsplit=1)[0]


def compare(fa, fb, hti, tol):
    ra, rb = hti.read_records(fa), hti.read_records(fb)
    out = dict(rows_a=len(ra), rows_b=len(rb), cols={})
    if 'haloID' in ra.dtype.names:
        ia, ib = np.asarray(ra['haloID'], np.int64), np.asarray(rb['haloID'], np.int64)
        common, ja, jb = np.intersect1d(ia, ib, return_indices=True)
        out['matched'] = len(common)
    else:
        n = min(len(ra), len(rb))
        ja = jb = np.arange(n)
        out['matched'] = n
    ok = out['rows_a'] == out['rows_b'] == out['matched']
    for c in ra.dtype.names:
        if c not in rb.dtype.names:
            out['cols'][c] = dict(missing_in_b=True)
            ok = False
            continue
        a, b = np.asarray(ra[c])[ja], np.asarray(rb[c])[jb]
        if a.dtype.kind in 'iub':
            nd = int(np.sum(a != b))
            out['cols'][c] = dict(kind='int', ndiff=nd)
            ok &= nd == 0
            continue
        a, b = a.astype(np.float64), b.astype(np.float64)
        na, nb = np.isnan(a), np.isnan(b)
        nanmis = int(np.sum(na != nb))
        f = ~na & ~nb
        d = np.abs(b[f] - a[f])
        rms = float(np.sqrt(np.mean(a[f] ** 2))) if f.any() else 0.0
        mx = float(d.max()) if d.size else 0.0
        rel = mx / rms if rms > 0 else (0.0 if mx == 0 else np.inf)
        out['cols'][c] = dict(kind='float', max_abs=mx, rms=rms, max_rel_rms=rel, ndiff=int(np.sum(d > 0)),
                              nan_mismatch=nanmis, n=int(f.sum()))
        ok &= nanmis == 0 and rel <= tol
    out['pass'] = bool(ok)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--pp', required=True, help='sahyadri post-process directory (halo_table_io)')
    ap.add_argument('--tol', type=float, default=1e-4)
    ap.add_argument('--json')
    ap.add_argument('--quiet', action='store_true', help='summary lines only')
    A = ap.parse_args()
    sys.path.insert(0, A.pp)
    import halo_table_io as hti

    files = sorted(glob.glob(os.path.join(A.a, 'out_*.*')),
                   key=lambda p: (int(re.search(r'out_(\d+)\.', p).group(1)), p))
    res, allok, nsame = {}, True, 0
    worst = {}
    for fa in files:
        name = os.path.basename(fa)
        fb = os.path.join(A.b, name)
        if not os.path.exists(fb):
            print('%-16s MISSING in B' % name)
            allok = False
            continue
        if md5(fa) == md5(fb):
            nsame += 1
            res[name] = dict(identical=True)
            continue
        r = compare(fa, fb, hti, A.tol)
        res[name] = r
        allok &= r['pass']
        groups = {}
        for c, v in r['cols'].items():
            if v.get('kind') != 'float':
                continue
            g = group(c)
            w = groups.setdefault(g, [0.0, 0.0, 0])
            w[0] = max(w[0], v['max_abs'])
            w[1] = max(w[1], v['max_rel_rms'])
            w[2] += v['nan_mismatch']
            ext = name.split('.')[-1]
            k = (ext, g)
            worst[k] = max(worst.get(k, 0.0), v['max_rel_rms'])
        nint = sum(v.get('ndiff', 0) for v in r['cols'].values() if v.get('kind') == 'int')
        print('%-16s %s  rows %d/%d matched %d  int diffs %d' % (
            name, 'pass' if r['pass'] else 'FAIL', r['rows_a'], r['rows_b'], r['matched'], nint))
        if not A.quiet:
            for g, (mx, rel, nm) in sorted(groups.items()):
                print('    %-12s max|d| %.3g  max|d|/rms %.3g%s' % (g, mx, rel, '  NaN mismatches %d' % nm if nm else ''))
    print('%d of %d files identical; worst max|d|/rms by table and column group:' % (nsame, len(files)))
    for (ext, g), v in sorted(worst.items()):
        print('    %-6s %-12s %.3g' % (ext, g, v))
    print('ALL PASS (tol %g)' % A.tol if allok else 'SOME FAIL (tol %g)' % A.tol)
    if A.json:
        with open(A.json, 'w') as f:
            json.dump(dict(a=A.a, b=A.b, tol=A.tol, files=res, all_pass=bool(allok)), f, indent=1)
    sys.exit(0 if allok else 1)


if __name__ == '__main__':
    main()
