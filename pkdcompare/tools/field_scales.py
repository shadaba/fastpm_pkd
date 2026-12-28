#!/usr/bin/env python3
"""Accuracy of reduced value-added field settings (job_fields512.pbs variants) against a reference run of the same
particles and halos: per output and log10 M200b bin, the median and rms of (variant - reference) of

    log10 alpha_n and log10(1 + delta_n) at n = 2, 4, 6, 8 R200b (alpha, delta as cpaint.tidal),
    the eigenvalues at the fixed 2, 3, 5 Mpc/h scales and the Hessian ones (rms over the reference rms),
    b1 and the potential columns (rms over the reference rms),

for all halos above --nmin particles (M200b) that both runs give a value. The .fofso tables of the two runs must be
the same byte for byte (the halos are found before the fields), else the output is skipped; with --match R the
halos are instead matched by centre (nearest within R Mpc/h, periodic, M200b within a factor 1.5; for runs whose
particles differ, e.g. by FFT rounding), and the rows also give log10 M200b (lm200b) and the matched fraction.

    python3 field_scales.py --pp <sahyadri post-process> REF VAR [VAR ...] [--json out.json] [--outs 0,3,6,9] [--match R]

REF, VAR: halo directories (out_<i>.fofso, .vahc, .vpot). Output per variant: one block per output, rows the
quantities, columns the mass bins; '--' where a bin has < 20 halos.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np

EDGES = [9.2, 10.0, 10.5, 11.0, 11.5, 12.0, 13.0, 15.5]   # log10 M200b [Msun/h]
NS = (2, 4, 6, 8)


def md5(fn):
    h = hashlib.md5()
    with open(fn, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def env(v):
    """log10 alpha_n, log10(1 + delta_n) at n R200b, as cpaint.tidal"""
    out = {}
    for n in NS:
        l1, l2, l3 = (np.asarray(v['lam%d_R%dR200b' % (i, n)], float) for i in (1, 2, 3))
        d = l1 + l2 + l3
        q = np.sqrt(0.5 * ((l1 - l2)**2 + (l2 - l3)**2 + (l3 - l1)**2))
        al = np.where(1 + d > 0, q / np.maximum(1 + d, 1e-30), np.nan)
        with np.errstate(divide='ignore', invalid='ignore'):
            out['la%d' % n] = np.log10(al)
            out['ld%d' % n] = np.where(1 + d > 0, np.log10(np.maximum(1 + d, 1e-30)), np.nan)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('ref')
    ap.add_argument('var', nargs='+')
    ap.add_argument('--pp', required=True, help='sahyadri post-process directory (halo_table_io)')
    ap.add_argument('--outs', default=None, help='comma separated output indices (default: all of REF)')
    ap.add_argument('--nmin', type=int, default=20, help='halos with M200b >= nmin particle masses')
    ap.add_argument('--json')
    ap.add_argument('--match', type=float, default=0.0, help='match halos by centre within this distance [Mpc/h]')
    ap.add_argument('--box', type=float, default=50.0, help='box size [Mpc/h] for --match')
    A = ap.parse_args()
    sys.path.insert(0, A.pp)
    import halo_table_io as hti

    outs = sorted(int(re.search(r'out_(\d+)\.fofso', p).group(1)) for p in glob.glob(os.path.join(A.ref, 'out_*.fofso')))
    if A.outs:
        outs = [int(x) for x in A.outs.split(',')]
    res = {}
    for vd in A.var:
        name = os.path.basename(os.path.dirname(os.path.abspath(vd))) if os.path.basename(vd) == 'halos' else vd
        print('=' * 100)
        print('variant %s  against  %s' % (vd, A.ref))
        res[name] = {}
        for s in outs:
            fr, fv = (os.path.join(d, 'out_%d.fofso' % s) for d in (A.ref, vd))
            if not (os.path.exists(fr) and os.path.exists(fv)):
                print('out_%d: missing' % s)
                continue
            same = md5(fr) == md5(fv)
            if not same and A.match <= 0:
                print('out_%d: .fofso differ, skipped' % s)
                continue
            with open(fr, 'rb') as f:
                hdr = f.read(2048).decode('latin-1')
            z = float(re.search(r'z = ([0-9.eE+-]+)', hdr).group(1))
            mp = float(re.search(r'particle mass ([0-9.eE+-]+)', hdr).group(1))
            h = hti.read_records(fr)
            ra, va = hti.read_records(os.path.join(A.ref, 'out_%d.vahc' % s)), hti.read_records(os.path.join(vd, 'out_%d.vahc' % s))
            hid = np.asarray(h['haloID'], np.int64)
            hv = hti.read_records(fv)
            if not (np.array_equal(np.asarray(ra['haloID'], np.int64), hid) and
                    np.array_equal(np.asarray(va['haloID'], np.int64), np.asarray(hv['haloID'], np.int64))):
                print('out_%d: .vahc rows not those of .fofso, skipped' % s)
                continue
            lm = np.log10(np.maximum(np.asarray(h['M200b'], float), 1.0))
            sel = np.asarray(h['M200b'], float) >= A.nmin * mp
            jv = np.arange(len(h))          # row of each reference halo in the variant
            extra = {}
            if not same:
                from scipy.spatial import cKDTree
                box = float(A.box)
                pr = np.stack([np.asarray(h[c], float) for c in 'xyz'], 1) % box
                pv = np.stack([np.asarray(hv[c], float) for c in 'xyz'], 1) % box
                dist, j = cKDTree(pv, boxsize=box).query(pr, distance_upper_bound=A.match)
                ok = np.isfinite(dist)
                j = np.where(ok, j, 0)
                mr = np.asarray(hv['M200b'], float)[j] / np.maximum(np.asarray(h['M200b'], float), 1.0)
                ok &= (mr > 1 / 1.5) & (mr < 1.5)
                print('out_%d: matched by centre within %.3g Mpc/h: %d of %d reference halos >= %d particles (%d variant halos)'
                      % (s, A.match, int(np.sum(ok & sel)), int(sel.sum()), A.nmin, len(hv)))
                sel &= ok
                jv = j
                extra['lm200b'] = np.log10(np.maximum(np.asarray(hv['M200b'], float)[jv], 1.0)) - lm
                va = va[jv]
            er, ev = env(ra), env(va)
            ib = np.digitize(lm, EDGES) - 1
            rows = {}
            with np.errstate(invalid='ignore'):
                diffs = {k: ev[k] - er[k] for k in er}
            diffs.update(extra)
            for k in sorted(diffs):
                d = diffs[k]
                line = []
                for b in range(len(EDGES) - 1):
                    m = sel & (ib == b) & np.isfinite(d)
                    line.append((int(m.sum()), float(np.median(d[m])) if m.sum() >= 20 else None,
                                 float(np.sqrt(np.mean(d[m]**2))) if m.sum() >= 20 else None))
                m = sel & np.isfinite(d)
                rows[k] = dict(bins=line, all=(int(m.sum()), float(np.median(d[m])) if m.any() else None,
                                               float(np.sqrt(np.mean(d[m]**2))) if m.any() else None))
            # fixed scales, Hessians, b1: rms difference over the reference rms (selected halos)
            fixed = {}
            for c in ra.dtype.names:
                if c == 'haloID' or 'R200b' in c:
                    continue
                a, b = np.asarray(ra[c], float)[sel], np.asarray(va[c], float)[sel]
                f = np.isfinite(a) & np.isfinite(b)
                if f.sum():
                    rr = np.sqrt(np.mean(a[f]**2))
                    fixed[c] = float(np.sqrt(np.mean((b[f] - a[f])**2)) / rr) if rr > 0 else 0.0
            pf = os.path.join(A.ref, 'out_%d.vpot' % s)
            if os.path.exists(pf) and os.path.exists(os.path.join(vd, 'out_%d.vpot' % s)):
                rp, vp = hti.read_records(pf), hti.read_records(os.path.join(vd, 'out_%d.vpot' % s))
                vp = vp[jv]   # the variant row of each reference halo
                for c in rp.dtype.names:
                    if not c.startswith('phi_R'):
                        continue
                    a, b = np.asarray(rp[c], float)[sel], np.asarray(vp[c], float)[sel]
                    f = np.isfinite(a) & np.isfinite(b)
                    if f.sum():
                        rr = np.sqrt(np.mean(a[f]**2))
                        fixed[c] = float(np.sqrt(np.mean((b[f] - a[f])**2)) / rr) if rr > 0 else 0.0
            res[name][s] = dict(z=z, n=int(sel.sum()), env=rows, fixed=fixed)
            print('out_%d  z = %.3f  %d halos >= %d particles; median / rms of (variant - reference) [dex], by log10 M200b'
                  % (s, z, sel.sum(), A.nmin))
            print('  %-5s ' % '' + ''.join('%-17s' % ('[%.1f,%.1f)' % (EDGES[b], EDGES[b + 1])) for b in range(len(EDGES) - 1))
                  + 'all')
            for k in sorted(rows, key=lambda x: (x[:2], int(x[2:]) if x[2:].isdigit() else 0)):
                cells = []
                for (nn, med, rms) in rows[k]['bins'] + [rows[k]['all']]:
                    cells.append('%+.4f/%.4f    ' % (med, rms) if med is not None else '--               ')
                print('  %-5s ' % k + ''.join(cells))
            g = {}
            for c, v in fixed.items():
                key = re.sub(r'^(lamH|lam)[123]', r'\1', c) if c.startswith('lam') else ('phi_nR200b' if 'R200b' in c else c)
                g[key] = max(g.get(key, 0.0), v)
            print('  fixed scales, rms diff / rms: ' + '; '.join('%s %.2g' % (k, v) for k, v in sorted(g.items())))
    if A.json:
        with open(A.json, 'w') as f:
            json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
