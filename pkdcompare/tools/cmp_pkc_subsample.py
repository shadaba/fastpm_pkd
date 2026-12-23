#!/usr/bin/env python3
"""FastPM's particle subsample files against pkdgrav3's, particle by particle (matched ICs, same IDs).

For each output step: reads every FastPM file snap.<step>.s*.pkc (e.g. the 0.1, 0.2 and 0.5% files of the
saving policy) and pkdgrav3's snap.<step>.s01.*.pkc (1%), checks that each FastPM file holds exactly the IDs of
its hash range u = splitmix64(id, seed) / 2^64 in [edge_{i-1}, edge_i) and that all of them are in pkdgrav3's
file, and compares positions (periodic) and velocities of the common particles. Displacements from the
Lagrangian grid position (pkdgrav3 ID convention ix + N (iy + N iz), q = (i + 0.5) L / N) set the scale.

  cmp_pkc_subsample.py --fpm DIR --pkd DIR --pp POSTPROCESS [--steps all|124,1029,2126] [--out FILE.json]
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np


def hash_u(ids, seed):
    """snapcomp SubsampleTable: u = (splitmix64(id, seed) >> 11) / 2^53"""
    with np.errstate(over='ignore'):
        z = np.asarray(ids, np.uint64) + np.uint64(0x9E3779B97F4A7C15) * np.uint64(seed + 1)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / 9007199254740992.0


_COUNT = {}


def count_below(n_total, seed, hi, chunk=1 << 26):
    """number of IDs 0..n_total-1 with u < hi: what a complete subsample holds (once per run, in chunks: 2048^3
    IDs are 69 GB as one array)"""
    key = (n_total, seed, hi)
    if key not in _COUNT:
        c = 0
        for s in range(0, n_total, chunk):
            c += int((hash_u(np.arange(s, min(s + chunk, n_total), dtype=np.uint64), seed) < hi).sum())
        _COUNT[key] = c
    return _COUNT[key]


def read_files(files, PKCFile):
    xs, vs, ids, info = [], [], [], {}
    for f in files:
        F = PKCFile(f)
        h = F.header
        x, v, i = F.read()
        xs.append(x)
        # read() gives V * vel_step, which is already peculiar km/s in both codes: the writer encodes
        # v_writer * vel_to_kms / vel_step (snapcomp.cxx), so vel_to_kms (pkdgrav3: a L 100 / sqrt(8 pi / 3);
        # FastPM: 1) must not be applied again
        vs.append(v)
        ids.append(i.astype(np.uint64))
        k = h['subsample']
        e = np.cumsum(h['percents']) / 100.0
        d = info.setdefault(k, dict(percent=h['percents'][k], lo=float(e[k - 1]) if k else 0.0, hi=float(e[k]),
                                    n=0, seed=int(h['subsample_seed']), n_total=int(h['n_total']),
                                    box=float(h['box_size']), z=float(h['redshift']), pot=h['pot_step'] > 0, ids=[]))
        d['n'] += len(i)
        d['ids'].append(i.astype(np.uint64))
    return np.concatenate(xs), np.concatenate(vs), np.concatenate(ids), info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fpm', required=True)
    ap.add_argument('--pkd', required=True)
    ap.add_argument('--pp', required=True)
    ap.add_argument('--steps', default='all')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    sys.path.insert(0, a.pp)
    from pkcreader import PKCFile
    steps = sorted({int(re.search(r'snap\.(\d+)\.s', f).group(1)) for f in glob.glob(os.path.join(a.fpm, 'snap.*.pkc'))})
    if a.steps != 'all':
        want = {int(v) for v in a.steps.split(',')}
        steps = [s for s in steps if s in want]
    res = []
    bad = 0
    print('%6s %7s %9s %9s %7s %10s %10s %10s %9s %9s' % ('step', 'z', 'n_fpm', 'frac%', 'in_s01', 'rms_dx_kpc',
                                                       'p99_dx_kpc', 'rms_disp', 'rms_dv', 'rms_v'))
    for s in steps:
        ff = sorted(glob.glob(os.path.join(a.fpm, 'snap.%05d.s*.pkc' % s)))
        fk = sorted(glob.glob(os.path.join(a.pkd, 'snap.%05d.s01.*.pkc' % s)))
        if not ff or not fk:
            print('%6d: missing files (FastPM %d, pkdgrav3 %d)' % (s, len(ff), len(fk)))
            bad += 1
            continue
        xf, vf, idf, inf = read_files(ff, PKCFile)
        xk, vk, idk, ink = read_files(fk, PKCFile)
        r = dict(step=s, z=next(iter(inf.values()))['z'], n_fpm=int(len(idf)), files=len(ff))
        # membership: each FastPM subsample holds exactly its hash range
        for k, d in sorted(inf.items()):
            i = np.concatenate(d['ids'])
            u = hash_u(i, d['seed'])
            r['sub%d' % k] = dict(percent=d['percent'], n=int(d['n']), lo=d['lo'], hi=d['hi'],
                                  in_range=bool(np.all((u >= d['lo']) & (u < d['hi']))),
                                  expected=d['n_total'] * d['percent'] / 100.0)
            if not r['sub%d' % k]['in_range']:
                bad += 1
        if len(np.unique(idf)) != len(idf):
            bad += 1
            r['duplicates'] = int(len(idf) - len(np.unique(idf)))
        # completeness: every ID with u below the written edge is present (the lattice gives all IDs 0..N^3-1)
        n_total = next(iter(inf.values()))['n_total']
        hi = max(d['hi'] for d in inf.values())
        r['complete'] = count_below(int(n_total), next(iter(inf.values()))['seed'], hi) == len(idf)
        if not r['complete']:
            bad += 1
        # matching against pkdgrav3's 1% file
        o = np.argsort(idk)
        j = np.searchsorted(idk[o], idf)
        j = np.minimum(j, len(o) - 1)
        hit = idk[o][j] == idf
        r['in_pkd_s01'] = float(hit.mean())
        if not hit.all():
            bad += 1
        L = inf[min(inf)]['box']
        N = int(round(n_total ** (1 / 3.)))
        jk = o[j[hit]]
        dx = xf[hit] - xk[jk]
        dx -= L * np.round(dx / L)
        adx = np.sqrt((dx**2).sum(1))
        ii = idf[hit].astype(np.int64)
        qx = np.stack([ii % N, (ii // N) % N, ii // (N * N)], 1)
        q = (qx + 0.5) * (L / N)
        disp = xk[jk] - q
        disp -= L * np.round(disp / L)
        dv = vf[hit] - vk[jk]
        r.update(rms_dx_kpc=float(1e3 * np.sqrt((adx**2).mean())), p50_dx_kpc=float(1e3 * np.median(adx)),
                 p99_dx_kpc=float(1e3 * np.percentile(adx, 99)),
                 rms_disp_mpc=float(np.sqrt((disp**2).sum(1).mean())),
                 rms_dv_kms=float(np.sqrt((dv**2).sum(1).mean())), rms_v_kms=float(np.sqrt((vk[jk]**2).sum(1).mean())),
                 pot_fpm=any(d['pot'] for d in inf.values()), pot_pkd=any(d['pot'] for d in ink.values()))
        res.append(r)
        print('%6d %7.3f %9d %9.4f %7.4f %10.1f %10.1f %10.3f %9.1f %9.1f%s' % (
            s, r['z'], r['n_fpm'], 100.0 * r['n_fpm'] / n_total, r['in_pkd_s01'], r['rms_dx_kpc'], r['p99_dx_kpc'],
            r['rms_disp_mpc'], r['rms_dv_kms'], r['rms_v_kms'],
            '' if all(r['sub%d' % k]['in_range'] for k in inf) and r['complete'] else '  MEMBERSHIP FAILS'))
    if res:
        r0 = res[-1]
        print('last step subsamples:', {k: (v['percent'], v['n'], round(v['expected'])) for k, v in r0.items()
                                        if k.startswith('sub')})
    print('%d steps, %s' % (len(res), 'all checks pass' if bad == 0 else '%d failures' % bad))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
