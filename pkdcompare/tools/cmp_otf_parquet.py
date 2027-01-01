#!/usr/bin/env python3
"""FastPM halo tables (otf_to_parquet.py) against pkdgrav3 Rockstar + consistent-trees, column by column.

For each output and log10 Mvir bin, hosts only (pid = -1; FastPM's Mvir > 0), prints the number of hosts and, for
every column the two catalogues share, the medians and the 16-84% half-widths. Positive quantities are compared as
the ratio of medians (FastPM / pkdgrav3) and of log widths; signed ones and scale factors as the difference of
medians in units of the pkdgrav3 half-width.

  cmp_otf_parquet.py --fpm PQDIR --pkd DIR --pp POSTPROCESS --snaps 100,52,20 [--out PREFIX]

PQDIR: out_<snap>_{basic,extended,vahc}.parquet. DIR: a Sahyadri halo directory, either Parquet
(DIR/parquet/out_<snap>_*.parquet or DIR/out_<snap>_*.parquet) or the pipeline's out_<snap>.trees/.vahc/.vpot.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

POS = ['Mvir', 'Rvir', 'rs', 'c', 'vrms', 'M200b', 'M200c', 'M500c', 'M2500c', 'Mpeak', 'Vpeak', 'vmax', 'Jmag',
       'Spin_Bullock', 'Xoff', 'Voff', 'Halfmass_Radius', 'rhalf_Rvir', 'Xoff_Rvir', 'Macc', 'Vacc', 'First_Acc_Mvir',
       'First_Acc_Vmax', 'Vmax\\@Mpeak', 'Np_rs', 'Np_Rvir', 'num_prog']
SIGNED = ['b1', 'Acc_Rate_Inst', 'Acc_Rate_100Myr', 'Acc_Rate_1*Tdyn', 'Acc_Rate_2*Tdyn', 'Acc_Rate_Mpeak',
          'Acc_Log_Vmax_Inst', 'Acc_Log_Vmax_1*Tdyn', 'Log_', 'Halfmass_Scale', 'Mpeak_Scale', 'Acc_Scale',
          'First_Acc_Scale', 'scale_of_last_MM', 'Time_to_future_merger', 'lam1_R2R200b', 'lam3_R2R200b',
          'lam1_R5Mpch', 'phi_rs', 'phi_Rvir', 'phi_R2R200b', 'phi_R5Mpch']


def trees_names(fn):
    with open(fn) as f:
        h = f.readline()
    out = []
    for n in h.lstrip('#').split():
        n = re.sub(r'\(\d+\)$', '', n)
        n = n.replace('(500c)', '_500c')
        if n.startswith('Log_('):
            n = 'Log_'
        out.append(n)
    return out


def parquet_dir(d, s):
    for base in (os.path.join(d, 'parquet'), d):
        if os.path.exists(os.path.join(base, 'out_%d_basic.parquet' % s)):
            return base
    return None


def read_parquet(base, s, want):
    import pyarrow.parquet as pq
    parts = []
    for t in ('basic', 'extended', 'vahc'):
        fn = os.path.join(base, 'out_%d_%s.parquet' % (s, t))
        if not os.path.exists(fn):
            continue
        names = pq.read_schema(fn).names
        cols = [c for c in names if c in want and all(c not in p for p in parts)]
        # converter 1.2: FastPM's own profile quantities in <name>_fastpm, the production name NaN (compare own)
        cols += [c + '_fastpm' for c in cols if c + '_fastpm' in names and c not in ('Mvir', 'Rvir', 'rs')]
        if cols:
            t = pq.read_table(fn, columns=cols).to_pandas()
            for c in [c for c in t.columns if c.endswith('_fastpm')]:
                b = c[:-len('_fastpm')]
                if t[b].isna().all():
                    t[b] = t[c]
                t = t.drop(columns=c)
            parts.append(t)
    return pd.concat(parts, axis=1)


def read_pkd(d, s, want, hti):
    base = parquet_dir(d, s)
    if base:
        return read_parquet(base, s, want)
    fn = os.path.join(d, 'out_%d.trees' % s)
    names = trees_names(fn)
    use = [c for c in names if c in want or c in ('id', 'pid', 'Mvir', 'Rvir', 'rs', 'Jx', 'Jy', 'Jz')]
    t = pd.read_csv(fn, sep=r'\s+', comment='#', header=None, names=names, usecols=use, engine='c')
    for ext in ('vahc', 'vpot'):
        f = os.path.join(d, 'out_%d.%s' % (s, ext))
        if os.path.exists(f):
            v = pd.DataFrame(hti.read_records(f)).set_index('haloID')
            v = v[[c for c in v.columns if c in want and c not in t.columns]]
            t = pd.concat([t, v.reindex(t['id'].to_numpy()).reset_index(drop=True)], axis=1)
    return t


def derive(t):
    if {'Jx', 'Jy', 'Jz'} <= set(t.columns):
        t['Jmag'] = np.sqrt(t['Jx'].astype(float)**2 + t['Jy'].astype(float)**2 + t['Jz'].astype(float)**2)
    rv = t['Rvir'].astype(float)
    t['c'] = rv / t['rs'].astype(float)
    if 'Halfmass_Radius' in t:
        t['rhalf_Rvir'] = t['Halfmass_Radius'].astype(float) / rv
    if 'Xoff' in t:
        t['Xoff_Rvir'] = t['Xoff'].astype(float) / rv
    return t


def q(x):
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return np.nan, np.nan, len(x)
    p16, p50, p84 = np.percentile(x, [16, 50, 84])
    return p50, 0.5 * (p84 - p16), len(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fpm', required=True)
    ap.add_argument('--pkd', required=True)
    ap.add_argument('--pp', required=True)
    ap.add_argument('--snaps', default='100,52,20')
    ap.add_argument('--mbins', default='10.5,11,11.5,12,12.5,13,13.5,14,15')
    ap.add_argument('--out', default=None, help='write PREFIX.json (all numbers) and PREFIX.txt')
    a = ap.parse_args()
    sys.path.insert(0, a.pp)
    import halo_table_io as hti
    want = set(POS + SIGNED + ['id', 'pid', 'Jx', 'Jy', 'Jz', 'Rvir', 'rs', 'Mvir'])
    edges = np.array([float(v) for v in a.mbins.split(',')])
    res, lines = [], []

    def say(s):
        print(s)
        lines.append(s)
    for s in [int(v) for v in a.snaps.split(',')]:
        F = derive(read_parquet(a.fpm, s, want))
        K = derive(read_pkd(a.pkd, s, want, hti))
        F = F[(F['pid'] == -1) & (F['Mvir'] > 0)]
        K = K[(K['pid'] == -1) & (K['Mvir'] > 0)]
        lf, lk = np.log10(F['Mvir'].to_numpy(float)), np.log10(K['Mvir'].to_numpy(float))
        say('\n=== output %d: hosts FastPM %d, pkdgrav3 %d' % (s, len(F), len(K)))
        cols = [c for c in POS + SIGNED if c in F.columns and c in K.columns
                and np.isfinite(F[c].to_numpy(float)).any() and np.isfinite(K[c].to_numpy(float)).any()]
        miss = [c for c in POS + SIGNED if c not in cols]
        hdr = '%-22s' % 'log10 Mvir' + ''.join('  %5.2f-%5.2f' % (edges[i], edges[i + 1]) for i in range(len(edges) - 1))
        say(hdr)
        nf = [int(((lf >= edges[i]) & (lf < edges[i + 1])).sum()) for i in range(len(edges) - 1)]
        nk = [int(((lk >= edges[i]) & (lk < edges[i + 1])).sum()) for i in range(len(edges) - 1)]
        say('%-22s' % 'N FastPM / pkdgrav3' + ''.join('  %11s' % ('%d/%d' % (x, y)) for x, y in zip(nf, nk)))
        say('%-22s' % '  ratio' + ''.join('  %11s' % ('%.3f' % (x / y) if y else '-') for x, y in zip(nf, nk)))
        say('(positive columns: median ratio FastPM / pkdgrav3 [log-width ratio]; signed: (median F - median P) / '
            'half-width P [median P])')
        for c in cols:
            row = '%-22s' % c[:22]
            for i in range(len(edges) - 1):
                sf = (lf >= edges[i]) & (lf < edges[i + 1])
                sk = (lk >= edges[i]) & (lk < edges[i + 1])
                xf, xk = F[c].to_numpy(float)[sf], K[c].to_numpy(float)[sk]
                ent = dict(snap=s, col=c, lo=edges[i], hi=edges[i + 1])
                if c in POS:
                    mf, wf, n1 = q(np.log10(xf[xf > 0]))
                    mk, wk, n2 = q(np.log10(xk[xk > 0]))
                    if np.isfinite(mf) and np.isfinite(mk):
                        r, w = 10**(mf - mk), (wf / wk if wk > 0 else np.nan)
                        row += '  %5.3f[%4.2f]' % (r, w)
                        ent.update(ratio=r, width_ratio=w, med_f=10**mf, med_p=10**mk, n_f=n1, n_p=n2)
                    else:
                        row += '  %11s' % '-'
                else:
                    mf, wf, n1 = q(xf)
                    mk, wk, n2 = q(xk)
                    if np.isfinite(mf) and np.isfinite(mk) and wk > 0:
                        row += '  %+5.2f[%-4.3g]' % ((mf - mk) / wk, mk)
                        ent.update(dz=(mf - mk) / wk, med_f=mf, med_p=mk, hw_f=wf, hw_p=wk, n_f=n1, n_p=n2)
                    else:
                        row += '  %11s' % '-'
                res.append(ent)
            say(row)
        if miss:
            say('not compared (missing or all NaN in one catalogue): %s' % ', '.join(miss))
    if a.out:
        with open(a.out + '.json', 'w') as f:
            json.dump(res, f, default=float)
        with open(a.out + '.txt', 'w') as f:
            f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
