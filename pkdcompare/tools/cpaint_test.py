#!/usr/bin/env python
"""Test painted concentrations (out_<snap>.cpaint) of FastPM hosts against pkdgrav3 Rockstar hosts of the same IC.
Hosts: pid = -1 (in-run host rule) or, for catalogues without pid, centre outside Rvir of every more massive halo.
Per output and Mvir bin: n, median and rms of log10 c (pkdgrav3 true / FastPM painted), and the b1 split
b1(top c quartile) - b1(bottom quartile) +- bootstrap (pkdgrav3 true / painted).

usage: cpaint_test.py --pp POSTPROCESS --otf HALODIR --pkd DIR --aout outputs_a.txt --box 50 [--snaps 100,52]
With --cal C --draws N: paint N times here (draw seeds 1..N) instead of reading .cpaint files; the painted split is
the mean over draws, its error the halo bootstrap of one draw; the draw-to-draw rms is printed. --self: paint the
pkdgrav3 hosts themselves (their own mass and vahc, no map, no shift): the ceiling of the residual model.
--pkd may also be a sahyadri production halo directory (parquet/out_<snap>_{basic,vahc}.parquet; cpaint.read_hosts);
--mmin: only pkdgrav3 hosts above this Mvir (with --self the ranks are taken among them: keep it 0.2 dex below the
lowest bin, 10^10.5).
Summary with draws: the predictive chi2 (truth as one more draw: error = draw rms x sqrt(1 + 1/N)), the offsets
weighted by 1 / draw variance (the plain mean is dominated by the noisy high-z outputs) and the mean z.
"""
import argparse
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpaint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--pp', required=True)
ap.add_argument('--otf', required=True)
ap.add_argument('--pkd', required=True)
ap.add_argument('--aout', required=True)
ap.add_argument('--box', type=float, required=True)
ap.add_argument('--snaps', default='100,90,80,70,60,52,45,40,30,20')
ap.add_argument('--cpdir', help='directory of the out_<snap>.cpaint files (default --otf)')
ap.add_argument('--cal')
ap.add_argument('--draws', type=int, default=0)
ap.add_argument('--resid', choices=['gauss', 'emp'])
ap.add_argument('--self', action='store_true')
ap.add_argument('--bin', default='own', choices=['own', 'map'], help='bin FastPM hosts by own Mvir or by Mvir_map')
ap.add_argument('--mmin', type=float, default=0.0, help='pkdgrav3 hosts above this Mvir only')
a = ap.parse_args()
sys.path.insert(0, a.pp)
import halo_table_io as hti  # noqa: E402
import pandas as pd  # noqa: E402

L = a.box
names = cpaint.rockstar_names(a.pp)
aout = np.sort(np.loadtxt(a.aout))
BINS = ((10**10.5, 1e11), (1e11, 10**11.5), (10**11.5, 1e12), (1e12, 1e13), (1e13, 1e15))
rng = np.random.default_rng(7)


def split(c, b, boot=True):
    if len(c) < 80:
        return None
    q = np.quantile(c, [0.25, 0.75])
    x, y = b[c <= q[0]], b[c >= q[1]]
    if not boot:
        return y.mean() - x.mean(), np.nan
    bs = [rng.choice(y, y.size).mean() - rng.choice(x, x.size).mean() for _ in range(200)]
    return y.mean() - x.mean(), np.std(bs)


tot = {'n': 0, 'chi2': 0.0}
cal = cpaint.load(a.cal) if a.cal else None
for s in [int(v) for v in a.snaps.split(',')]:
    k, kv = cpaint.read_hosts(a.pkd, s, names, mmin=a.mmin)
    kc, kb, km = np.log10(k['rvir'].values / k['rs'].values), kv['b1'].values, k['mvir'].values
    if a.self:
        how, ids, mo, ob, host = 'pkdgrav3 hosts painted', k['ID'].values, km, kb, np.ones(len(k), bool)
        mv_in, v_in, sh, mp = km, kv, False, False
    else:
        o = hti.read_records(os.path.join(a.otf, 'out_%d.fofso' % s))
        v = pd.DataFrame(hti.read_records(os.path.join(a.otf, 'out_%d.vahc' % s))).set_index('haloID')
        v = v.reindex(o['haloID'].astype(np.int64))
        host = cpaint.hosts(o, L)
        how = 'pid = -1' if 'pid' in o.dtype.names else 'outside bigger Rvir (python)'
        ids, ob, mv_in, v_in, sh, mp = o['haloID'], v['b1'].values, o['Mvir'].astype(float), v, True, True
    if cal is not None and a.draws > 0:
        OC, mmap = cpaint.paint_draws(cal, s, mv_in, v_in, ids, range(1, a.draws + 1), mapmass=mp,
                                      host=None if a.self else host, shift=sh, resid=a.resid)
        if not a.self:
            mo = mv_in if a.bin == 'own' else mmap
    else:
        cp = pd.DataFrame(hti.read_records(os.path.join(a.cpdir or a.otf, 'out_%d.cpaint' % s))).set_index('haloID')
        cp = cp.reindex(o['haloID'].astype(np.int64))
        OC = [np.log10(cp['c_paint'].values)]
        mo = mv_in if a.bin == 'own' else cp['Mvir_map'].values.astype(float)
    print('\n== snap %d (z = %.3f), %s, binned by %s Mvir, %d draw(s); per Mvir bin: n pkd/painted | median log c | '
          'rms log c | b1 split pkd / painted (draw rms)' % (s, 1 / aout[s] - 1, how, a.bin, len(OC)))
    for lo, hi in BINS:
        mk = (km >= lo) & (km < hi) & np.isfinite(kc) & np.isfinite(kb)
        mf = host & (mo >= lo) & (mo < hi) & np.isfinite(OC[0]) & np.isfinite(ob)
        if mk.sum() < 20 or mf.sum() < 20:
            continue
        sk = split(kc[mk], kb[mk])
        SF = [split(oc[mf], ob[mf], boot=(i == 0)) for i, oc in enumerate(OC)]   # bootstrap error: first draw
        med = np.mean([np.median(oc[mf]) for oc in OC])
        tot.setdefault('off', []).append(med - np.median(kc[mk]))
        row = '  [%.1f,%.1f) %6d/%6d | %.3f/%.3f | %.3f/%.3f' % (
            np.log10(lo), np.log10(hi), mk.sum(), mf.sum(), np.median(kc[mk]), med,
            np.std(kc[mk]), np.mean([np.std(oc[mf]) for oc in OC]))
        if sk and SF[0]:
            sf = (np.mean([x[0] for x in SF]), SF[0][1])
            dr = np.std([x[0] for x in SF]) if len(SF) > 1 else np.nan
            row += ' | %+.3f+-%.3f / %+.3f+-%.3f (%.3f)  (%+.1f sigma)' % (sk[0], sk[1], sf[0], sf[1], dr,
                                                                       (sf[0] - sk[0]) / np.hypot(sk[1], sf[1]))
            tot['n'] += 1
            tot['chi2'] += ((sf[0] - sk[0]) / np.hypot(sk[1], sf[1]))**2
            tot.setdefault('d', []).append(sf[0] - sk[0])
            if len(SF) > 1:                 # predictive check: the truth as one more draw of the model
                tot.setdefault('zp', []).append((sf[0] - sk[0]) / (dr * np.sqrt(1 + 1.0 / len(SF))))
                tot.setdefault('dr', []).append(dr)
                tot.setdefault('zs', []).append(1 / aout[s] - 1)
            tot.setdefault('bin', []).append((lo, hi))
        print(row, flush=True)
print('\nb1 split, all outputs and bins: chi2 %.1f for %d values (painted against pkdgrav3, bootstrap errors '
      'of both added in quadrature)' % (tot['chi2'], tot['n']))
print('b1 split painted - pkdgrav3: mean %+.3f over %d values' % (np.mean(tot['d']), len(tot['d'])))
bins_seen = sorted(set(b for b in tot['bin']))
print('b1 split painted - pkdgrav3 per bin: %s' % '  '.join('[%.1f,%.1f) %+.3f' % (
    np.log10(lo), np.log10(hi), np.mean([d for d, b in zip(tot['d'], tot['bin']) if b == (lo, hi)])) for lo, hi in bins_seen))
if 'zp' in tot:
    print('b1 split, predictive check (error = draw-to-draw rms of the painted split): chi2 %.1f for %d values' % (
        np.sum(np.square(tot['zp'])), len(tot['zp'])))
    zp, d, w, zs = np.array(tot['zp']), np.array(tot['d']), 1 / np.square(tot['dr']), np.array(tot['zs'])
    bw = np.array([b[0] for b in tot['bin']])
    lz = zs < 1.3
    print('b1 split painted - pkdgrav3 weighted by 1 / draw variance: mean %+.3f; per bin: %s; mean z %+.2f; '
          'chi2 at z < 1.3: %.1f for %d values, at z > 1.3: %.1f for %d values' % (
              np.sum(w * d) / np.sum(w), '  '.join('[%.1f,%.1f) %+.3f' % (
                  np.log10(lo), np.log10(hi), np.sum((w * d)[bw == lo]) / np.sum(w[bw == lo])) for lo, hi in bins_seen),
              zp.mean(), np.sum(zp[lz]**2), lz.sum(), np.sum(zp[~lz]**2), (~lz).sum()))
print('median log c, painted - pkdgrav3, all outputs and bins: mean %+.3f, rms %.3f, max |.| %.3f' % (
    np.mean(tot['off']), np.sqrt(np.mean(np.square(tot['off']))), np.max(np.abs(tot['off']))))
