#!/usr/bin/env python3
"""Matter power spectra and particle velocities of FastPM's .pkc subsamples against pkdgrav3's (matched ICs).

For each step: FastPM's subsample files snap.<step>.s*.pkc (0.1 + 0.2 + 0.5 % = 0.8 % of the particles) and
pkdgrav3's snap.<step>.s01.*.pkc (1 %, which holds every FastPM ID, see cmp_pkc_subsample.py). Fields (CIC on
Ng^3, window deconvolved, meshpk.py):
  F   FastPM's 0.8 %;
  P   the same IDs in pkdgrav3: identical sampling, so P_F / P_P and r(k) carry no sampling noise of their own;
  P1  pkdgrav3's whole 1 % (P_P / P_P1 checks that the 0.8 % IDs are a fair sample).
Poisson noise is removed: from the autos (V/N) S(k) (CIC shape, meshpk); from the F x P cross, a spectrum of the
same particles displaced by dx between the codes, (V/N) S(k) <j0(k |dx|)>. Ratio P_F / P_P, r = P_FP / sqrt(P_F P_P)
(where the noise is below 20 % of both autos; NaN elsewhere) and P_P / P_P1. Bins of width k_f to 0.3 h/Mpc, then
logarithmic to half the Nyquist wave number.
Velocities of the common particles (peculiar km/s, V * vel_step of the files): rms |v| of both, rms |v_F - v_P|,
slope sum v_F.v_P / sum v_P^2, correlation coefficient; positions: rms and 99th percentile of |dx|.

  pk_pkc.py --pp POSTPROCESS --fpm DIR --pkd DIR --steps 124,525,... [--ng 1024] [--nproc 3] [--workers 16]
            --out PREFIX            (writes PREFIX.json and PREFIX.txt)
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import meshpk  # noqa: E402

A = None


def read_files(files):
    from pkcreader import PKCFile
    xs, vs, ids, h = [], [], [], None
    for f in files:
        F = PKCFile(f)
        x, v, i = F.read()
        xs.append(np.asarray(x, np.float64))
        vs.append(np.asarray(v, np.float32))
        ids.append(np.asarray(i, np.uint64))
        h = F.header
    return np.concatenate(xs), np.concatenate(vs), np.concatenate(ids), h


def one_step(step):
    t0 = time.time()
    a = A
    ff = sorted(glob.glob(os.path.join(a.fpm, 'snap.%05d.s*.pkc' % step)))
    fp = sorted(glob.glob(os.path.join(a.pkd, 'snap.%05d.s01.*.pkc' % step)))
    if not ff or not fp:
        return dict(step=step, error='missing files (%d FastPM, %d pkdgrav3)' % (len(ff), len(fp)))
    xf, vf, idf, hf = read_files(ff)
    xp, vp, idp, hp = read_files(fp)
    L = float(hf['box_size'])
    o = np.argsort(idp)
    j = np.minimum(np.searchsorted(idp[o], idf), len(o) - 1)
    hit = idp[o][j] == idf
    if not hit.all():
        return dict(step=step, error='%d FastPM IDs not in pkdgrav3 s01' % int((~hit).sum()))
    jk = o[j]
    del o, j
    dx = xf - xp[jk]
    dx -= L * np.round(dx / L)
    adx = np.sqrt((dx ** 2).sum(1))
    del dx
    vpm = vp[jk].astype(np.float64)
    vff = vf.astype(np.float64)
    sv = dict(rms_vF=float(np.sqrt((vff ** 2).sum(1).mean())), rms_vP=float(np.sqrt((vpm ** 2).sum(1).mean())),
              rms_dv=float(np.sqrt(((vff - vpm) ** 2).sum(1).mean())),
              slope=float((vff * vpm).sum() / (vpm ** 2).sum()),
              corr=float((vff * vpm).sum() / np.sqrt((vff ** 2).sum() * (vpm ** 2).sum())),
              rms_dx_kpc=float(1e3 * np.sqrt((adx ** 2).mean())), p99_dx_kpc=float(1e3 * np.percentile(adx, 99)))
    del vpm, vff, vf
    Ng = a.ng
    edges = meshpk.edges_lin_log(L, 0.3, 0.5 * np.pi * Ng / L, 24)
    B = meshpk.Binner(L, Ng, edges)
    nF, nP1 = len(xf), len(xp)
    dF = meshpk.delta_k(meshpk.cic(xf, L, Ng), workers=a.workers).astype(np.complex64)
    del xf
    dP = meshpk.delta_k(meshpk.cic(xp[jk], L, Ng), workers=a.workers).astype(np.complex64)
    dP1 = meshpk.delta_k(meshpk.cic(xp, L, Ng), workers=a.workers).astype(np.complex64)
    del xp, vp
    r = B.powers({'FF': (dF, dF), 'PP': (dP, dP), 'FP': (dF, dP), 'P1': (dP1, dP1)})
    del dF, dP, dP1
    k = r['FF']['k']
    shape = r['FF']['shape']
    V = L ** 3
    snF, snP1 = V / nF * shape, V / nP1 * shape
    j0 = meshpk.j0_mean(k, adx)
    PF = r['FF']['P0'] - snF
    PP = r['PP']['P0'] - snF
    PFP = r['FP']['P0'] - snF * j0
    PP1 = r['P1']['P0'] - snP1
    ok = (snF < 0.2 * PF) & (snF < 0.2 * PP)
    with np.errstate(invalid='ignore', divide='ignore'):
        rr = np.where(ok, PFP / np.sqrt(PF * PP), np.nan)
        ratio = np.where(snF < 0.5 * PP, PF / PP, np.nan)
        ratio1 = np.where(snP1 < 0.5 * PP1, PP / PP1, np.nan)
    out = dict(step=step, z=float(hf['redshift']), z_pkd=float(hp['redshift']), L=L, ng=Ng, n_F=nF, n_P1=nP1,
               k=k.tolist(), nmodes=r['FF']['nmodes'].tolist(), shape=shape.tolist(), j0=j0.tolist(),
               P_F=PF.tolist(), P_P=PP.tolist(), P_FP=PFP.tolist(), P_P1=PP1.tolist(),
               raw_F=r['FF']['P0'].tolist(), raw_P=r['PP']['P0'].tolist(), raw_FP=r['FP']['P0'].tolist(),
               ratio=ratio.tolist(), r=rr.tolist(), ratio_P_P1=ratio1.tolist(), vel=sv, seconds=time.time() - t0)
    return out


def at(o, key, k0):
    k = np.asarray(o['k'])
    i = int(np.argmin(np.abs(np.log(k / k0))))
    return o[key][i], k[i]


def main():
    global A
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pp', required=True, help='sahyadri post-process directory (pkcreader)')
    ap.add_argument('--fpm', required=True)
    ap.add_argument('--pkd', required=True)
    ap.add_argument('--steps', required=True)
    ap.add_argument('--ng', type=int, default=1024)
    ap.add_argument('--nproc', type=int, default=1)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    A = ap.parse_args()
    sys.path.insert(0, A.pp)
    steps = [int(s) for s in A.steps.split(',')]
    if A.nproc > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(A.nproc) as pool:
            res = pool.map(one_step, steps, chunksize=1)
    else:
        res = [one_step(s) for s in steps]
    with open(A.out + '.json', 'w') as f:
        json.dump(dict(fpm=A.fpm, pkd=A.pkd, ng=A.ng, steps=res), f)
    ks = (0.1, 0.3, 1.0, 2.0, 3.0, 5.0, 8.0)
    lines = ['# matter: FastPM 0.8 %% subsample vs the same IDs in pkdgrav3 (Ng = %d, Poisson noise removed)' % A.ng,
             '# P_F/P_P at k [h/Mpc] = ' + ' '.join('%5.1f' % k for k in ks) + '  |  r(k) at the same k',
             '# then: P_P/P_P1 (same-ID vs whole 1 %%) at k = 0.1 and 1; velocities: rms|v| F, P, rms|dv| (km/s),'
             ' slope, corr; rms and p99 |dx| (kpc/h)']
    for o in res:
        if 'error' in o:
            lines.append('step %5d: %s' % (o['step'], o['error']))
            continue
        rat = ' '.join('%6.3f' % at(o, 'ratio', k)[0] for k in ks)
        rr = ' '.join('%6.4f' % at(o, 'r', k)[0] for k in ks)
        v = o['vel']
        lines.append('step %5d z %6.3f  ratio %s  |  r %s' % (o['step'], o['z'], rat, rr))
        lines.append('    P_P/P_P1 %.4f %.4f   v: %.1f %.1f dv %.1f slope %.4f corr %.5f   dx %.1f p99 %.1f   (%.0f s)' % (
            at(o, 'ratio_P_P1', 0.1)[0], at(o, 'ratio_P_P1', 1.0)[0], v['rms_vF'], v['rms_vP'], v['rms_dv'], v['slope'],
            v['corr'], v['rms_dx_kpc'], v['p99_dx_kpc'], o['seconds']))
    open(A.out + '.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
