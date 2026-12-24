#!/usr/bin/env python3
"""A learned displacement on FastPM particles, fitted against the matched pkdgrav3 twin (same ICs, same IDs): how much
of FastPM's small-scale deficit it removes (notes sec:pgd). Potential gradient descent (PGD; Dai, Feng & Seljak 2018,
JCAP 11, 009) moves each particle by

    S = alpha grad psi,   psi(k) = O_l(k) O_s(k) delta(k) / k^2,   O_l = exp(-k_l^2 / k^2),  O_s = exp(-(k / k_s)^4)

psi = -phi with lap phi = delta, so S points down the potential, into halos. The high-pass O_l leaves the large
scales, which FastPM gets right, alone; the low-pass O_s keeps out the mesh noise. delta is the CIC overdensity of all
FastPM particles on Npgd^3 (no window deconvolution: O_s takes its place), S is read out by CIC.

For each (k_l, k_s), S1 (alpha = 1) at every particle, then:
  * matched-ID fit: d = x_pkd - x_fpm for the same ID (periodic); alpha_id = <d . S1> / <|S1|^2>; rms of d and of
    d - alpha_id S1 (all particles, and the 10% with the largest |S1|);
  * spectra for alpha = f alpha_id, f in --fac: P_F'/P_P and r(k) on Ng^3 (CIC, window deconvolved; full snapshots,
    Poisson noise removed as in pk_pkc.py), at the k of --kout.
alpha = 0 is the baseline. Full snapshots: every subsample file snap.<step>.s*.pkc of both runs (the subsamples
partition the particles).

  pgd_fit.py --pp POSTPROCESS --fpm DIR --pkd DIR --steps 2126,1167,525 --kl 1,2,4 --ks 10,20,40
             [--fac 0.5,1,1.5,2,3] [--npgd 1024] [--ng 512] [--workers 16] --out PREFIX   (PREFIX.json, PREFIX.txt)
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import scipy.fft as sfft

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import meshpk  # noqa: E402


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def read_snap(d, step):
    from pkcreader import PKCFile
    files = sorted(glob.glob(os.path.join(d, 'snap.%05d.s*.pkc' % step)))
    if not files:
        raise SystemExit('no files snap.%05d.s*.pkc in %s' % (step, d))
    xs, ids, h = [], [], None
    for f in files:
        F = PKCFile(f)
        x, v, i = F.read()
        xs.append(np.asarray(x, np.float64))
        ids.append(np.asarray(i, np.int64))
        h = F.header
    return np.concatenate(xs), np.concatenate(ids), h


def corners(x, L, Ng):
    """flat cell indices (8, n) and CIC weights (8, n) of points x (n, 3)"""
    u = x * (Ng / L)
    i0 = np.floor(u).astype(np.int64)
    f = u - i0
    i0 %= Ng
    i1 = (i0 + 1) % Ng
    idx = np.empty((8, len(x)), np.int64)
    w = np.empty((8, len(x)))
    c = 0
    for dx in (0, 1):
        ix = i1[:, 0] if dx else i0[:, 0]
        wx = f[:, 0] if dx else 1 - f[:, 0]
        for dy in (0, 1):
            iy = i1[:, 1] if dy else i0[:, 1]
            wy = wx * (f[:, 1] if dy else 1 - f[:, 1])
            for dz in (0, 1):
                iz = i1[:, 2] if dz else i0[:, 2]
                idx[c] = (ix * Ng + iy) * Ng + iz
                w[c] = wy * (f[:, 2] if dz else 1 - f[:, 2])
                c += 1
    return idx, w


def paint(x, L, Ng, chunk=1 << 25):
    rho = np.zeros(Ng ** 3)
    for s in range(0, len(x), chunk):
        idx, w = corners(x[s:s + chunk], L, Ng)
        rho += np.bincount(idx.ravel(), weights=w.ravel(), minlength=Ng ** 3)
    return rho.reshape(Ng, Ng, Ng)


def readout(field, x, L, chunk=1 << 24):
    Ng = field.shape[0]
    F = field.ravel()
    out = np.empty(len(x), np.float32)
    for s in range(0, len(x), chunk):
        idx, w = corners(x[s:s + chunk], L, Ng)
        out[s:s + chunk] = (w * F[idx]).sum(0)
    return out


def kgrid(L, Ng):
    k = (2 * np.pi / L) * np.fft.fftfreq(Ng) * Ng
    kz = (2 * np.pi / L) * np.fft.rfftfreq(Ng) * Ng
    return k.astype(np.float32), kz.astype(np.float32)


def displacement(dk, L, kl, ks, x, workers):
    """S1 = grad psi at the particles (n, 3), float32; dk = rfftn of the overdensity (complex64)"""
    Ng = dk.shape[0]
    k, kz = kgrid(L, Ng)
    k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2
    k2[0, 0, 0] = 1.0
    filt = np.exp(-kl * kl / k2) * np.exp(-(k2 / (ks * ks)) ** 2) / k2
    filt[0, 0, 0] = 0.0
    del k2
    psi = (dk * filt).astype(np.complex64)
    del filt
    S = np.empty((len(x), 3), np.float32)
    for d in range(3):
        kd = (k[:, None, None] if d == 0 else k[None, :, None] if d == 1 else kz[None, None, :])
        g = sfft.irfftn(psi * (1j * kd), s=(Ng, Ng, Ng), workers=workers)
        S[:, d] = readout(g, x, L)
        del g
    return S


def spectra(xF, dP, nP, L, Ng, B, d_abs, workers):
    """P_F/P_P and r for FastPM positions xF (wrapped), against pkdgrav3's deconvolved field dP"""
    dF = meshpk.delta_k(paint(np.mod(xF, L), L, Ng), workers=workers).astype(np.complex64)
    r = B.powers({'FF': (dF, dF), 'FP': (dF, dP), 'PP': (dP, dP)})
    del dF
    k, shape = r['FF']['k'], r['FF']['shape']
    sn = L ** 3 / nP * shape
    j0 = meshpk.j0_mean(k, d_abs)
    PF, PP, PFP = r['FF']['P0'] - sn, r['PP']['P0'] - sn, r['FP']['P0'] - sn * j0
    with np.errstate(invalid='ignore', divide='ignore'):
        ok = (sn < 0.2 * PF) & (sn < 0.2 * PP)
        return k, np.where(sn < 0.5 * PP, PF / PP, np.nan), np.where(ok, PFP / np.sqrt(PF * PP), np.nan)


def at(k, y, k0):
    return float(np.interp(np.log(k0), np.log(k), y))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pp', required=True)
    ap.add_argument('--fpm', required=True)
    ap.add_argument('--pkd', required=True)
    ap.add_argument('--steps', required=True)
    ap.add_argument('--kl', default='1,2,4')
    ap.add_argument('--ks', default='10,20,40')
    ap.add_argument('--fac', default='0.5,1,1.5,2,3')
    ap.add_argument('--kout', default='0.5,1,2,4,8,12')
    ap.add_argument('--npgd', type=int, default=1024)
    ap.add_argument('--ng', type=int, default=512)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.pp)
    kls = [float(v) for v in a.kl.split(',')]
    kss = [float(v) for v in a.ks.split(',')]
    facs = [float(v) for v in a.fac.split(',')]
    kout = [float(v) for v in a.kout.split(',')]
    res = []
    txt = []
    for step in [int(s) for s in a.steps.split(',')]:
        t0 = time.time()
        xF, idF, hF = read_snap(a.fpm, step)
        xP, idP, hP = read_snap(a.pkd, step)
        L = float(hF['box_size'])
        N = len(idP)
        if len(idF) != N or idF.min() < 0 or idF.max() >= N or idP.min() < 0 or idP.max() >= N:
            raise SystemExit('step %d: %d FastPM and %d pkdgrav3 particles, IDs %d..%d / %d..%d'
                             % (step, len(idF), N, idF.min(), idF.max(), idP.min(), idP.max()))
        byid = np.empty((N, 3))
        byid[idP] = xP
        dPk = meshpk.delta_k(paint(xP, L, a.ng), workers=a.workers).astype(np.complex64)
        del xP
        # FastPM particles in cell order of the PGD mesh (cache-friendly readout), with their matched displacement
        cell = np.floor(np.mod(xF, L) * (a.npgd / L)).astype(np.int64) % a.npgd
        o = np.argsort((cell[:, 0] * a.npgd + cell[:, 1]) * a.npgd + cell[:, 2], kind='stable')
        del cell
        xF = xF[o]
        d = byid[idF[o]] - xF
        del byid, idF, idP, o
        d -= L * np.round(d / L)
        d_abs = np.sqrt((d ** 2).sum(1))
        z = float(hF['redshift'])
        log('step %d z %.3f: %d particles, rms |x_pkd - x_fpm| %.1f kpc/h, read %.0f s'
            % (step, z, N, 1e3 * np.sqrt((d_abs ** 2).mean()), time.time() - t0))
        B = meshpk.Binner(L, a.ng, meshpk.edges_lin_log(L, 0.3, 0.5 * np.pi * a.ng / L, 24))
        k, rat0, r0 = spectra(xF, dPk, N, L, a.ng, B, d_abs, a.workers)
        base = dict(ratio=[at(k, rat0, q) for q in kout], r=[at(k, r0, q) for q in kout])
        rms_d = float(np.sqrt((d_abs ** 2).mean()))
        txt.append('step %d (z = %.3f): FastPM / pkdgrav3, k = %s h/Mpc; rms |x_pkd - x_fpm| %.1f kpc/h'
                   % (step, z, ', '.join('%g' % q for q in kout), 1e3 * rms_d))
        txt.append('  no PGD:  P_F/P_P %s   r %s' % (' '.join('%.3f' % v for v in base['ratio']),
                                                    ' '.join('%.3f' % v for v in base['r'])))
        rho = paint(np.mod(xF, L), L, a.npgd)
        rho /= rho.mean()
        rho -= 1
        dk = sfft.rfftn(rho.astype(np.float32), workers=a.workers)
        del rho
        runs = []
        for kl in kls:
            for ks in kss:
                t1 = time.time()
                S = displacement(dk, L, kl, ks, xF, a.workers)
                s2 = (S.astype(np.float64) ** 2).sum(1)
                alpha = float((d * S).sum() / s2.sum())
                res_all = float(np.sqrt(((d - alpha * S) ** 2).sum(1).mean()))
                top = s2 >= np.percentile(s2, 90)
                rms_top = float(np.sqrt((d_abs[top] ** 2).mean()))
                res_top = float(np.sqrt(((d[top] - alpha * S[top]) ** 2).sum(1).mean()))
                rmsS = float(np.sqrt(s2.mean()))
                e = dict(kl=kl, ks=ks, alpha_id=alpha, rms_S1_kpc=1e3 * rmsS, rms_d_kpc=1e3 * rms_d,
                         rms_resid_kpc=1e3 * res_all, rms_d_top_kpc=1e3 * rms_top, rms_resid_top_kpc=1e3 * res_top,
                         fac={})
                txt.append('  k_l %g k_s %g: alpha_id %.4g (rms alpha S1 %.1f kpc/h); rms residual %.1f -> %.1f kpc/h '
                           '(10%% largest |S1|: %.1f -> %.1f)' % (kl, ks, alpha, 1e3 * alpha * rmsS, 1e3 * rms_d,
                                                                    1e3 * res_all, 1e3 * rms_top, 1e3 * res_top))
                for f in facs:
                    kk, rat, rr = spectra(xF + (f * alpha) * S, dPk, N, L, a.ng, B, d_abs, a.workers)
                    e['fac'][str(f)] = dict(ratio=[at(kk, rat, q) for q in kout], r=[at(kk, rr, q) for q in kout],
                                            ratio_all=rat.tolist(), r_all=rr.tolist())
                    txt.append('    %4.2f alpha_id: P_F/P_P %s   r %s' % (
                        f, ' '.join('%.3f' % v for v in e['fac'][str(f)]['ratio']),
                        ' '.join('%.3f' % v for v in e['fac'][str(f)]['r'])))
                del S, s2
                runs.append(e)
                log('step %d k_l %g k_s %g done in %.0f s' % (step, kl, ks, time.time() - t1))
                with open(a.out + '.txt', 'w') as fh:
                    fh.write('\n'.join(txt) + '\n')
        res.append(dict(step=step, z=z, L=L, N=N, ng=a.ng, npgd=a.npgd, kout=kout, k=k.tolist(),
                        base_ratio_all=rat0.tolist(), base_r_all=r0.tolist(), base=base, runs=runs,
                        seconds=time.time() - t0))
        with open(a.out + '.json', 'w') as fh:
            json.dump(res, fh)
        del dk, xF, d, d_abs, dPk
    with open(a.out + '.txt', 'w') as fh:
        fh.write('\n'.join(txt) + '\n')


if __name__ == '__main__':
    main()
