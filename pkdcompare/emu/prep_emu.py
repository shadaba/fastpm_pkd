#!/usr/bin/env python3
"""Training/test arrays for the neural correction of FastPM particles (notes sec:emu).

For one output of a matched FastPM / pkdgrav3 pair (same ICs, same IDs) every quantity is put on the Lagrangian
grid: particle ID = qx + N (qy + N qz) (pkdgrav3 convention, also in FastPM's .pkc), Lagrangian position
(q + 0.5) L/N, array index [c, qx, qy, qz]. Channels (float16 by default; lattice units u = L/N for lengths,
100 km/s for velocities):

    0-2   psi_F   FastPM displacement x_F - q (periodic)            input
    3-5   v_F     FastPM peculiar velocity                           input
    6-8   psi_L   linear (Zel'dovich) displacement at the output z   input
    9-11  d_psi   x_P - x_F (periodic)                               target
    12-14 d_v     v_P - v_F                                          target

psi_L is computed from FastPM's real-space linear density (write_linearr: bigfile block LinearDensityR, the mesh of
the particle grid, point (i,j,k) = lattice (qx,qy,qz)): psi(k) = i k delta(k) / k^2, times D(z)/D(zlin) of flat
matter + Lambda. FastPM stores the linear density at z = 0 (it rescales the input P(k), given at
linear_density_redshift = 49, to z = 0), so zlin = 0; the check at z = 12 gives amplitude 1.00 with that.
--check-step compares it with FastPM's displacement at an early output (correlation and amplitude per component),
which tests the axis order and the sign.

    prep_emu.py --pp POSTPROCESS --fpm DIR --pkd DIR --lin DIR/LinearDensityR --step 2126 --out PREFIX
                [--check-step 124] [--N 512] [--L 50] [--om 0.3137721] [--float32]
writes PREFIX.npy (15, N, N, N) and PREFIX.json (units, z, D ratio, channel rms, checks).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.fft as sfft
from scipy.integrate import quad

CHANNELS = ['psiF_x', 'psiF_y', 'psiF_z', 'vF_x', 'vF_y', 'vF_z', 'psiL_x', 'psiL_y', 'psiL_z',
            'dpsi_x', 'dpsi_y', 'dpsi_z', 'dv_x', 'dv_y', 'dv_z']
VUNIT = 100.0  # km/s


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def growth(a, om):
    """linear growth D(a) of flat matter + Lambda, normalised to a at early times"""
    E = lambda x: np.sqrt(om / x ** 3 + 1 - om)
    return 2.5 * om * E(a) * quad(lambda x: 1.0 / (x * E(x)) ** 3, 0, a, epsabs=0, epsrel=1e-10)[0]


def read_bigfile_real(path, N):
    """FastPM real field written by write_complex: complex64 (N, N, N/2+1) = float32 (N, N, N+2), padded rows"""
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:0] = [here, os.path.join(here, '..', 'tools')]
    from bigfile_np import read_block
    a = read_block(path)
    if a.dtype != np.complex64 or a.size != N * N * (N // 2 + 1):
        raise SystemExit('%s: unexpected %s, %d elements' % (path, a.dtype, a.size))
    r = a.view(np.float32).reshape(N, N, N + 2)
    return np.ascontiguousarray(r[:, :, :N])


def za_displacement(delta, L, workers):
    """psi (3, N, N, N) float32 in Mpc/h with div psi = -delta"""
    N = delta.shape[0]
    dk = sfft.rfftn(delta.astype(np.float64), workers=workers)
    k1 = 2 * np.pi * sfft.fftfreq(N, d=L / N)
    kz = 2 * np.pi * sfft.rfftfreq(N, d=L / N)
    kx, ky, kz = k1[:, None, None], k1[None, :, None], kz[None, None, :]
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2[0, 0, 0] = 1.0
    out = np.empty((3,) + delta.shape, np.float32)
    for d, kd in enumerate((kx, ky, kz)):
        f = 1j * kd / k2 * dk
        f[0, 0, 0] = 0
        out[d] = sfft.irfftn(f, s=delta.shape, workers=workers)
    return out


def read_pkc(d, step, pp, threads):
    sys.path.insert(0, pp)
    from pkcreader import PkcSnapshot
    s = PkcSnapshot(os.path.join(d, 'snap.%05d' % step), threads=threads)
    r = s.read(fields=('pos', 'vel', 'ids'))
    return r['pos'], r['vel'], r['ids'], s


def lattice_index(ids, N):
    """flat index qx N^2 + qy N + qz of the [c, qx, qy, qz] grid from ID = qx + N (qy + N qz)"""
    ids = ids.astype(np.int64)
    qx, qy, qz = ids % N, (ids // N) % N, ids // (N * N)
    return (qx * N + qy) * N + qz, np.stack([qx, qy, qz], 1)


def on_grid(pos, vel, ids, N, L):
    """psi (3, N^3) in lattice units and v (3, N^3) in VUNIT, float32, in grid order"""
    u = L / N
    g, q = lattice_index(ids, N)
    if len(np.unique(g)) != N ** 3:
        raise SystemExit('IDs do not cover the lattice')
    psi = np.empty((3, N ** 3), np.float32)
    v = np.empty((3, N ** 3), np.float32)
    for d in range(3):
        x = pos[:, d].astype(np.float64) / u - (q[:, d] + 0.5)
        psi[d, g] = (x + N / 2) % N - N / 2
        v[d, g] = vel[:, d] / VUNIT
    return psi, v


def corr_amp(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b))), float(np.dot(a, b) / np.dot(b, b))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pp', required=True, help='sahyadri post-process directory (pkcreader)')
    ap.add_argument('--fpm', required=True)
    ap.add_argument('--pkd', required=True)
    ap.add_argument('--lin', required=True, help='LinearDensityR block of write_linearr')
    ap.add_argument('--step', type=int, required=True)
    ap.add_argument('--check-step', type=int, default=0, help='early FastPM output to test psi_L against')
    ap.add_argument('--N', type=int, default=512)
    ap.add_argument('--L', type=float, default=50.0)
    ap.add_argument('--om', type=float, default=0.3137721)
    ap.add_argument('--zlin', type=float, default=0.0, help='redshift of the stored linear field (FastPM: 0)')
    ap.add_argument('--float32', action='store_true')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    N, L, u = a.N, a.L, a.L / a.N
    meta = dict(N=N, L=L, length_unit_mpch=u, velocity_unit_kms=VUNIT, channels=CHANNELS, step=a.step,
                fpm=a.fpm, pkd=a.pkd, lin=a.lin)

    log('linear field', a.lin)
    delta = read_bigfile_real(a.lin, N)
    meta['delta_lin_rms'] = float(delta.std())
    meta['zlin'] = a.zlin
    psiL49 = za_displacement(delta, L, a.threads) / u
    del delta
    log('psi_L(z=%g) rms %.4f u' % (a.zlin, float(psiL49.std())))
    D49 = growth(1 / (1 + a.zlin), a.om)          # D at the redshift of the stored field

    if a.check_step:
        x, v, i, s = read_pkc(a.fpm, a.check_step, a.pp, a.threads)
        psi, _ = on_grid(x, v, i, N, L)
        r = D49 and growth(s.scale, a.om) / D49
        chk = {}
        for d in range(3):
            c, amp = corr_amp(psi[d], psiL49[d].ravel() * r)
            chk['xyz'[d]] = dict(corr=c, amp=amp)
        # wrong orders would give ~0: also test the transposed field for x
        c_t, _ = corr_amp(psi[0], np.ascontiguousarray(psiL49[2].transpose(2, 1, 0)).ravel() * r)
        meta['check'] = dict(step=a.check_step, z=s.redshift, D_ratio=r, per_component=chk, corr_x_vs_transposed=c_t)
        log('check at z=%.3f: %s; x against the transposed field %.3f' % (
            s.redshift, ', '.join('%s corr %.4f amp %.4f' % (k, v_['corr'], v_['amp']) for k, v_ in chk.items()), c_t))
        del x, v, i, psi

    log('FastPM', a.fpm, a.step)
    x, v, i, s = read_pkc(a.fpm, a.step, a.pp, a.threads)
    z, scale = s.redshift, s.scale
    psiF, vF = on_grid(x, v, i, N, L)
    meta['mean_psiF'] = psiF.mean(1).tolist()
    del x, v, i
    log('pkdgrav3', a.pkd, a.step)
    x, v, i, sP = read_pkc(a.pkd, a.step, a.pp, a.threads)
    if abs(sP.redshift - z) > 1e-4:
        raise SystemExit('redshifts differ: %g %g' % (z, sP.redshift))
    psiP, vP = on_grid(x, v, i, N, L)
    meta['mean_psiP'] = psiP.mean(1).tolist()
    del x, v, i
    Dr = growth(scale, a.om) / D49
    meta.update(z=z, a=scale, D_ratio_to_zlin=Dr)

    dt = np.float32 if a.float32 else np.float16
    out = np.lib.format.open_memmap(a.out + '.npy', mode='w+', dtype=dt, shape=(15, N, N, N))
    rms = {}
    for d in range(3):
        dpsi = (psiP[d] - psiF[d] + N / 2) % N - N / 2
        cols = {d: psiF[d], 3 + d: vF[d], 6 + d: psiL49[d].ravel() * Dr, 9 + d: dpsi, 12 + d: vP[d] - vF[d]}
        for c, arr in cols.items():
            out[c] = arr.reshape(N, N, N).astype(dt)
            rms[CHANNELS[c]] = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    out.flush()
    meta['rms'] = rms
    c, amp = corr_amp(psiF, psiL49.reshape(3, -1) * Dr)
    meta['corr_psiF_psiL'] = dict(corr=c, amp=amp)
    meta['rms_dpsi_kpch'] = 1e3 * u * float(np.sqrt(sum(rms['dpsi_' + k] ** 2 for k in 'xyz')))
    json.dump(meta, open(a.out + '.json', 'w'), indent=1)
    log('z=%.3f D/D49=%.2f; corr(psi_F, psi_L) %.3f amp %.3f; rms d_psi %.1f kpc/h, d_v %.1f km/s -> %s.npy' % (
        z, Dr, c, amp, meta['rms_dpsi_kpch'],
        VUNIT * float(np.sqrt(sum(rms['dv_' + k] ** 2 for k in 'xyz'))), a.out))


if __name__ == '__main__':
    main()
