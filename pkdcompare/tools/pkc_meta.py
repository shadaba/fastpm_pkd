#!/usr/bin/env python3
"""pkdgrav3's .pkc header conventions for FastPM files, and an in-place header patch for files already written.

pkdgrav3 and FastPM .pkc files decode the same way (positions Mpc/h in [0, L), peculiar km/s, pkdgrav3 IDs), but
FastPM writers before 2026-12-23 filled four header items differently:
  - time: FastPM stored the scale factor; pkdgrav3 stores its code time (box 1, G = 1, H0 = sqrt(8 pi / 3));
  - vel_to_kms: FastPM stored 1 (it encodes km/s); pkdgrav3 stores its code velocity -> km/s factor,
    a L 100 / sqrt(8 pi / 3) (docs/report/extract_data.py uses it to convert pkdgrav3 HDF5 velocities). The decoded
    velocity is V * vel_step in both, whatever vel_to_kms says: it only records the writer's unit;
  - cosmology pivot: 0 against pkdgrav3's 0.05 (1/Mpc; informational for sigma8-normalised runs);
  - info JSON: box.n_grid held the force mesh (pkdgrav3: the particle lattice), and keys pkdgrav3 writes were
    missing (ic.fixed_amplitude, ic.phase_pi, cosmology derived values: H_z_kms_mpc, Omega_m_z, Omega_DE_z, age_gyr,
    hubble_time_gyr, comoving_distance_mpch, omega_b, omega_cdm, class, class_file, tf_file).
pkdgrav3 values here are for flat or curved matter + Lambda without radiation (the Sahyadri runs). FastPM writes
all of this itself from 2026-12-23 on (box.pm_n_grid keeps the force mesh); the patch gives the same header
(time to 5e-11) and moves the old box.n_grid to box.pm_n_grid.

    pkc_meta.py check <pkdgrav3 prefix> ...      compare these formulas with pkdgrav3 headers
    pkc_meta.py patch <FastPM file> ... --backup DIR [--dry-run]
                                                 rewrite time, vel_to_kms, pivot and info of FastPM files in place
                                                 (the original 4096-byte headers go to DIR first)
"""
import json
import math
import os
import struct
import sys

import numpy as np

HEADER_SIZE = 4096
OFF_VEL_TO_KMS, OFF_TIME = 64, 88
OFF_INFO, COSMO_OFFSET = 288, 4000
COSMO_KEYS = None                       # taken from pkcreader at run time (order of the binary block)
H0_CODE = math.sqrt(8 * math.pi / 3)    # pkdgrav3: H0 in code units
C_KMS = 299792.458


def _E(a, om, ol):
    ok = 1.0 - om - ol
    return math.sqrt(om / a**3 + ok / a**2 + ol)


def _S(a, om, ol):
    """a^(3/2) E(a), finite at a = 0"""
    return math.sqrt(om + (1.0 - om - ol) * a + ol * a**3)


def _simpson_u(g, a0, a1, n=4000):
    """int g(a(u)) du over u = a^(3/2) from a0 to a1 (Simpson)"""
    u = np.linspace(a0**1.5, a1**1.5, 2 * n + 1)
    y = np.array([g(x) for x in u**(2.0 / 3.0)])
    h = (u[-1] - u[0]) / (2 * n)
    return h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())


def _t(a, om, ol):
    """int_0^a da / (a E(a)) = (2/3) int du / S, in units of 1/H0"""
    return (2.0 / 3.0) * _simpson_u(lambda x: 1.0 / _S(x, om, ol), 0.0, a) if a > 0 else 0.0


def pkd_time(a, om, ol):
    """pkdgrav3 code time at scale factor a (H0 = sqrt(8 pi / 3))"""
    return _t(a, om, ol) / H0_CODE


def vel_to_kms(a, L):
    """pkdgrav3 code velocity -> peculiar km/s"""
    return a * L * 100.0 / H0_CODE


def derived(a, om, ol, h, ob=0.0):
    """the cosmology values pkdgrav3 adds to its info JSON at this output"""
    E = _E(a, om, ol)
    th = 977.792221 / (100.0 * h)                                   # 1/H0 in Gyr
    # comoving distance: int_a^1 da / (a^2 E) = (2/3) int du / (a S)
    chi = (C_KMS / 100.0) * (2.0 / 3.0) * _simpson_u(lambda x: 1.0 / (x * _S(x, om, ol)), a, 1.0) if a < 1 else 0.0
    return dict(H_z_kms_mpc=100.0 * h * E, Omega_m_z=om / a**3 / E**2, Omega_DE_z=ol / E**2,
                age_gyr=_t(a, om, ol) * th, hubble_time_gyr=th, comoving_distance_mpch=chi, omega_b=ob * h * h,
                omega_cdm=(om - ob) * h * h, **{'class': False}, class_file='', tf_file='')


def _pkcreader():
    sys.path.insert(0, os.environ.get('SAHYADRI_PP', '/user/shadab/sahyadri_prod/sahyadri-sandbox/scripts/post-process'))
    import pkcreader
    return pkcreader


def check(prefixes):
    """largest relative difference between these formulas and pkdgrav3's headers over the given snapshots"""
    pr = _pkcreader()
    worst = {}
    for p in prefixes:
        h = pr.PKCFile(sorted(__import__('glob').glob(p + '.s*.pkc'))[0]).header
        a = 1.0 / (1.0 + h['redshift'])
        info = json.loads(h['info'])['cosmology']
        got = dict(time=pkd_time(a, h['omega_m'], h['omega_l']), vel_to_kms=vel_to_kms(a, h['box_size']))
        ref = dict(time=h['time'], vel_to_kms=h['vel_to_kms'])
        d = derived(a, h['omega_m'], h['omega_l'], h['h'], info.get('Omega_b', 0.0))
        for k in ('H_z_kms_mpc', 'Omega_m_z', 'Omega_DE_z', 'age_gyr', 'hubble_time_gyr', 'comoving_distance_mpch',
                  'omega_b', 'omega_cdm'):
            got[k], ref[k] = d[k], info[k]
        for k in got:
            scale = max(abs(ref[k]), 1e-3 if k == 'comoving_distance_mpch' else 1e-12)
            r = abs(got[k] - ref[k]) / scale
            if k not in worst or r > worst[k][0]:
                worst[k] = (r, p.rsplit('/', 1)[-1], got[k], ref[k])
    for k, (r, p, g, f) in worst.items():
        print('%-24s max rel diff %.2e at %s (formula %.10g, pkdgrav3 %.10g)' % (k, r, p, g, f))
    return worst


@__import__('functools').lru_cache(maxsize=None)
def _values(a, om, ol, h, ob, L):
    return pkd_time(a, om, ol), vel_to_kms(a, L), derived(a, om, ol, h, ob)


def new_header(b):
    """(new 4096-byte header, summary) for a FastPM header b; raises if b is not a FastPM file"""
    pr = _pkcreader()
    h = pr.parse_header(b)
    info = json.loads(h['info'])
    if not str(info.get('code', '')).startswith('FastPM'):
        raise ValueError('not a FastPM file (info.code = %r)' % info.get('code'))
    a = 1.0 / (1.0 + h['redshift'])
    om, ol, L = h['omega_m'], h['omega_l'], h['box_size']
    t, vk, der = _values(a, om, ol, h['h'], info['cosmology'].get('Omega_b', 0.0), L)
    if info['box'].get('n_grid') != int(h['lattice_n']):
        info['box'].setdefault('pm_n_grid', info['box'].get('n_grid'))     # the force mesh, as the new writer
    info['box']['n_grid'] = int(h['lattice_n'])
    info['ic'].setdefault('fixed_amplitude', False)
    info['ic'].setdefault('phase_pi', 0)
    info['cosmology'].update(der)
    info['cosmology']['pivot'] = 0.05
    s = json.dumps(info, separators=(',', ':')).encode()
    if len(s) >= COSMO_OFFSET - OFF_INFO:
        raise ValueError('info JSON too long (%d bytes)' % len(s))
    out = bytearray(b[:HEADER_SIZE])
    struct.pack_into('<d', out, OFF_VEL_TO_KMS, vk)
    struct.pack_into('<d', out, OFF_TIME, t)
    out[OFF_INFO:COSMO_OFFSET] = s + b'\0' * (COSMO_OFFSET - OFF_INFO - len(s))
    keys = list(pr.COSMO_KEYS)
    struct.pack_into('<d', out, COSMO_OFFSET + 8 * keys.index('pivot'), 0.05)
    return bytes(out), dict(a=a, time=t, vel_to_kms=vk, info_bytes=len(s))


def patch(files, backup, dry=False):
    os.makedirs(backup, exist_ok=True)
    n = 0
    for fn in files:
        with open(fn, 'rb') as f:
            b = f.read(HEADER_SIZE)
        nb, s = new_header(b)
        if nb == b:
            continue
        bk = os.path.join(backup, os.path.basename(fn) + '.hdr')
        if not dry:
            if not os.path.exists(bk):                      # keep the first original
                with open(bk, 'wb') as f:
                    f.write(b)
            with open(fn, 'r+b') as f:
                f.write(nb)
        n += 1
    return n


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('check', 'patch'))
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--backup')
    ap.add_argument('--dry-run', action='store_true')
    A = ap.parse_args()
    if A.cmd == 'check':
        check(A.paths)
    else:
        if not A.backup:
            ap.error('patch needs --backup')
        print('patched %d of %d files' % (patch(A.paths, A.backup, A.dry_run), len(A.paths)))
