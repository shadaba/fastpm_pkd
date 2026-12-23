#!/usr/bin/env python3
"""Read one output of FastPM and of pkdgrav3 with the same pkcreader calls and compare what comes out:
header fields, PkcSnapshot attributes, info JSON, cosmology, and block 0 of each subsample (ranges, units).

    pkc_format_check.py FASTPM_PREFIX PKDGRAV3_PREFIX      (prefix = .../snap.02126)
FastPM snapshots are opened with partial=True (0.8 % of the particles). pkcreader comes from $SAHYADRI_PP (default:
the production sandbox on pawna). Fields that differ are starred.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get('SAHYADRI_PP', '/user/shadab/sahyadri_prod/sahyadri-sandbox/scripts/post-process'))
from pkcreader import PkcSnapshot  # noqa: E402

ATTR = ['redshift', 'scale', 'Lbox', 'npart', 'mpart', 'Om', 'Olam', 'hubble', 'percents', 'lattice_n',
        'has_potential', 'pot_step']


def short(v):
    if isinstance(v, float):
        return '%.10g' % v
    if isinstance(v, list):
        return '[' + ', '.join(short(x) for x in v) + ']'
    return str(v)


def main():
    snaps = {}
    for name, prefix in (('FastPM', sys.argv[1]), ('pkdgrav3', sys.argv[2])):
        s = PkcSnapshot(prefix, partial=True)
        snaps[name] = s
        print('%-8s %s: %d files, %d particles present (%.4f%%), subsamples present %s' % (
            name, prefix, len(s.files), s.count(), 100.0 * s.count() / s.npart,
            sorted({short(f.percent) for f in s.files})))
    F, P = snaps['FastPM'], snaps['pkdgrav3']
    print('\nPkcSnapshot attributes             FastPM | pkdgrav3')
    for a in ATTR:
        vf, vp = getattr(F, a), getattr(P, a)
        same = (np.allclose(vf, vp, rtol=1e-9) if isinstance(vf, float) else vf == vp)
        print('  %-14s %s  %s | %s' % (a, ' ' if same else '*', short(vf), short(vp)))
    print('\nheader fields (file 0)')
    hf, hp = F.files[0].header, P.files[0].header
    for k in sorted(set(hf) | set(hp)):
        if k in ('info', 'cosmology', 'percents'):
            continue
        vf, vp = hf.get(k), hp.get(k)
        same = vf == vp or (isinstance(vf, float) and isinstance(vp, float) and np.isclose(vf, vp, rtol=1e-9))
        print('  %-16s %s  %s | %s' % (k, ' ' if same else '*', short(vf), short(vp)))
    print('\nbinary cosmology block (version 3)')
    for k in sorted(set(hf['cosmology']) | set(hp['cosmology'])):
        vf, vp = hf['cosmology'].get(k), hp['cosmology'].get(k)
        same = vf is not None and vp is not None and np.isclose(vf, vp, rtol=1e-6)
        print('  %-16s %s  %s | %s' % (k, ' ' if same else '*', short(vf), short(vp)))
    print('\ninfo JSON: top-level keys')
    print('  FastPM  :', sorted(F.info.keys()))
    print('  pkdgrav3:', sorted(P.info.keys()))
    print('merged cosmology (info + binary), keys in either')
    for k in sorted(set(F.cosmology) | set(P.cosmology)):
        vf, vp = F.cosmology.get(k), P.cosmology.get(k)
        try:
            same = np.isclose(float(vf), float(vp), rtol=1e-6)
        except (TypeError, ValueError):
            same = vf == vp
        print('  %-18s %s  %s | %s' % (k, ' ' if same else '*', short(vf), short(vp)))
    print('\nblock 0 of each subsample file 0, through PkcSnapshot.read (pos Mpc/h, vel km/s)')
    for name, s in snaps.items():
        for pct in sorted({f.percent for f in s.files}):
            f = [x for x in s.files if abs(x.percent - pct) < 1e-9][0]
            X, V, ids = f.block(0)
            h = f.header
            pos = (X + 0.5) / h['q'] * h['box_size']
            vel = V * h['vel_step']
            print('  %-8s s=%-5s n=%6d pos [%.4f, %.4f) vel rms %.1f km/s, |v|max %.0f; ids %s [%d, %d]' % (
                name, short(pct), len(ids), pos.min(), pos.max(), np.sqrt((vel ** 2).sum(1).mean()),
                np.abs(vel).max(), ids.dtype, ids.min(), ids.max()))
    # the high-level read of the whole present set with identical calls
    for name, s in snaps.items():
        d = s.read(fields=('pos', 'vel', 'ids'), subsamples=[sorted({f.percent for f in s.files})[0]])
        print('  read() %-8s smallest subsample: pos %s %s, vel %s %s, ids %s %s' % (
            name, d['pos'].shape, d['pos'].dtype, d['vel'].shape, d['vel'].dtype, d['ids'].shape, d['ids'].dtype))


if __name__ == '__main__':
    main()
