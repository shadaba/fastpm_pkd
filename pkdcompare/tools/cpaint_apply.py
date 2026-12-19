#!/usr/bin/env python
"""Paint c_NFW onto FastPM on-the-fly halos with a cpaint calibration; writes out_<snap>.cpaint next to the
out_<snap>.fofso / .vahc files (or into --outdir): haloID, c_paint, rs_paint (kpc/h comoving, Rvir / c_paint),
logc_mean (the model mean; normal-score model: the conditional median), model (1 mass + environment, 0 mass only: no vahc row), Mvir_map (mapped mass).

usage: cpaint_apply.py --pp POSTPROCESS --cal calib.json --otf HALODIR [--snaps all|a,b,..] [--seed 12345] [--outdir D]
"""
import argparse
import glob
import os
import re
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpaint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--pp', required=True)
ap.add_argument('--cal', required=True)
ap.add_argument('--otf', required=True)
ap.add_argument('--snaps', default='all')
ap.add_argument('--seed', type=int, default=12345)
ap.add_argument('--outdir')
ap.add_argument('--no-shift', action='store_true')
ap.add_argument('--no-map', action='store_true', help='diagnostic: ignore the mass map')
ap.add_argument('--box', type=float, help='box of the run (host rule without pid; default: the calibration box)')
ap.add_argument('--resid', choices=['gauss', 'emp'], help='diagnostic: override the residual model')
a = ap.parse_args()
sys.path.insert(0, a.pp)
import halo_table_io as hti  # noqa: E402
import pandas as pd  # noqa: E402

cal = cpaint.load(a.cal)
od = a.outdir or a.otf
os.makedirs(od, exist_ok=True)
if a.snaps == 'all':
    snaps = sorted(int(re.search(r'out_(\d+)\.fofso$', f).group(1)) for f in glob.glob(os.path.join(a.otf, 'out_*.fofso')))
else:
    snaps = [int(v) for v in a.snaps.split(',')]
for s in snaps:
    o = hti.read_records(os.path.join(a.otf, 'out_%d.fofso' % s))
    vf = os.path.join(a.otf, 'out_%d.vahc' % s)
    if os.path.exists(vf):
        v = pd.DataFrame(hti.read_records(vf)).set_index('haloID').reindex(o['haloID'].astype(np.int64))
    else:
        v = pd.DataFrame({c: np.full(len(o), np.nan) for c in
                          ['b1'] + ['lam%d_R%dR200b' % (i, n) for i in (1, 2, 3) for n in (2, 4, 6, 8)]})
    mv = o['Mvir'].astype(float)
    host = cpaint.hosts(o, a.box or cal['box'])
    c, mu, model, mmap = cpaint.paint(cal, s, mv, v, o['haloID'], seed=a.seed, shift=not a.no_shift,
                                       mapmass=not a.no_map, resid=a.resid, host=host)
    rv = o['Rvir'].astype(float)
    rec = np.zeros(len(o), dtype=[('haloID', '<i8'), ('c_paint', '<f4'), ('rs_paint', '<f4'), ('logc_mean', '<f4'),
                                  ('model', '<i8'), ('Mvir_map', '<f4')])
    rec['haloID'] = o['haloID']; rec['c_paint'] = c; rec['rs_paint'] = np.where(rv > 0, rv / c, np.nan)
    rec['logc_mean'] = mu; rec['model'] = model; rec['Mvir_map'] = mmap
    e = cal['outputs'][str(s)]
    hdr = ('# c_NFW painted from P(log c | Mvir, alpha, delta at 2,4,8 R200b, b1) of pkdgrav3 Rockstar hosts '
           '(cpaint.py ' + cal.get('model', 'ols') + ' model, calibration %s, label %s, output %d%s, seed %d); rs_paint kpc/h comoving = Rvir / c_paint; '
           'Mvir_map = Mvir mapped to the pkdgrav3-equivalent mass (map %s; = Mvir if none)\n'
           '# haloID c_paint rs_paint logc_mean model Mvir_map\n' % (os.path.basename(a.cal), cal.get('label', ''), s,
                                                          ' fitted at output %d' % e['use'] if 'use' in e else '', a.seed, cal.get('map', 'none')))
    hti.write(os.path.join(od, 'out_%d.cpaint' % s), rec, hdr)
    print('snap %3d: %d halos, %.3f with environment model, median c %.2f' % (s, len(o), model.mean(), np.median(c)),
          flush=True)
