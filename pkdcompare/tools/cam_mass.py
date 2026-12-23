#!/usr/bin/env python3
"""FastPM -> pkdgrav3 host mass map conditional on local density (conditional abundance matching, CAM).

Why: FastPM hosts of a calibrated mass are 2-6 % more biased than pkdgrav3 hosts at z = 0 and up to 10 % near
z = 1-3 (notes, sec:r3cmp). In dense regions FastPM has more hosts and its masses run high, so a map of mass alone
keeps the counts but not which halos are counted.

What: FastPM's own Mvir is mapped to pkdgrav3's by abundance matching separately in bins of an environment
variable e, so that the joint distribution of (Mvir, e) of FastPM hosts is pkdgrav3's.
  - e = log10(1 + delta) at n R200b from the vahc tables (n = 2, 4 or 8). For FastPM it is read at the radius of
    the mapped mass (cpaint.tidal_at with dm = log10 Mvir/Mvir_fastpm of the tables), so both codes measure it at
    the pkdgrav3 scale.
  - bins: quantiles of e among pkdgrav3 hosts above 10^10.3; inside a bin cpaint.mass_map_am on the 0.1-dex
    knots; between the bins' FastPM median e the map is interpolated linearly (constant beyond the end bins).
  - hosts: pid = -1 and Mvir > 0 in both codes (as halo_cmp_pq.py).
Checks, per variant of the FastPM mass (tables = the L50 twin map of the production tables; am = mass-only
abundance matching on this run; cam = this map): host counts and mean per-halo b1 (production estimator,
k < 0.1) against pkdgrav3 per 0.5-dex bin, and median e per bin. With --half the maps are fitted on x < L/2 and
checked on x >= L/2 (and the other way), so the check is out of sample.

Other environment variables (--env, comma-separated; each gets its own map and checks):
  - e2, e4, e8: log10(1 + delta) at 2, 4, 8 R200b as above;
  - f<R>: log10(1 + delta) in a Gaussian of R Mpc/h at the host, from each code's own particles (FastPM's 0.8 %
    subsample and the same IDs in pkdgrav3's s01 file; CIC on --ng^3, window divided out), so it is measured at
    the same comoving scale in both codes (needs --fpm-pkc, --pkd-pkc, --steps);
  - b1: the per-halo large-scale bias of the tables (k < 0.1 h/Mpc), the same field in both codes.

    cam_mass.py --fpm <FastPM pq dir> --pkd <pkdgrav3 parquet dir> --snaps 100,52,20 --out PREFIX
        [--env e4,f2,b1] [--nbins 8] [--half] [--save-mass DIR --save-env e4] [--nproc 3]
        [--host-rule cal [--host-rfac F]] [--mass-cap K --cal CAL.json]
        [--fpm-pkc DIR --pkd-pkc DIR --steps output_steps.txt --ng 512 --workers 8]
Writes PREFIX.json and PREFIX.txt; with --save-mass, DIR/out_<snap>_Mcam.npy: the CAM mass of every row of
FastPM's basic table (hosts; other rows keep the table's Mvir), for halo_cmp_pq.py --fmass.

--mass-cap K (with --host-rule cal and --cal, the calibration the tables were made with): FastPM's own mass becomes
min(Mvir_fastpm, K Mfof), the halo's own FOF or split-host particles, and Rvir_fastpm scales as M^(1/3); the
calibrated mass and radius of the host rule are the calibration's map of the capped mass. In-run SO masses count
every particle in the sphere, so a small core just outside a bigger halo collects its neighbour's particles
(notes sec:steps512: median log Mvir/Mfof +0.5 to +1.2 for the in-run hosts that Rockstar does not find); Rockstar
counts only the halo's own particles (STRICT_SO_MASSES = 0). The cap emulates that from the tables.
--cap-split: the cap applies to split hosts only (flags_fastpm bit 9).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpaint  # noqa: E402

L = 200.0
LMIN_BINS = 10.3                        # e-bin edges from pkdgrav3 hosts above this log10 Mvir
MB = [(10.0, 10.5), (10.5, 11.0), (11.0, 11.5), (11.5, 12.0), (12.0, 12.5), (12.5, 13.0), (13.0, 13.5),
      (13.5, 14.0), (14.0, 15.0)]


def host_rule(x, m, r_kpc, rfac=1.0, workers=8, box=None):
    """Rockstar's host rule: a halo whose centre lies within rfac * Rvir of a more massive halo (equal mass: the
    lower row is the bigger) is a subhalo. x (n, 3) in [0, L) Mpc/h, Rvir in kpc/h; returns the subhalo flags.
    (pkdgrav3's tables order by Vmax; there the two orders agree for 99.5 % of subhalos.)"""
    import itertools
    from scipy.spatial import cKDTree
    n = len(m)
    t = cKDTree(x, boxsize=L if box is None else box)
    sub = np.zeros(n, bool)
    rad = rfac * r_kpc / 1000.0
    for s in range(0, n, 1 << 20):
        j = np.arange(s, min(n, s + (1 << 20)))
        lst = t.query_ball_point(x[j], rad[j], workers=workers, return_sorted=False)
        cnt = np.fromiter((len(a) for a in lst), np.int64, len(lst))
        i = np.fromiter(itertools.chain.from_iterable(lst), np.int64, int(cnt.sum()))
        jj = np.repeat(j, cnt)
        k = (m[i] < m[jj]) | ((m[i] == m[jj]) & (i > jj))
        sub[i[k]] = True
    return sub


def read(d, snap, fastpm, rule='table', rfac=1.0, workers=8, cap=None, cal=None, cap_split=False):
    """hosts of one output: dict of arrays (lm, lm_own, x, b1, e at 2/4/8 R200b) and the host rows.
    FastPM hosts by rule: 'table' = pid of the tables (the OTF host rule with FastPM's own Rvir); 'own' = the same
    rule recomputed here with Mvir_fastpm, Rvir_fastpm (a check of host_rule); 'cal' = with the calibrated Mvir,
    Rvir of the tables, Rvir times rfac."""
    import pyarrow.parquet as pq
    cols = ['id', 'pid', 'Mvir', 'x', 'y', 'z', 'b1'] + (['Mvir_fastpm'] if fastpm else [])
    if fastpm and rule != 'table':
        cols += ['Rvir', 'Rvir_fastpm']
    if fastpm and cap and (rule != 'cal' or cal is None):
        raise ValueError('--mass-cap needs --host-rule cal and --cal')
    b = pq.read_table(os.path.join(d, 'out_%d_basic.parquet' % snap), columns=cols)
    g = {c: b.column(c).to_numpy() for c in cols}
    if fastpm and cap:               # Mfof is in the extended table: same rows in the same order (no id column)
        e = pq.read_table(os.path.join(d, 'out_%d_extended.parquet' % snap), columns=['Mfof', 'flags_fastpm'])
        if e.num_rows != b.num_rows:
            raise RuntimeError('%s out_%d: basic and extended row counts differ' % (d, snap))
        g['Mfof'] = e.column('Mfof').to_numpy()
        g['split'] = ((e.column('flags_fastpm').to_numpy().astype(np.int64) >> 9) & 1).astype(bool)
        del e
    v = pq.read_table(os.path.join(d, 'out_%d_vahc.parquet' % snap), columns=['haloID'] + cpaint.VAHC_COLS)
    if v.num_rows != b.num_rows or not np.array_equal(v.column('haloID').to_numpy(), g['id']):
        raise RuntimeError('%s out_%d: basic and vahc rows differ' % (d, snap))
    m = g['Mvir'].astype(np.float64)
    host = (g['pid'] == -1) & (m > 0)
    info = None
    if fastpm:
        host &= g['Mvir_fastpm'] > 0
        if cap:                                        # own mass capped at cap x own particles; calibrated again
            mo = g['Mvir_fastpm'].astype(np.float64)
            mk = np.where(mo > 0, np.minimum(mo, cap * g['Mfof'].astype(np.float64)), 0.0)
            if cap_split:                              # split hosts only (flags_fastpm bit 9)
                mk = np.where(g['split'], mk, np.where(mo > 0, mo, 0.0))
            pos = mk > 0
            mc = np.zeros(len(mk))
            mc[pos] = cpaint.map_mass(cpaint.model_for(cal, snap), mk[pos])[0]
            fr = np.ones(len(mk))
            fr[pos] = np.cbrt(mk[pos] / mo[pos])
            g['Rvir_fastpm'] = g['Rvir_fastpm'].astype(np.float64) * fr
            g['Rvir'] = np.where(pos, g['Rvir_fastpm'] * np.cbrt(mc / np.where(pos, mk, 1.0)), 0.0)
            capped = int((pos & (mk < mo)).sum())
            g['Mvir_fastpm'], g['Mvir'] = mk, mc
            m = mc
            host &= mk > 0
        if rule != 'table':
            ok = np.where((m > 0) & (g['Mvir_fastpm'] > 0))[0]
            own = rule == 'own'
            mm = (g['Mvir_fastpm'] if own else g['Mvir'])[ok].astype(np.float64)
            rr = (g['Rvir_fastpm'] if own else g['Rvir'])[ok].astype(np.float64)
            xx = np.stack([g[c][ok].astype(np.float64) for c in 'xyz'], 1) % L
            sub = host_rule(xx, mm, rr, 1.0 if own else rfac, workers)
            new = np.zeros(len(m), bool)
            new[ok[~sub]] = True
            info = dict(rule=rule, rfac=rfac, hosts_table=int(host.sum()), hosts_rule=int(new.sum()),
                        table_not_rule=int((host & ~new).sum()), rule_not_table=int((new & ~host).sum()))
            if cap:
                info.update(cap=cap, cap_split=bool(cap_split), capped=capped)
            host = new
    rows = np.where(host)[0]
    vh = {c: v.column(c).to_numpy()[rows].astype(np.float64) for c in cpaint.VAHC_COLS}
    out = dict(rows=rows, n_rows=b.num_rows, lm=np.log10(m[rows]), b1=g['b1'][rows].astype(np.float64), rule=info,
               x=np.stack([g[c][rows].astype(np.float64) for c in 'xyz'], 1) % L)
    if fastpm:
        out['lm_own'] = np.log10(g['Mvir_fastpm'][rows].astype(np.float64))
        dm = out['lm'] - out['lm_own']                 # the tables' mass map: environment at the mapped radius
    for n in (2, 4, 8):
        _, dl = cpaint.tidal_at(vh, n, dm) if fastpm else cpaint.tidal(vh, n)
        out['e%d' % n] = np.where(np.isfinite(dl), np.log10(np.maximum(1 + dl, 1e-3)), np.nan)
    return out


def fixed_env(snap, A, F, P, radii):
    """log10(1 + delta_R) at the hosts of both codes, R in Mpc/h (Gaussian), from FastPM's subsample and the same
    IDs in pkdgrav3 (as halo_cmp_pq.matter_field)"""
    import glob
    import scipy.fft
    from scipy.ndimage import map_coordinates
    import meshpk
    from pk_pkc import read_files
    rows = [l.split() for l in open(A.steps) if l.strip() and not l.startswith('#')]
    step = int(rows[snap][0])
    xf, _, idf, _ = read_files(sorted(glob.glob(os.path.join(A.fpm_pkc, 'snap.%05d.s*.pkc' % step))))
    xp, _, idp, _ = read_files(sorted(glob.glob(os.path.join(A.pkd_pkc, 'snap.%05d.s01.*.pkc' % step))))
    o = np.argsort(idp)
    j = np.minimum(np.searchsorted(idp[o], idf), len(o) - 1)
    if not np.array_equal(idp[o][j], idf):
        raise RuntimeError('step %d: FastPM IDs missing in pkdgrav3 s01' % step)
    xp = xp[o[j]]
    del idp, o, j
    Ng = A.ng
    kf = 2 * np.pi / L
    kx = np.fft.fftfreq(Ng, 1.0 / Ng) * kf
    kz = np.fft.rfftfreq(Ng, 1.0 / Ng) * kf
    k2 = kx[:, None, None]**2 + kx[None, :, None]**2 + kz[None, None, :]**2
    for code, x, H in (('F', xf, F), ('P', xp, P)):
        dk = meshpk.delta_k(meshpk.cic(x, L, Ng), workers=A.workers)
        g = H['x'] / (L / Ng)                                   # grid units, cell centres at integers (CIC)
        for R in radii:
            d = scipy.fft.irfftn(dk * np.exp(-0.5 * k2 * R * R), s=(Ng, Ng, Ng), workers=A.workers)
            v = map_coordinates(d.astype(np.float32), g.T, order=1, mode='grid-wrap')
            H['f%g' % R] = np.log10(np.maximum(1 + v, 1e-3))
            del d
        del dk
    return step


def am(lm_own, lm_ref):
    """mass-only abundance matching: dm on cpaint.MKNOTS"""
    return np.asarray(cpaint.mass_map_am([10**lm_own], [10**lm_ref]))


def fit(F, P, key, nbins, selF=None, selP=None):
    """CAM map: e-bin edges (pkdgrav3 quantiles), FastPM median e per bin, dm per bin on MKNOTS, and plain AM"""
    sF = np.ones(len(F['lm']), bool) if selF is None else selF
    sP = np.ones(len(P['lm']), bool) if selP is None else selP
    eF, eP = F[key], P[key]
    ref = eP[sP & (P['lm'] > LMIN_BINS) & np.isfinite(eP)]
    edges = np.quantile(ref, np.linspace(0, 1, nbins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    dm, cen, nF, nP = [], [], [], []
    for i in range(nbins):
        bF = sF & (eF >= edges[i]) & (eF < edges[i + 1])
        bP = sP & (eP >= edges[i]) & (eP < edges[i + 1])
        dm.append(am(F['lm_own'][bF], P['lm'][bP]))
        cen.append(float(np.median(eF[bF & (F['lm_own'] > LMIN_BINS - 0.2)])))
        nF.append(int(bF.sum()))
        nP.append(int(bP.sum()))
    return dict(key=key, edges=[float(x) for x in edges[1:-1]], centres=cen, dm=np.array(dm), nF=nF, nP=nP,
                dm_all=am(F['lm_own'][sF], P['lm'][sP]))


def apply(cam, lm_own, e):
    """log10 of the CAM mass: dm interpolated in mass on the knots and linearly in e between bin centres"""
    D = np.stack([np.interp(lm_own, cpaint.MKNOTS, d) for d in cam['dm']])          # (nbins, n)
    c = np.asarray(cam['centres'])
    ee = np.where(np.isfinite(e), e, np.nan)
    j = np.clip(np.searchsorted(c, ee) - 1, 0, len(c) - 2)
    w = np.clip((ee - c[j]) / (c[j + 1] - c[j]), 0.0, 1.0)
    r = np.arange(len(lm_own))
    out = lm_own + (1 - w) * D[j, r] + w * D[j + 1, r]
    nan = ~np.isfinite(ee)
    out[nan] = lm_own[nan] + np.interp(lm_own[nan], cpaint.MKNOTS, cam['dm_all'])
    return out


def check(lmF, F, P, selF, selP, key):
    """per 0.5-dex bin: N_F/N_P, mean b1 F/P (error from the two standard errors), median e F and P"""
    rows = []
    for lo, hi in MB:
        bF = selF & (lmF >= lo) & (lmF < hi)
        bP = selP & (P['lm'] >= lo) & (P['lm'] < hi)
        nF, nP = int(bF.sum()), int(bP.sum())
        if nP < 50 or nF < 50:
            rows.append(dict(lo=lo, hi=hi, nF=nF, nP=nP))
            continue
        mF, mP = F['b1'][bF].mean(), P['b1'][bP].mean()
        sF, sP = F['b1'][bF].std() / np.sqrt(nF), P['b1'][bP].std() / np.sqrt(nP)
        eF, eP = F[key][bF], P[key][bP]
        rows.append(dict(lo=lo, hi=hi, nF=nF, nP=nP, nratio=nF / nP, b1F=float(mF), b1P=float(mP),
                         bratio=float(mF / mP), berr=float(np.hypot(sF, sP * mF / mP) / mP),
                         eF=float(np.nanmedian(eF)), eP=float(np.nanmedian(eP))))
    return rows


def one(job):
    snap, A = job
    t0 = time.time()
    F, P = (read(A.fpm, snap, True, A.host_rule, A.host_rfac, A.workers, A.mass_cap, A.cal_json, A.cap_split),
            read(A.pkd, snap, False))
    keys = A.env.split(',')
    radii = sorted({float(k[1:]) for k in keys if k.startswith('f')})
    out = dict(snap=snap, nF=len(F['lm']), nP=len(P['lm']), envs={}, host_rule=F['rule'])
    if radii:
        out['step'] = fixed_env(snap, A, F, P, radii)
    allF, allP = np.ones(len(F['lm']), bool), np.ones(len(P['lm']), bool)
    splits = [('all', allF, allP, allF, allP)]
    if A.half:
        lF, lP = F['x'][:, 0] < L / 2, P['x'][:, 0] < L / 2
        splits += [('fit x<L/2, check x>=L/2', lF, lP, ~lF, ~lP), ('fit x>=L/2, check x<L/2', ~lF, ~lP, lF, lP)]
    for key in keys:
        r = dict(checks={})
        for name, fF, fP, cF, cP in splits:
            cam = fit(F, P, key, A.nbins, fF, fP)
            lm_am = F['lm_own'] + np.interp(F['lm_own'], cpaint.MKNOTS, cam['dm_all'])
            lm_cam = apply(cam, F['lm_own'], F[key])
            r['checks'][name] = dict(tables=check(F['lm'], F, P, cF, cP, key), am=check(lm_am, F, P, cF, cP, key),
                                     cam=check(lm_cam, F, P, cF, cP, key))
            if name == 'all':
                r['cam'] = dict(cam, dm=cam['dm'].tolist(), dm_all=cam['dm_all'].tolist())
                if A.save_mass and key == A.save_env:
                    import pyarrow.parquet as pq
                    m = pq.read_table(os.path.join(A.fpm, 'out_%d_basic.parquet' % snap),
                                      columns=['Mvir']).column('Mvir').to_numpy().astype(np.float64)
                    m[F['rows']] = 10**(lm_cam if A.save_variant == 'cam' else lm_am)
                    np.save(os.path.join(A.save_mass, 'out_%d_Mcam.npy' % snap), m.astype(np.float32))
                    if A.host_rule != 'table':               # the hosts of the rule, for halo_cmp_pq.py --fmass
                        h = np.zeros(F['n_rows'], bool)
                        h[F['rows']] = True
                        np.save(os.path.join(A.save_mass, 'out_%d_host.npy' % snap), h)
        out['envs'][key] = r
    out['seconds'] = time.time() - t0
    return out


def report(res, A):
    lines = ['# FastPM host mass: tables (L50 twin map) | am (mass-only, this run) | cam (in %d bins of the environment)'
             % A.nbins,
             '# per 0.5-dex bin: N_F/N_P and mean b1 F/P (+- from the standard errors; F and P share the field, so'
             ' this is conservative); median environment F (tables, am, cam) | P']
    for key in A.env.split(','):
        lines.append('########## environment %s' % key)
        for r in res:
            e = r['envs'][key]
            lines.append('=== output %d: hosts FastPM %d, pkdgrav3 %d (%.0f s)' % (r['snap'], r['nF'], r['nP'],
                                                                               r['seconds']))
            if r.get('host_rule'):
                lines.append('  host rule %s' % json.dumps(r['host_rule']))
            lines.append('  bin edges %s' % ' '.join('%.3f' % x for x in e['cam']['edges']))
            for name, ch in e['checks'].items():
                lines.append('  -- %s' % name)
                for i, row in enumerate(ch['cam']):
                    if 'bratio' not in row:
                        continue
                    t, a = ch['tables'][i], ch['am'][i]
                    lines.append('  %4.1f-%4.1f N %.3f %.3f %.3f | b1 %.3f %.3f %.3f +- %.3f | env %.3f %.3f %.3f | %.3f'
                                 % (row['lo'], row['hi'], t.get('nratio', np.nan), a.get('nratio', np.nan),
                                    row['nratio'], t.get('bratio', np.nan), a.get('bratio', np.nan), row['bratio'],
                                    row['berr'], t.get('eF', np.nan), a.get('eF', np.nan), row['eF'], row['eP']))
    open(A.out + '.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fpm', required=True)
    ap.add_argument('--pkd', required=True)
    ap.add_argument('--snaps', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--env', default='e4')
    ap.add_argument('--save-env', default='e4', help='environment whose map --save-mass writes')
    ap.add_argument('--save-variant', default='cam', choices=['cam', 'am'],
                    help='with --save-mass: the conditional map (cam) or the mass-only map of this run (am)')
    ap.add_argument('--host-rule', default='table', choices=['table', 'own', 'cal'],
                    help='FastPM hosts: table pid; own = host rule recomputed with Rvir_fastpm (check); cal = with '
                         'the calibrated Rvir')
    ap.add_argument('--host-rfac', type=float, default=1.0, help='with --host-rule cal: Rvir multiplied by this')
    ap.add_argument('--mass-cap', type=float, help='own mass min(Mvir_fastpm, K Mfof) (needs --host-rule cal, --cal)')
    ap.add_argument('--cal', help='calibration JSON of the tables (its mass map), for --mass-cap')
    ap.add_argument('--cap-split', action='store_true', help='with --mass-cap: cap the split hosts only (flags bit 9)')
    ap.add_argument('--pp', default='/user/shadab/sahyadri_prod/sahyadri-sandbox/scripts/post-process',
                    help='sahyadri post-process directory (pkcreader)')
    ap.add_argument('--fpm-pkc')
    ap.add_argument('--pkd-pkc')
    ap.add_argument('--steps')
    ap.add_argument('--ng', type=int, default=512)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--nbins', type=int, default=8)
    ap.add_argument('--half', action='store_true')
    ap.add_argument('--save-mass')
    ap.add_argument('--nproc', type=int, default=1)
    A = ap.parse_args()
    sys.path.insert(0, A.pp)
    A.cal_json = json.load(open(A.cal)) if A.cal else None
    if A.save_mass:
        os.makedirs(A.save_mass, exist_ok=True)
    jobs = [(int(s), A) for s in A.snaps.split(',')]
    if A.nproc > 1:
        from multiprocessing import get_context
        with get_context('fork').Pool(A.nproc) as pool:
            res = pool.map(one, jobs, chunksize=1)
    else:
        res = [one(j) for j in jobs]
    json.dump(dict(env=A.env.split(','), nbins=A.nbins, MB=MB, knots=cpaint.MKNOTS.tolist(), snaps=res),
              open(A.out + '.json', 'w'))
    report(res, A)


if __name__ == '__main__':
    main()
