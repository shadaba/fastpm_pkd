#!/usr/bin/env python3
"""Halo tables for the sahyadri_mocks HOD tool (branch phase0-1-box-mocks, `sahyadri-mocks box`) made from FastPM's
Parquet tables, so that FastPM boxes are populated by the same code, HOD parameters and seed as the pkdgrav3 boxes.

The tool reads hosts (pid = -1) with id, x, y, z, vx, vy, vz, rs [kpc/h] and its mass column (M200b), and keys every
random number on (seed, halo id, stream, index). FastPM's M200b is its own SO mass (not calibrated) and its ids are
not pkdgrav3's, so the FastPM hosts are written with:
  id      the pkdgrav3 host id for hosts matched to a pkdgrav3 host (halo_cmp_pq.best_match: within 0.5 Rvir, Mvir
          ratio in [1/2, 2], made one to one by the smallest mass difference), so both codes' matched hosts draw the
          same random numbers (central magnitude, satellite count, magnitudes, radii in units of the code's R200b,
          directions, velocity normals); FastPM id + 2^50 otherwise
  M200b   calibrated: Mvir (the calibrated mass of the tables) times 10^g(log Mvir, log c), g the median of
          log10(M200b / Mvir) of pkdgrav3 hosts in cells of 0.1 dex in log Mvir and 0.1 in log c (c = Rvir / rs;
          FastPM: the painted c) at the same output of a calibration realisation (--cal-pq, default r4); cells with
          fewer than NCELL hosts use the median of their mass bin. FastPM's own M200b is kept as M200b_fastpm.
  rs, x..vz, Mvir, Rvir as in the tables; id_fastpm, matched.
Control: the pkdgrav3 hosts of the run under test with M200b replaced by the same g(log Mvir, log c) (pkd_tab):
populated like the others, it measures what the mass recipe itself changes in the galaxy statistics.
The footer of every table carries the pkdgrav3 table's FITS header cards (box, cosmology, redshift, particle mass:
the same run parameters), which the tool reads, and 'source' describing what was changed.

  fpm_hod_halos.py --fpm-pq DIR --pkd-pq DIR --cal-pq DIR --snap 82 --out DIR [--workers 16]
      -> DIR/fastpm/out_<snap>_basic.parquet, DIR/pkd_tab/out_<snap>_basic.parquet, DIR/m200b_<snap>.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NCELL = 20
LME = np.round(np.arange(9.5, 15.81, 0.1), 2)            # log Mvir edges
LCE = np.round(np.arange(-0.2, 2.61, 0.1), 2)            # log c edges
HMF_EDGES = np.round(np.arange(10.0, 15.61, 0.1), 2)
ID_OFFSET = np.int64(1) << np.int64(50)


def read(d, snap, fastpm):
    import pyarrow.parquet as pq
    cols = ['id', 'pid', 'x', 'y', 'z', 'vx', 'vy', 'vz', 'Mvir', 'Rvir', 'rs', 'M200b']
    fn = os.path.join(d, 'out_%d_basic.parquet' % snap)
    v12 = fastpm and 'M200b_fastpm' in pq.read_schema(fn).names
    t = pq.read_table(fn, columns=cols + (['M200b_fastpm'] if v12 else []))
    T = {c: t.column(c).to_numpy() for c in t.column_names}
    if v12:                   # converter 1.2: M200b is painted, FastPM's own is M200b_fastpm (this tool's input)
        T['M200b_paint'], T['M200b'] = T['M200b'], T.pop('M200b_fastpm')
    sel = (T['pid'] == -1) & (T['Mvir'] > 0)
    H = {c: v[sel] for c, v in T.items()}
    with np.errstate(divide='ignore', invalid='ignore'):
        H['lc'] = np.log10(np.where(H['rs'] > 0, H['Rvir'] / H['rs'], np.nan))
    H['lm'] = np.log10(H['Mvir'].astype(np.float64))
    return H


def g_table(H):
    """median log10(M200b / Mvir) per (log Mvir, log c) cell, the mass-bin median where a cell is sparse"""
    ok = np.isfinite(H['lc']) & (H['M200b'] > 0)
    lm, lc = H['lm'][ok], H['lc'][ok]
    y = np.log10(H['M200b'][ok].astype(np.float64)) - lm
    im = np.clip(np.searchsorted(LME, lm, side='right') - 1, 0, len(LME) - 2)
    ic = np.clip(np.searchsorted(LCE, lc, side='right') - 1, 0, len(LCE) - 2)
    nm, nc = len(LME) - 1, len(LCE) - 1
    G = np.full((nm, nc), np.nan)
    N = np.zeros((nm, nc), np.int64)
    G1 = np.full(nm, np.nan)
    o = np.lexsort((ic, im))
    im, ic, y = im[o], ic[o], y[o]
    for i in range(nm):
        s = slice(np.searchsorted(im, i, 'left'), np.searchsorted(im, i, 'right'))
        if s.stop - s.start >= 5:
            G1[i] = np.median(y[s])
        icc, yy = ic[s], y[s]
        for j in range(nc):
            t = slice(np.searchsorted(icc, j, 'left'), np.searchsorted(icc, j, 'right'))
            N[i, j] = t.stop - t.start
            if N[i, j] >= NCELL:
                G[i, j] = np.median(yy[t])
    # mass bins without a median: nearest bin that has one
    good = np.flatnonzero(np.isfinite(G1))
    for i in range(nm):
        if not np.isfinite(G1[i]):
            G1[i] = G1[good[np.argmin(np.abs(good - i))]]
    Gf = np.where(np.isfinite(G), G, G1[:, None])
    return Gf, G1, N


def apply_g(Gf, lm, lc):
    im = np.clip(np.searchsorted(LME, lm, side='right') - 1, 0, len(LME) - 2)
    ic = np.clip(np.searchsorted(LCE, np.where(np.isfinite(lc), lc, 1.0), side='right') - 1, 0, len(LCE) - 2)
    return Gf[im, ic]


def match(P, F, L):
    import halo_cmp_pq as hcq
    iP, iF, _ = hcq.best_match(np.stack([P['x'], P['y'], P['z']], 1).astype(np.float64), P['Mvir'].astype(np.float64),
                               P['Rvir'].astype(np.float64), np.stack([F['x'], F['y'], F['z']], 1).astype(np.float64),
                               F['Mvir'].astype(np.float64), L)
    o = np.argsort(np.abs(P['lm'][iP] - F['lm'][iF]), kind='stable')
    _, first = np.unique(iF[o], return_index=True)
    k = o[first]
    return iP[k], iF[k]


def write(path, cols, md_src, note):
    import pyarrow as pa
    import pyarrow.parquet as pq
    md = dict(pq.ParquetFile(md_src).metadata.metadata or {})
    keep = {k: v for k, v in md.items() if k in (b'fits_primary_header', b'fits_table_header')}
    keep[b'source'] = json.dumps(note).encode()
    tab = pa.table(cols)
    tab = tab.replace_schema_metadata(keep)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(tab, path + '.tmp', row_group_size=1 << 20)
    os.replace(path + '.tmp', path)


def hmf(m, V):
    h, _ = np.histogram(np.log10(m[m > 0]), HMF_EDGES)
    return (h / V).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fpm-pq', required=True)
    ap.add_argument('--pkd-pq', required=True, help='pkdgrav3 tables of the run under test (r3)')
    ap.add_argument('--cal-pq', required=True, help='pkdgrav3 tables of the calibration realisation (r4)')
    ap.add_argument('--snap', type=int, default=82)
    ap.add_argument('--box', type=float, default=200.0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t0 = time.time()
    L, V = a.box, a.box ** 3
    F, P, C = read(a.fpm_pq, a.snap, True), read(a.pkd_pq, a.snap, False), read(a.cal_pq, a.snap, False)
    Gf, G1, N = g_table(C)
    Gr3, G1r3, _ = g_table(P)
    iP, iF = match(P, F, L)
    gF = apply_g(Gf, F['lm'], F['lc'])
    gP = apply_g(Gf, P['lm'], P['lc'])
    M200F = (F['Mvir'].astype(np.float64) * 10.0 ** gF)
    M200P_tab = (P['Mvir'].astype(np.float64) * 10.0 ** gP)
    idF = F['id'].astype(np.int64) + ID_OFFSET
    idF[iF] = P['id'][iP].astype(np.int64)
    matched = np.zeros(len(idF), bool)
    matched[iF] = True
    src = os.path.join(a.pkd_pq, 'out_%d_basic.parquet' % a.snap)
    f32 = lambda x: np.asarray(x, np.float32)  # noqa: E731
    colsF = dict(id=idF, pid=np.full(len(idF), -1, np.int64), x=f32(F['x']), y=f32(F['y']), z=f32(F['z']),
                 vx=f32(F['vx']), vy=f32(F['vy']), vz=f32(F['vz']), M200b=f32(M200F), rs=f32(F['rs']),
                 Mvir=f32(F['Mvir']), Rvir=f32(F['Rvir']), M200b_fastpm=f32(F['M200b']),
                 id_fastpm=F['id'].astype(np.int64), matched=matched)
    if 'M200b_paint' in F:
        colsF['M200b_paint'] = f32(F['M200b_paint'])
    note = dict(made_by='pkdcompare/tools/fpm_hod_halos.py', fastpm_tables=a.fpm_pq, snap=a.snap,
                header_cards_from=src, m200b='Mvir (calibrated) x 10^g(log Mvir, log c), g from pkdgrav3 hosts of '
                + a.cal_pq, ids='pkdgrav3 id if matched, else FastPM id + 2^50', hosts_only=True)
    write(os.path.join(a.out, 'fastpm', 'out_%d_basic.parquet' % a.snap), colsF, src, note)
    colsP = dict(id=P['id'].astype(np.int64), pid=np.full(len(P['id']), -1, np.int64), x=f32(P['x']), y=f32(P['y']),
                 z=f32(P['z']), vx=f32(P['vx']), vy=f32(P['vy']), vz=f32(P['vz']), M200b=f32(M200P_tab),
                 rs=f32(P['rs']), Mvir=f32(P['Mvir']), Rvir=f32(P['Rvir']), M200b_rockstar=f32(P['M200b']))
    noteP = dict(made_by='pkdcompare/tools/fpm_hod_halos.py', pkdgrav3_tables=a.pkd_pq, snap=a.snap,
                 m200b='Mvir x 10^g(log Mvir, log c) (the FastPM recipe applied to pkdgrav3), g from ' + a.cal_pq,
                 hosts_only=True)
    write(os.path.join(a.out, 'pkd_tab', 'out_%d_basic.parquet' % a.snap), colsP, src, noteP)
    # checks: mass functions, the recipe on the calibration and test realisations, matched pairs
    lr = np.log10(P['M200b'][iP].astype(np.float64)) - np.log10(M200F[iF])
    ok = P['M200b'] > 0
    resid = np.log10(P['M200b'][ok].astype(np.float64)) - np.log10(M200P_tab[ok])
    lmP = P['lm'][ok]
    rb = []
    for lo in (10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0):
        s = (lmP >= lo) & (lmP < lo + 0.5)
        q = (P['lm'][iP] >= lo) & (P['lm'][iP] < lo + 0.5)
        rb.append(dict(lo=lo, hi=lo + 0.5, n=int(s.sum()), recipe_median=float(np.median(resid[s])) if s.any() else None,
                       recipe_hw=float(0.5 * np.subtract(*np.percentile(resid[s], [84, 16]))) if s.any() else None,
                       pairs=int(q.sum()), pairs_median=float(np.median(lr[q])) if q.any() else None,
                       pairs_hw=float(0.5 * np.subtract(*np.percentile(lr[q], [84, 16]))) if q.any() else None))
    out = dict(snap=a.snap, hosts=dict(F=len(F['id']), P=len(P['id']), cal=len(C['id']), matched=len(iP)),
               LME=LME.tolist(), LCE=LCE.tolist(), g_cal=Gf.tolist(), g1_cal=G1.tolist(), g1_test=G1r3.tolist(),
               ncell_cal=N.tolist(), HMF_EDGES=HMF_EDGES.tolist(),
               hmf=dict(P_M200b=hmf(P['M200b'].astype(np.float64), V), P_tab=hmf(M200P_tab, V),
                        F_cal=hmf(M200F, V), F_own=hmf(F['M200b'].astype(np.float64), V),
                        P_Mvir=hmf(P['Mvir'].astype(np.float64), V), F_Mvir=hmf(F['Mvir'].astype(np.float64), V)),
               recipe_bins=rb, fpm_bad_c=int((~np.isfinite(F['lc'])).sum()), pkd_bad_c=int((~np.isfinite(P['lc'])).sum()),
               t_s=round(time.time() - t0, 1))
    with open(os.path.join(a.out, 'm200b_%d.json' % a.snap), 'w') as f:
        json.dump(out, f)
    print('hosts F %d P %d (cal %d), matched %d; %.0f s' % (len(F['id']), len(P['id']), len(C['id']), len(iP),
                                                          time.time() - t0))
    print('pkdgrav3 test realisation: log10 M200b_rockstar / M200b_recipe and matched pairs log10 M200b_P / M200b_F')
    for r in rb:
        print('  %.1f-%.1f  n %8d  recipe %+.4f [%.4f]   pairs %8d  %+.4f [%.4f]' % (
            r['lo'], r['hi'], r['n'], r['recipe_median'] or 0, r['recipe_hw'] or 0, r['pairs'], r['pairs_median'] or 0,
            r['pairs_hw'] or 0))
    e = HMF_EDGES
    print('M200b host mass function F_cal / P, F_own / P, P_tab / P (cumulative above the edge):')
    for th in (11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0):
        i = int(np.searchsorted(e, th))
        cP = np.sum(out['hmf']['P_M200b'][i:])
        print('  >%.1f  %.4f  %.4f  %.4f' % (th, np.sum(out['hmf']['F_cal'][i:]) / cP, np.sum(out['hmf']['F_own'][i:]) / cP,
                                             np.sum(out['hmf']['P_tab'][i:]) / cP))


if __name__ == '__main__':
    main()
