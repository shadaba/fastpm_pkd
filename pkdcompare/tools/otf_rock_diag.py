#!/usr/bin/env python3
"""Where the in-run hosts' bias excess comes from: in-run halos (halo_otf) against Rockstar on the same FastPM
particles, both against pkdgrav3 + Rockstar (notes sec:steps512).

  otf_rock_diag.py --otf OTFDIR --rock FPMROCKDIR --pkd PKDDIR [--snaps 52,70,100] --out PREFIX

OTFDIR: halo_otf directory of a FastPM run with outputs.txt (e.g. steps512/s40_s63048/halos); FPMROCKDIR: the
production chain on the particles of the same dynamics (pipe/halos/fastpm_cmp/fpm512/r1: s40, B = 2, seed 63048);
PKDDIR: its pkdgrav3 twin (pkd512/r1). Per output:
  1. rock / rockbnd: Rockstar hosts on FastPM with the mass of the sahyadri tables, 'mvir' (Rockstar's Mvir_all,
     column 38: all particles of the halo's own FOF hierarchy inside Rvir, STRICT_SO_MASSES = 0), or with the bound
     mass 'mbnd_vir' (column 10, BOUND_PROPS = 1), abundance matched to pkdgrav3's 'mvir'; mean per-halo b1 ratio per
     0.5-dex bin. (The sandbox reader names column 10 mbnd_vir and column 38 mvir.)
  2. The in-run hosts of the rule 'cal' (map refitted, as step_test.fit_rule), each matched to the Rockstar halo
     (host or subhalo) whose centre is within 0.5 of its own Rvir and whose 'mvir' is closest to its own Mvir
     (within 0.5 dex). Classes: A matched to a Rockstar host, B matched to a Rockstar subhalo, C unmatched. Per bin:
     the class fractions, each class's mean b1 over pkdgrav3's, the median distance to the nearest more massive
     in-run halo in units of its calibrated Rvir (d/R), and for A the mean log10(Mvir_own / mvir_Rockstar) near a
     bigger halo (1 <= d/R < 2) and far from one (d/R >= 3): strict-SO mass picked up from a neighbour shows as a
     larger offset near.
  3. otf_A: the in-run hosts of class A only, abundance matched again: the excess without B and C.
  4. Own-particle masses, from the tables alone: the same hosts with Mvir replaced by Mfof (the halo's own FOF or
     split-host particles) or by min(Mvir, k Mfof), k = 1, 1.25, abundance matched again (otf_fof, otf_cap1,
     otf_cap1.25). Per class: the fraction of split hosts (flags bit 9) and the median log10(Mvir / Mfof).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cam_mass  # noqa: E402
import cam_twin  # noqa: E402
import cpaint  # noqa: E402
import step_test  # noqa: E402

L = 50.0
LOS = (10.0, 10.5, 11.0, 11.5, 12.0)


def read_rock_all(d, snap, names):
    """all Rockstar halos of a pipeline directory: ID, pid, mvir (all), mbnd_vir (bound), Rvir (kpc/h), x; b1
    (hosts; else NaN)"""
    import pandas as pd
    import halo_table_io as hti
    k = pd.read_csv(os.path.join(d, 'out_%d.trees' % snap), sep=r'\s+', comment='#', header=None, names=names,
                    usecols=['ID', 'pid', 'mvir', 'mbnd_vir', 'rvir', 'rs', 'x', 'y', 'z'], engine='c')
    v = pd.DataFrame(hti.read_records(os.path.join(d, 'out_%d.vahc' % snap))).set_index('haloID')
    b1 = v['b1'].reindex(k['ID'].values).values.astype(np.float64)
    return dict(ID=k['ID'].values, pid=k['pid'].values, m=k['mvir'].values.astype(np.float64),
                mbnd=k['mbnd_vir'].values.astype(np.float64), rv=k['rvir'].values.astype(np.float64),
                rs=k['rs'].values.astype(np.float64), b1=b1,
                x=np.stack([k[c].values.astype(np.float64) for c in 'xyz'], 1) % L)


def bias_rows(lm, b1, P):
    F = {'b1': b1}
    return cam_mass.check(lm, F, P, np.ones(len(lm), bool), np.ones(len(P['lm']), bool), 'b1')


def nearest_bigger(x, m, rcal, sel):
    """for the rows sel: min over more massive halos j of |x - x_j| / rcal_j (inf if none within 3 rcal_j)"""
    from scipy.spatial import cKDTree
    t = cKDTree(x[sel], boxsize=L)
    idx = np.where(sel)[0]
    out = np.full(len(idx), np.inf)
    big = np.where(m >= max(m[sel].min(), 10.0))[0]
    for j in big:
        r = 3 * rcal[j]
        if r <= 0:
            continue
        nb = t.query_ball_point(x[j], r)
        if not nb:
            continue
        nb = np.asarray(nb)
        nb = nb[m[idx[nb]] < m[j]]
        if not len(nb):
            continue
        dd = x[idx[nb]] - x[j]
        dd -= L * np.round(dd / L)
        q = np.sqrt((dd ** 2).sum(1)) / rcal[j]
        out[nb] = np.minimum(out[nb], q)
    return out


def one(job):
    snap_i, A, names = job
    i, snap = snap_i
    P = cam_twin.read_pkd(A.pkd, snap, names)
    R = read_rock_all(A.rock, snap, names)
    res = dict(snap=snap)
    # 1. Rockstar hosts on FastPM, Mvir and Mvir_all
    hR = (R['pid'] == -1) & (R['rs'] > 0) & (R['m'] > 0)
    for tag, mm in (('rock', R['m']), ('rockbnd', R['mbnd'])):
        ok = mm[hR] > 0
        lmo = np.log10(mm[hR][ok])
        dm = cam_mass.am(lmo, P['lm'])
        res[tag] = bias_rows(lmo + np.interp(lmo, cpaint.MKNOTS, dm), R['b1'][hR][ok], P)
    # 2. in-run hosts of the rule 'cal'
    H = cam_twin.read_fpm_all(A.otf, i)
    import halo_table_io as hti
    o = hti.read_records(os.path.join(A.otf, 'out_%d.fofso' % i))
    mo = np.asarray(o['Mvir'], np.float64)
    keep = mo > 0
    mfof_all = np.asarray(o['Mfof'], np.float64)[keep]
    split_all = (np.asarray(o['flags']).astype(np.int64)[keep] >> 9) & 1
    F, dm, it, chg = step_test.fit_rule(H, P, 1.0)
    _, h = step_test.rule_select(H, dm, 1.0)
    lm_own = H['lm_own'][h]
    lm = lm_own + np.interp(lm_own, cpaint.MKNOTS, dm)
    b1 = H['env']['b1'][h]
    x = H['x'][h]
    r_own = H['r_own'][h] / 1000.0
    res['otf'] = bias_rows(lm, b1, P)
    from scipy.spatial import cKDTree
    t = cKDTree(R['x'], boxsize=L)
    lra = np.log10(np.maximum(R['m'], 1.0))
    cls = np.full(len(lm), 2)                      # 0 A (Rockstar host), 1 B (Rockstar subhalo), 2 C (none)
    dlm = np.full(len(lm), np.nan)
    for n, nb in enumerate(t.query_ball_point(x, 0.5 * r_own)):
        if not nb:
            continue
        nb = np.asarray(nb)
        dd = np.abs(lra[nb] - lm_own[n])
        k = int(np.argmin(dd))
        if dd[k] < 0.5:
            cls[n] = 0 if R['pid'][nb[k]] == -1 else 1
            dlm[n] = lm_own[n] - lra[nb[k]]
    # d / R_cal of the nearest more massive in-run halo (all halos as containers)
    lc_all = H['lm_own'] + np.interp(H['lm_own'], cpaint.MKNOTS, dm)
    rc_all = H['r_own'] / 1000.0 * 10 ** ((lc_all - H['lm_own']) / 3)
    dr = nearest_bigger(H['x'], lc_all, rc_all, h)
    rows = []
    for lo in LOS:
        b = (lm >= lo) & (lm < lo + 0.5)
        bP = (P['lm'] >= lo) & (P['lm'] < lo + 0.5)
        row = dict(lo=lo, n=int(b.sum()), nP=int(bP.sum()))
        if b.sum() >= 50 and bP.sum() >= 50:
            mP = P['b1'][bP].mean()
            row['b1P'] = float(mP)
            row['b1F'] = float(b1[b].mean() / mP)
            for c, name in enumerate('ABC'):
                s = b & (cls == c)
                row['f' + name] = float(s.sum() / b.sum())
                row['b' + name] = float(b1[s].mean() / mP) if s.sum() >= 20 else None
                row['dR' + name] = float(np.median(dr[s])) if s.sum() >= 20 else None
            sA = b & (cls == 0)
            row['dlmA'] = float(np.nanmean(dlm[sA])) if sA.sum() else None
            nA, fA = sA & (dr >= 1) & (dr < 2), sA & (dr >= 3)
            row['dlmA_near'] = float(np.nanmean(dlm[nA])) if nA.sum() >= 20 else None
            row['dlmA_far'] = float(np.nanmean(dlm[fA])) if fA.sum() >= 20 else None
            row['nA_near'], row['nA_far'] = int(nA.sum()), int(fA.sum())
            # fraction of each class within 1-1.5 R_cal of a bigger halo
            for c, name in enumerate('ABC'):
                s = b & (cls == c)
                row['near' + name] = float(((dr[s] >= 1) & (dr[s] < 1.5)).mean()) if s.sum() >= 20 else None
        rows.append(row)
    mfof, spl = mfof_all[h], split_all[h]
    lvf = np.log10(10 ** lm_own / np.maximum(mfof, 1.0))
    for row in rows:
        lo = row['lo']
        bb = (lm >= lo) & (lm < lo + 0.5)
        for c, name in enumerate('ABC'):
            s_ = bb & (cls == c)
            row['split' + name] = float(spl[s_].mean()) if s_.sum() >= 20 else None
            row['lvf' + name] = float(np.median(lvf[s_])) if s_.sum() >= 20 else None
    res['classes'] = rows
    for tag, mo_ in (('otf_fof', mfof), ('otf_cap1', np.minimum(10 ** lm_own, mfof)),
                     ('otf_cap1.25', np.minimum(10 ** lm_own, 1.25 * mfof))):
        ok = mo_ > 0
        lo_ = np.log10(mo_[ok])
        dmo = cam_mass.am(lo_, P['lm'])
        res[tag] = bias_rows(lo_ + np.interp(lo_, cpaint.MKNOTS, dmo), b1[ok], P)
    # 3. class A only, abundance matched again
    sA = cls == 0
    lA = lm_own[sA]
    dmA = cam_mass.am(lA, P['lm'])
    res['otf_A'] = bias_rows(lA + np.interp(lA, cpaint.MKNOTS, dmA), b1[sA], P)
    res['n'] = dict(P=int(len(P['lm'])), rock=int(hR.sum()), otf=int(len(lm)), A=int(sA.sum()),
                    B=int((cls == 1).sum()), C=int((cls == 2).sum()))
    print('output %d done' % snap, flush=True)
    return res


def fmt(rows, n=5):
    return '  '.join(('%4.1f %.3f+-%.3f' % (x['lo'], x['bratio'], x['berr'])) if 'bratio' in x else '%4.1f   -  ' % x['lo']
                     for x in rows[:n])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--otf', required=True)
    ap.add_argument('--rock', required=True)
    ap.add_argument('--pkd', required=True)
    ap.add_argument('--snaps', default='52,70,100')
    ap.add_argument('--pp', default='/user/shadab/sahyadri_prod/sahyadri-sandbox/scripts/post-process')
    ap.add_argument('--nproc', type=int, default=3)
    ap.add_argument('--out', required=True)
    A = ap.parse_args()
    sys.path.insert(0, A.pp)
    names = cpaint.rockstar_names(A.pp)
    outs = [int(x) for x in open(os.path.join(A.otf, 'outputs.txt')).read().split()]
    want = [int(s) for s in A.snaps.split(',')]
    jobs = [((outs.index(s), s), A, names) for s in want]
    if A.nproc > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(A.nproc, len(jobs))) as pool:
            R = pool.map(one, jobs, chunksize=1)
    else:
        R = [one(j) for j in jobs]
    with open(A.out + '.json', 'w') as f:
        json.dump(dict(otf=os.path.abspath(A.otf), rock=os.path.abspath(A.rock), pkd=os.path.abspath(A.pkd), runs=R), f)
    L_ = ['# in-run hosts (rule cal) against Rockstar on the same FastPM particles; b1 ratios to pkdgrav3 + Rockstar']
    for r in R:
        L_.append('output %d: hosts %s' % (r['snap'], r['n']))
        for tag in ('rock', 'rockbnd', 'otf', 'otf_A', 'otf_fof', 'otf_cap1', 'otf_cap1.25'):
            L_.append('  %-8s %s' % (tag, fmt(r[tag])))
        for row in r['classes']:
            if 'b1F' not in row:
                continue
            L_.append('  bin %4.1f: n %d; b1 all %.3f; ' % (row['lo'], row['n'], row['b1F']) + '; '.join(
                '%s f %.3f b1 %s d/R %s near %s' % (c, row['f' + c],
                                                     ('%.3f' % row['b' + c]) if row['b' + c] is not None else '-',
                                                     ('%.2f' % row['dR' + c]) if row['dR' + c] is not None else '-',
                                                     ('%.3f' % row['near' + c]) if row['near' + c] is not None else '-')
                for c in 'ABC') + '; split host frac A/B/C %s; median log Mvir/Mfof A/B/C %s' % (
                '/'.join(('%.3f' % row['split' + c]) if row['split' + c] is not None else '-' for c in 'ABC'),
                '/'.join(('%+.3f' % row['lvf' + c]) if row['lvf' + c] is not None else '-' for c in 'ABC'))
                + '; dlogM(A) own-Rockstar: all %s, near %s (%d), far %s (%d)' % tuple(
                (('%+.3f' % row[k]) if row[k] is not None else '-') if not k.startswith('n') else row[k]
                for k in ('dlmA', 'dlmA_near', 'nA_near', 'dlmA_far', 'nA_far')))
    txt = '\n'.join(L_)
    open(A.out + '.txt', 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
