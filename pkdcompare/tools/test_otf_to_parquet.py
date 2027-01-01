#!/usr/bin/env python3
"""Check the merger-history and forest columns of otf_to_parquet.py against a direct port of consistent-trees.

The reference follows halo_trees_to_catalog.pl line by line (process_tree, calc_mass_vmax_acc, calc_halfmass,
find_mass_years_ago, calc_accretion_rates, calc_future_merger_info), find_parents_and_cleanup.c
(detect_major_mergers, tag_children_of_centrals) for scale_of_last_MM, and an explicit recursive depth-first walk
for the forest IDs, one halo object at a time. Ties in the main-progenitor choice go to the smaller ID, as in the
converter (consistent-trees keeps the later one in file order).

  test_otf_to_parquet.py --synthetic [--forests 20] [--seed 1]   random forests with gaps, ties, subhalos, vmax = 0
  test_otf_to_parquet.py --parquet DIR [--om .. --hubble ..]     a converted catalogue (out_<snap>_{basic,extended})
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import otf_to_parquet as O  # noqa: E402

sys.setrecursionlimit(100000)
RATIO = O.MAJOR_MERGER / (1.0 + O.MAJOR_MERGER)


class Halo:
    """one halo of the reference (attributes as in halo_trees_to_catalog.pl)"""


def reference(P, om, hub):
    """consistent-trees quantities per halo ID (dict id -> Halo); P: build_trees input"""
    H = {}
    for k, p in enumerate(P):
        for j in range(p['n']):
            h = Halo()
            h.id, h.k, h.scale = int(p['hid'][j]), k, float(p['a'])
            h.mvir, h.vmax = float(p['M'][j]), float(p['V'][j])
            h.upid, h.pid = int(p['upid'][j]), int(p['pid'][j])
            h.descid, h.prog, h.num_prog, h.seen, h.mseen = -1, None, 0, 0, 0
            h.last_mm, h.prog_central, h.children, h.nextcop = 0.0, False, [], -1
            H[h.id] = h
    for p in P:
        for pg, dg in zip(p['lprog'], p['ldesc']):
            H[int(pg)].descid = int(dg)
    ak = np.array([p['a'] for p in P])
    times = {float(a): float(O.cosmic_time_yr(a, om, hub)) for a in ak}
    dyn = {float(a): float(O.dyn_time_yr(a, om, hub)) for a in ak}
    zph = {float(a): times[float(a)] - float(O.cosmic_time_yr(1.0 / (0.5 + 1.0 / a), om, hub)) for a in ak}
    halos = sorted(H.values(), key=lambda h: h.id)

    def desc(h):
        return H.get(h.descid)

    # process_tree
    for h in halos:
        d = desc(h)
        if d is None:
            continue
        d.num_prog += 1
        d.children.append(h)
        p = d.prog
        if p is not None and (p.mvir > h.mvir or (p.mvir == h.mvir and p.id < h.id)):
            continue
        d.prog = h

    def calc_mass_vmax_acc(h):
        if h.seen:
            return
        h.seen = 1
        if h.prog:
            calc_mass_vmax_acc(h.prog)
            if h.upid > -1:
                h.vacc, h.macc, h.acc_scale, h.first_acc = h.prog.vacc, h.prog.macc, h.prog.acc_scale, h.prog.first_acc
            else:
                h.vacc, h.macc, h.acc_scale, h.first_acc = h.vmax, h.mvir, h.scale, h
                hpf = h.prog.first_acc
                if hpf and hpf.id != h.prog.id and hpf.mpeak * 2.0 > h.mvir:
                    h.first_acc = hpf
            h.vpeak = max(h.vmax, h.prog.vpeak)
            h.mpeak_scale, h.vmpeak, h.mpeak = h.prog.mpeak_scale, h.prog.vmpeak, h.prog.mpeak
            if h.mvir > h.prog.mpeak:
                h.mpeak, h.mpeak_scale, h.vmpeak = h.mvir, h.scale, h.vmax
        else:
            h.vpeak = h.vmpeak = h.vacc = h.vmax
            h.mpeak = h.macc = h.mvir
            h.acc_scale = h.mpeak_scale = h.scale
            h.first_acc = h

    def calc_halfmass(h):
        if h.seen > 1:
            return h.halfmass_halo
        h.seen = 2
        if h.prog:
            hm = calc_halfmass(h.prog)
            hm2 = hm
            while True:
                hm2 = desc(hm2)
                if hm2 is None or not (hm2.mvir < 0.5 * h.mpeak):
                    break
                if hm2.mvir > hm.mvir:
                    hm = hm2
            h.halfmass = hm.scale
        else:
            hm = h
            h.halfmass = h.scale
        h.halfmass_halo = hm
        return hm

    def find_mass_years_ago(h, guess, t):
        tnow = times[h.scale]
        tthen = times[guess.scale]
        while desc(guess) is not None and (tnow - tthen) > t:
            guess = desc(guess)
            tthen = times[guess.scale]
        while guess.prog and (tnow - tthen < t):
            guess = guess.prog
            tthen = times[guess.scale]
        g2 = desc(guess)
        if g2 is None:
            g2 = h
        tthen2 = times[g2.scale]
        m = guess.mvir
        if g2.mvir != m and tthen != tthen2:
            m += (g2.mvir - m) * ((tnow - tthen) - t) / (tthen2 - tthen)
        return m, guess

    def calc_accretion_rates(h):
        if h.seen > 2:
            return h.guesses
        h.seen = 3
        if h.prog:
            h100, hdyn, h2dyn, hmp = calc_accretion_rates(h.prog)
            tdyn, tz = dyn[h.scale], zph[h.scale]
            mtdyn, hdyn = find_mass_years_ago(h, hdyn, tdyn)
            m2tdyn, h2dyn = find_mass_years_ago(h, h2dyn, 2 * tdyn)
            m100, h100 = find_mass_years_ago(h, h100, 100e6)
            _, hmp = find_mass_years_ago(h, hmp, tz)
            th, tp = times[h.scale], times[h.prog.scale]
            h.acc_dyn = (h.mvir - mtdyn) / tdyn
            h.acc_2dyn = (h.mvir - m2tdyn) / (2 * tdyn)
            h.acc_100 = (h.mvir - m100) / 100e6
            h.acc_inst = (h.mvir - h.prog.mvir) / (th - tp)
            h.acc_mpeak = (h.mpeak - hmp.mpeak) / (th - times[hmp.scale])
            if h.vmax > 0 and h.prog.vmax > 0:
                h.dlvmax_inst = np.log10(h.vmax / h.prog.vmax) / (th - tp)
            else:
                h.dlvmax_inst = 0.0
            if h.vmax > 0 and hdyn.vmax > 0:
                h.dlvmax_dyn = np.log10(h.vmax / hdyn.vmax) / tdyn
            else:
                h.dlvmax_dyn = h.dlvmax_inst
            hv = hdyn.vmax
            if h.mpeak_scale < hdyn.scale:
                hv = h.vmpeak
            h.lvmax_tdyn = np.log10(h.vmax / hv) if (hv > 0 and h.vmax > 0) else 0.0
            h.guesses = (h100, hdyn, h2dyn, hmp)
        else:
            h.acc_inst = h.acc_100 = h.acc_dyn = h.acc_2dyn = h.acc_mpeak = h.mvir / dyn[h.scale]
            h.lvmax_tdyn = h.dlvmax_inst = h.dlvmax_dyn = 0.0
            h.guesses = (h, h, h, h)
        return h.guesses

    def calc_future_merger_info(h):
        if h.mseen:
            return h.ttmerge, h.merger_mmp
        h.mseen = 1
        d = desc(h)
        if d is None:
            h.ttmerge, h.merger_mmp = -1.0, h
        elif d.prog is not h:
            h.ttmerge = 0.5 * (times[d.scale] - times[h.scale])
            h.merger_mmp = d.prog
        else:
            tt, mmp = calc_future_merger_info(d)
            h.ttmerge = tt + (times[d.scale] - times[h.scale]) if tt > -1 else -1.0
            h.merger_mmp = mmp.prog if mmp is not None else None
        return h.ttmerge, h.merger_mmp

    for h in halos:
        calc_mass_vmax_acc(h)
    for h in halos:
        calc_halfmass(h)
    for h in halos:
        calc_accretion_rates(h)
    for h in halos:
        calc_future_merger_info(h)

    # scale_of_last_MM: find_parents_and_cleanup.c, outputs in time order
    byk = [[] for _ in P]
    for h in halos:
        byk[h.k].append(h)
    for k in range(len(P)):
        a = float(ak[k])
        for h in byk[k]:                       # detect_major_mergers(a)
            if not h.last_mm:
                h.last_mm = a
            par = H.get(h.pid)
            if par is None or not h.prog_central:
                continue
            if h.mvir > par.mvir * RATIO:
                par.last_mm = a
        if k == len(P) - 1:
            continue
        for h in byk[k]:                       # tag_children_of_centrals(a)
            d = desc(h)
            if d is None:
                continue
            if d.prog is not h:
                if h.pid < 0 and h.mvir > d.mvir * RATIO:
                    d.last_mm = max(d.last_mm, a)   # (= a without gaps, as in C)
                continue
            if d.last_mm < h.last_mm:
                d.last_mm = h.last_mm
            if h.pid > -1:
                continue
            d.prog_central = True

    # forest: explicit depth-first walk
    roots = sorted([h for h in halos if desc(h) is None], key=lambda h: (-h.k, -h.mvir, h.id))
    cnt = [0]

    def visit(h, root):
        h.df = cnt[0]
        h.root = root
        cnt[0] += 1
        ch = sorted(h.children, key=lambda c: (-c.mvir, c.id))
        for i, c in enumerate(ch):
            visit(c, root)
        for i in range(len(ch) - 1):
            ch[i].nextcop = ch[i + 1].df
        h.lastprog = cnt[0] - 1

    trees = []
    for r in roots:
        visit(r, r)
        trees.append(r)
    bf = 0
    members = {}
    for h in halos:
        members.setdefault(h.root.id, []).append(h)
    for r in trees:
        for h in sorted(members[r.id], key=lambda h: (-h.k, h.df)):
            h.bf = bf
            bf += 1
    return H


def ref_columns(H, order):
    """reference values in the order of the halo IDs 'order' (production column names)"""
    hs = [H[int(i)] for i in order]

    def mainleaf(h):
        while h.prog:
            h = h.prog
        return h.df

    f = lambda fn: np.array([fn(h) for h in hs])  # noqa: E731
    return {
        'num_prog': f(lambda h: h.num_prog),
        'mmp?': f(lambda h: 1 if (H.get(h.descid) is None or H[h.descid].prog is h) else 0),
        'desc_scale': f(lambda h: H[h.descid].scale if h.descid in H else 0.0),
        'desc_pid': f(lambda h: H[h.descid].pid if h.descid in H else -1),
        'scale_of_last_MM': f(lambda h: h.last_mm),
        'Mpeak': f(lambda h: h.mpeak), 'Vpeak': f(lambda h: h.vpeak), 'Macc': f(lambda h: h.macc),
        'Vacc': f(lambda h: h.vacc), 'Halfmass_Scale': f(lambda h: h.halfmass),
        'Acc_Rate_Inst': f(lambda h: h.acc_inst), 'Acc_Rate_100Myr': f(lambda h: h.acc_100),
        'Acc_Rate_1*Tdyn': f(lambda h: h.acc_dyn), 'Acc_Rate_2*Tdyn': f(lambda h: h.acc_2dyn),
        'Acc_Rate_Mpeak': f(lambda h: h.acc_mpeak), 'Acc_Log_Vmax_Inst': f(lambda h: h.dlvmax_inst),
        'Acc_Log_Vmax_1*Tdyn': f(lambda h: h.dlvmax_dyn), 'Mpeak_Scale': f(lambda h: h.mpeak_scale),
        'Acc_Scale': f(lambda h: h.acc_scale), 'First_Acc_Scale': f(lambda h: h.first_acc.scale),
        'First_Acc_Mvir': f(lambda h: h.first_acc.mvir), 'First_Acc_Vmax': f(lambda h: h.first_acc.vmax),
        'Vmax\\@Mpeak': f(lambda h: h.vmpeak), 'Log_': f(lambda h: h.lvmax_tdyn),
        'Time_to_future_merger': f(lambda h: h.ttmerge / 1e9 if h.ttmerge > -1 else -1.0),
        'Future_merger_MMP_ID': f(lambda h: h.merger_mmp.id if h.merger_mmp is not None else -1),
        'Depth_first_ID': f(lambda h: h.df), 'Breadth_first_ID': f(lambda h: h.bf),
        'Tree_root_ID': f(lambda h: h.root.id), 'Next_coprogenitor_depthfirst_ID': f(lambda h: h.nextcop),
        'Last_progenitor_depthfirst_ID': f(lambda h: h.lastprog), 'Last_mainleaf_depthfirst_ID': f(mainleaf),
    }


def tree_columns(T, sl=slice(None)):
    """build_trees output under the production names (global order, or a slice)"""
    fa = T['first_acc'][sl]

    def idof(g):
        g = np.asarray(g, np.int64)
        out = np.full(len(g), -1, np.int64)
        w = g >= 0
        kk = T['kof'][g[w]]
        out[w] = (T['snap_of_k'][kk] << 32) | (g[w] - T['off'][kk])
        return out
    d = T['desc'][sl]
    return {
        'num_prog': T['nprog'][sl], 'mmp?': np.where(d >= 0, T['prog'][np.maximum(d, 0)] == np.arange(len(T['desc']))[sl], 1).astype(int),
        'desc_scale': np.where(d >= 0, O.scale_of(T, np.maximum(d, 0)), 0.0),
        'desc_pid': np.where(d >= 0, T['pid'][np.maximum(d, 0)], -1),
        'scale_of_last_MM': O.last_mm_of(T, sl), 'Mpeak': T['mpeak'][sl], 'Vpeak': T['vpeak'][sl],
        'Macc': T['macc'][sl], 'Vacc': T['vacc'][sl], 'Halfmass_Scale': T['halfmass'][sl],
        'Acc_Rate_Inst': T['acc_inst'][sl], 'Acc_Rate_100Myr': T['acc_100'][sl], 'Acc_Rate_1*Tdyn': T['acc_dyn'][sl],
        'Acc_Rate_2*Tdyn': T['acc_2dyn'][sl], 'Acc_Rate_Mpeak': T['acc_mpeak'][sl],
        'Acc_Log_Vmax_Inst': T['dlv_inst'][sl], 'Acc_Log_Vmax_1*Tdyn': T['dlv_dyn'][sl],
        'Mpeak_Scale': T['mpeak_scale'][sl], 'Acc_Scale': T['acc_scale'][sl], 'First_Acc_Scale': O.scale_of(T, fa),
        'First_Acc_Mvir': T['M'][fa], 'First_Acc_Vmax': T['V'][fa], 'Vmax\\@Mpeak': T['vmpeak'][sl],
        'Log_': T['lvmax'][sl], 'Time_to_future_merger': T['ttm_gyr'][sl],
        'Future_merger_MMP_ID': idof(T['fm'][sl]), 'Depth_first_ID': T['DF'][sl], 'Breadth_first_ID': T['BF'][sl],
        'Tree_root_ID': idof(T['root'][sl]), 'Next_coprogenitor_depthfirst_ID': T['nextcop'][sl],
        'Last_progenitor_depthfirst_ID': T['lastprog'][sl], 'Last_mainleaf_depthfirst_ID': T['mainleaf'][sl],
    }


def compare(ref, got, rtol, label):
    bad = 0
    for c in ref:
        r, g = np.asarray(ref[c]), np.asarray(got[c])
        if r.dtype.kind in 'iub' and g.dtype.kind in 'iub':
            nb = int(np.sum(r != g))
        else:
            r, g = r.astype(float), g.astype(float)
            ok = np.isclose(g, r, rtol=rtol, atol=0) | (np.isnan(r) & np.isnan(g)) | (r == g)
            nb = int(np.sum(~ok))
        if nb:
            i = np.flatnonzero((r != g) if r.dtype.kind in 'iub' else ~ok)[:3]
            print('  %-34s %d of %d differ, e.g. rows %s: ref %s got %s' % (c, nb, len(r), i, r[i], g[i]))
        bad += nb
    print('%s: %d columns, %d halos, %s' % (label, len(ref), len(next(iter(ref.values()))),
                                          'all equal' if bad == 0 else '%d mismatches' % bad))
    return bad


def synthetic(rng, K=40, nmax=60):
    """random forest input for build_trees: gaps up to 3 outputs, mass ties, subhalos, some vmax = 0"""
    a = np.sort(rng.uniform(0.08, 1.0, K))
    a[-1] = 1.0
    P = []
    for k in range(K):
        n = int(rng.integers(1, nmax))
        M = 10**rng.uniform(10, 13, n)
        tie = rng.random(n) < 0.15
        M[tie] = 10**np.round(np.log10(M[tie]), 1)          # repeated masses
        V = rng.uniform(50, 400, n)
        V[rng.random(n) < 0.03] = 0.0
        M = M.astype(np.float32).astype(np.float64)        # float32 values, as the converter's inputs
        V = V.astype(np.float32).astype(np.float64)
        pid = np.full(n, -1, np.int64)
        upid = np.full(n, -1, np.int64)
        hid = (np.int64(k) << 32) | np.arange(n, dtype=np.int64)
        for j in range(n):
            big = np.flatnonzero(M > M[j])
            if len(big) and rng.random() < 0.3:
                pid[j] = upid[j] = hid[rng.choice(big)]
        P.append(dict(snap=k, n=n, a=a[k], hid=hid, M=M, V=V, pid=pid, upid=upid,
                      lprog=np.zeros(0, np.int64), ldesc=np.zeros(0, np.int64)))
    for k in range(K - 1):
        for j in range(P[k]['n']):
            if rng.random() < 0.1:
                continue                                    # no descendant
            kd = min(K - 1, k + 1 + (int(rng.integers(0, 3)) if rng.random() < 0.2 else 0))
            d = int(rng.integers(0, P[kd]['n']))
            q = P[kd]
            q['lprog'] = np.append(q['lprog'], P[k]['hid'][j])
            q['ldesc'] = np.append(q['ldesc'], q['hid'][d])
    return P


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--forests', type=int, default=20)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--parquet')
    ap.add_argument('--om', type=float, default=0.3137721)
    ap.add_argument('--hubble', type=float, default=0.6736)
    a = ap.parse_args()
    bad = 0
    if a.synthetic:
        rng = np.random.default_rng(a.seed)
        for it in range(a.forests):
            P = synthetic(rng)
            T = O.build_trees(P, a.om, a.hubble)
            H = reference(P, a.om, a.hubble)
            ids = np.concatenate([p['hid'] for p in P])
            bad += compare(ref_columns(H, ids), tree_columns(T), 1e-6, 'synthetic forest %d' % it)   # float32 storage
    if a.parquet:
        import pyarrow.parquet as pq
        files = sorted(glob.glob(os.path.join(a.parquet, 'out_*_basic.parquet')),
                       key=lambda f: int(re.search(r'out_(\d+)_basic', f).group(1)))
        import pandas as pd
        P, G = [], []
        for f in files:
            b = pq.read_table(f).to_pandas()
            e = pq.read_table(f.replace('_basic', '_extended')).to_pandas()
            s = int(re.search(r'out_(\d+)_basic', f).group(1))
            d = e['desc_id'].to_numpy()
            run = json.loads(pq.read_schema(f).metadata[b'fastpm_run'])
            P.append(dict(snap=s, n=len(b), a=float(run['scale']),
                          hid=b['id'].to_numpy(), M=b['Mvir'].to_numpy(float),
                          V=e['vmax_fastpm' if 'vmax_fastpm' in e else 'vmax'].to_numpy(float),
                          pid=b['pid'].to_numpy(), upid=e['upid'].to_numpy(),
                          lprog=b['id'].to_numpy()[d >= 0], ldesc=d[d >= 0]))
            G.append(pd.concat([b[['id', 'Mvir', 'Mpeak'] + [c for c in ('Vpeak', 'Vpeak_fastpm') if c in b]], e], axis=1))
        # links grouped by the output of the descendant (build_trees input)
        lp = np.concatenate([p['lprog'] for p in P])
        ld = np.concatenate([p['ldesc'] for p in P])
        kd = np.searchsorted([p['snap'] for p in P], ld >> 32)
        for k, p in enumerate(P):
            p['lprog'], p['ldesc'] = lp[kd == k], ld[kd == k]
        got = pd.concat(G, ignore_index=True)
        for c in O.RAW_BASIC + O.RAW_EXT:        # converter 1.2: FastPM's own values in <name>_fastpm
            if c + '_fastpm' in got:
                got[c] = got[c + '_fastpm']
        ids = np.concatenate([p['hid'] for p in P])
        H = reference(P, a.om, a.hubble)
        ref = ref_columns(H, ids)
        T = O.build_trees(P, a.om, a.hubble)
        bad += compare(ref, tree_columns(T), 1e-6, 'logic on the stored (float32) masses')
        # the stored values (computed from float64 masses): float32 rounding; differences of masses
        # (accretion rates) to 1e-5 of Mvir per 100 Myr
        mv = np.maximum(got['Mvir'].to_numpy(float), got['Mpeak'].to_numpy(float))    # scale of the mass differences
        nb = 0
        for c in ref:
            r, g = np.asarray(ref[c]), got[c].to_numpy()
            if c.startswith('Acc_Rate'):
                ok = np.abs(g - r) <= np.maximum(1e-5 * mv / 1e8, 2e-6 * np.abs(r))
            elif r.dtype.kind in 'iub':
                ok = r == g
            else:
                ok = np.isclose(g, r, rtol=2e-6, atol=0) | (r == g)
            if (~ok).any():
                i = np.flatnonzero(~ok)[:3]
                print('  stored %-30s %d differ, e.g. ref %s got %s' % (c, (~ok).sum(), r[i], g[i]))
            nb += int((~ok).sum())
        print('stored values vs reference: %s' % ('all within float32 rounding' if nb == 0 else '%d differ' % nb))
        bad += nb
        last = got[got['Snap_idx'] == got['Snap_idx'].max()]
        conv = {'desc_scale == 0': (last['desc_scale'] == 0).all(), 'desc_id == -1': (last['desc_id'] == -1).all(),
                'desc_pid == -1': (last['desc_pid'] == -1).all(), 'mmp? == 1': (last['mmp?'] == 1).all(),
                'Time_to_future_merger == -1': (last['Time_to_future_merger'] == -1).all(),
                'Next_coprogenitor == -1': (last['Next_coprogenitor_depthfirst_ID'] == -1).all(),
                'Tree_root_ID == id': (last['Tree_root_ID'] == last['id']).all(),
                'Future_merger_MMP_ID == id': (last['Future_merger_MMP_ID'] == last['id']).all(),
                'Depth_first_ID == Breadth_first_ID': (last['Depth_first_ID'] == last['Breadth_first_ID']).all(),
                'Last_progenitor >= Depth_first': (got['Last_progenitor_depthfirst_ID'] >= got['Depth_first_ID']).all(),
                'Orig_halo_ID == id & 0xffffffff': (got['Orig_halo_ID'].to_numpy() == (got['id'].to_numpy() & 0xffffffff)).all(),
                'Snap_idx == id >> 32': (got['Snap_idx'].to_numpy() == (got['id'].to_numpy() >> 32)).all()}
        print('conventions:', ', '.join('%s %s' % (k, 'ok' if v else 'FAILS') for k, v in conv.items()))
        bad += sum(not v for v in conv.values())
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
