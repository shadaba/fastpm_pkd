#!/usr/bin/env python3
"""The particles at the centre of Rockstar hosts that the in-run split has no core for (fpm512, z = 0; notes
sec:psplit), against matched hosts: would a lower density threshold or a link in velocity find them?
  rock_none_particles.py HOSTS.npz PKC_PREFIX PP [--nproc 8] [--out PREFIX]
HOSTS.npz: rock_core_diag.py's table. PKC_PREFIX: the FastPM particles Rockstar ran on (snap.<step>).
Samples (10 <= log M_am < 11): 'none' (missing outright, no core of >= nmin at b = 0.1 within 0.5 Rvir), 'rejected'
(missing outright, a core there was rejected), 'near' and 'far' (matched hosts within / beyond 2 Rvir of a bigger
halo; random 600 and 300). For each host, the particles within 2.5 Rvir of its Rockstar centre:
  n05, n10   particles within 0.5 and 1 Rvir, over Rockstar's N = M / m_p
  sig        3D velocity dispersion within 0.5 Rvir about the mean within 0.3 Rvir, over Rockstar's vrms
  b<b>       the FOF group (linking length b = 0.05 ... 0.2 mean separations, region only) holding most particles within 0.3 Rvir:
             its size and whether it reaches the region's edge ('open': linked outward, e.g. to the bigger halo)
  v<u>       the same with b = 0.2 and pairs also within |dv| < u km/s (a FOF in phase space)
"""
import argparse
import os
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument('hosts')
ap.add_argument('prefix')
ap.add_argument('pp')
ap.add_argument('--nproc', type=int, default=8)
ap.add_argument('--out', default='noneparts')
ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args()
sys.path.insert(0, a.pp)
import pkcreader  # noqa: E402

L, NG = 50.0, 512
ell = L / NG
mp = 0.3137721 * 2.77519737e11 * L ** 3 / NG ** 3
BS = (0.05, 0.07, 0.1, 0.15, 0.2)
US = (30.0, 60.0, 100.0)

H = dict(np.load(a.hosts))   # in memory: forked workers must not share the lazy zip handle
lm_am, cls, what, drR = H['lm_am'], H['cls'], H['what'], H['drR']
inb = (lm_am >= 10) & (lm_am < 11)
miss = (cls >= 0) & (cls != 2)
rng = np.random.default_rng(a.seed)
samples = {'none': np.where(inb & miss & (what == 2))[0], 'rejected': np.where(inb & miss & (what == 0))[0]}
for nm, sel, k in (('near', inb & (cls == -1) & (drR < 2), 600), ('far', inb & (cls == -1) & (drR >= 2), 300)):
    w = np.where(sel)[0]
    samples[nm] = np.sort(rng.choice(w, size=min(k, len(w)), replace=False))
print('samples: ' + ', '.join('%s %d' % (k, len(v)) for k, v in samples.items()), flush=True)

d = pkcreader.PkcSnapshot(a.prefix).read(fields=('pos', 'vel'), units='mpc')
pos, vel = d['pos'], d['vel']
print('particles %d, pos %.3f-%.3f' % (len(pos), pos.min(), pos.max()), flush=True)
tree = cKDTree(pos, boxsize=L)
print('tree built', flush=True)


def central(lab, r, R):
    """label of the group with most members within 0.3 R (0.5 R if none)"""
    for f in (0.3, 0.5):
        s = r < f * R
        if s.any():
            return np.bincount(lab[s]).argmax()
    return -1


def one(k):
    x0, R = H['x'][k], H['rvir'][k]
    Rreg = 2.5 * R
    idx = np.asarray(tree.query_ball_point(x0, Rreg))
    out = {'n05': np.nan, 'n10': np.nan, 'sig': np.nan}
    if len(idx) < 5:
        return k, out
    dx = pos[idx] - x0
    dx -= L * np.round(dx / L)
    r = np.sqrt((dx ** 2).sum(1))
    v = vel[idx].astype(np.float64)
    nrock = 10 ** H['lm'][k] / mp
    out['n05'] = (r < 0.5 * R).sum() / nrock
    out['n10'] = (r < R).sum() / nrock
    s3 = r < 0.3 * R
    if s3.sum() < 3:
        s3 = r < 0.5 * R
    vc = v[s3].mean(0) if s3.any() else v.mean(0)
    s5 = r < 0.5 * R
    if s5.sum() >= 3:
        out['sig'] = np.sqrt(((v[s5] - vc) ** 2).sum(1).mean())
    t = cKDTree(dx)
    n = len(idx)
    p02 = None
    for b in BS:
        p = t.query_pairs(b * ell, output_type='ndarray')
        if b == 0.2:
            p02 = p
        g = coo_matrix((np.ones(len(p), bool), (p[:, 0], p[:, 1])), shape=(n, n))
        _, lab = connected_components(g, directed=False)
        c = central(lab, r, R)
        m = lab == c
        out['b%g' % b] = m.sum()
        out['b%g_open' % b] = bool((r[m] > Rreg - b * ell).any())
    dv = np.sqrt(((v[p02[:, 0]] - v[p02[:, 1]]) ** 2).sum(1))
    for u in US:
        p = p02[dv < u]
        g = coo_matrix((np.ones(len(p), bool), (p[:, 0], p[:, 1])), shape=(n, n))
        _, lab = connected_components(g, directed=False)
        c = central(lab, r, R)
        m = lab == c
        out['v%g' % u] = m.sum()
        out['v%g_open' % u] = bool((r[m] > Rreg - 0.2 * ell).any())
        out['v%g_in' % u] = (r[m] < R).sum() / max(1, m.sum())
    return k, out


if __name__ == '__main__':
    import multiprocessing as mpc
    ctx = mpc.get_context('fork')
    res = {}
    allk = np.unique(np.concatenate(list(samples.values())))
    with ctx.Pool(a.nproc) as pool:
        for k, o in pool.imap_unordered(one, allk, chunksize=8):
            res[k] = o
    keys = ['n05', 'n10', 'sig'] + ['b%g' % b for b in BS] + ['v%g' % u for u in US]
    lines = ['# %s: particles at the centre of Rockstar hosts (10 <= log M_am < 11), medians [25-75%%]; open: fraction '
             'of central groups that reach 2.5 Rvir; >=20: fraction of central groups with >= 20 particles and not open'
             % a.prefix]
    for nm, ks in samples.items():
        rows = [res[k] for k in ks if not np.isnan(res[k]['n05'])]
        lines.append('%s (%d hosts; median log M_am %.2f, d/Rvir_big %.2f, Rockstar N %d)' % (
            nm, len(rows), np.median(lm_am[ks]), np.nanmedian(np.where(np.isfinite(H['big_q'][ks]), H['big_q'][ks],
                                                                      np.nan)),
            np.median(10 ** H['lm'][ks] / mp)))
        for key in keys:
            q = np.array([o.get(key, np.nan) for o in rows], float)
            txt = '   %-5s %8.3g [%.3g-%.3g]' % (key, np.nanmedian(q), np.nanpercentile(q, 25), np.nanpercentile(q, 75))
            if key[0] in 'bv':
                op = np.array([o[key + '_open'] for o in rows], bool)
                txt += '  open %.2f  >=20 %.2f' % (op.mean(), ((q >= 20) & ~op).mean())
                if key[0] == 'v':
                    fi = np.array([o[key + '_in'] for o in rows], float)
                    txt += '  within Rvir %.2f' % np.nanmedian(fi)
            lines.append(txt)
    print('\n'.join(lines))
    with open(a.out + '.txt', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    np.savez(a.out + '.npz', **{nm: ks for nm, ks in samples.items()},
             res=np.array([[res[k].get(key, np.nan) for key in keys] for k in allk], float), keys=np.array(keys),
             hosts=allk)
