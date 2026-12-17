"""Progenitor links of split hosts (halo_otf flags bit 9) in an OTF catalogue directory.

  split_links.py <halo_otf dir> [snaps, default 100,99,90,70,52,30]

Per output: fraction of split hosts and of other halos with a main progenitor, per Nfof bin, whether that progenitor
was itself a split host, and for split hosts without one, whether their largest donor (links rows) was a split host.
"""
import sys, os, numpy as np
sys.path.insert(0, '/user/shadab/sahyadri_prod/sahyadri-sandbox/scripts/post-process')
import halo_table_io as hti  # noqa: E402

d = sys.argv[1]
snaps = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '100,99,90,70,52,30').split(',')]


def rd(s, ext='fofso'):
    return hti.read_records(os.path.join(d, 'out_%d.%s' % (s, ext)))


for s in snaps:
    o, p = rd(s), rd(s - 1)
    sp = (o['flags'].astype(np.int64) >> 9) & 1 == 1
    hasp = o['prog_haloID'] >= 0
    pid = dict(zip(p['haloID'], np.arange(len(p))))
    pf = p['flags'].astype(np.int64)
    n = o['Nfof']
    print('snap %d: %d split hosts; with a progenitor: split hosts %.3f, other halos %.3f'
          % (s, sp.sum(), hasp[sp].mean(), hasp[~sp].mean()))
    for lo, hi in [(20, 40), (40, 100), (100, 1000), (1000, 10**9)]:
        m = sp & (n >= lo) & (n < hi)
        idx = np.array([pid.get(x, -1) for x in o['prog_haloID'][m & hasp]], int)
        idx = idx[idx >= 0]
        print('   Nfof [%d,%d) n=%d with progenitor %.3f, progenitor a split host %.3f'
              % (lo, min(hi, 99999999), m.sum(), hasp[m].mean() if m.sum() else np.nan,
                 ((pf[idx] >> 9) & 1).mean() if len(idx) else np.nan))
    lk = rd(s, 'links')
    nm = set(o['haloID'][sp & ~hasp])
    best = {}
    for pr, de, nn in zip(lk['prog_haloID'], lk['desc_haloID'], lk['nshared']):
        if de in nm and nn > best.get(de, (0, 0))[0]:
            best[de] = (nn, pr)
    don = np.array([pid.get(v[1], -1) for v in best.values()], int)
    don = don[don >= 0]
    print('   split hosts without progenitor %d: largest donor a split host %.3f, median donor Nfof %.0f'
          % (len(nm), ((pf[don] >> 9) & 1).mean() if len(don) else np.nan,
             np.median(p['Nfof'][don]) if len(don) else 0))
