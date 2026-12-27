#!/usr/bin/env python3
"""How far two halo_otf output directories differ: halos matched by their centre (x, y, z, a particle's position),
then the count of halos only in one run, of matched halos whose Nfof or Mvir differ, and the largest changes.

    halo_set_diff.py DIR_A DIR_B [NOUT]       (out_0 .. out_<NOUT-1>.fofso; NOUT 10 by default)

Used for the FOF threads (threads against none: ties after cross-rank sums in another order). cmp_halo_sets.py says
whether the two are the same as sets; this says by how much they are not.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmp_halo_sets as c
A, B = sys.argv[1], sys.argv[2]
NOUT = int(sys.argv[3]) if len(sys.argv) > 3 else 10
for s in range(NOUT):
    a = c.read('%s/out_%d.fofso' % (A, s)); b = c.read('%s/out_%d.fofso' % (B, s))
    ka = {(r['x'], r['y'], r['z']): i for i, r in enumerate(a)}
    kb = {(r['x'], r['y'], r['z']): i for i, r in enumerate(b)}
    if len(ka) != len(a) or len(kb) != len(b): print('  duplicate centres', len(a) - len(ka), len(b) - len(kb))
    common = [k for k in ka if k in kb]
    ia = np.array([ka[k] for k in common]); ib = np.array([kb[k] for k in common])
    onlya = np.array([ka[k] for k in ka if k not in kb], dtype=int)
    onlyb = np.array([kb[k] for k in kb if k not in ka], dtype=int)
    dN = b['Nfof'][ib].astype(np.int64) - a['Nfof'][ia].astype(np.int64)
    rM = b['Mvir'][ib] / np.where(a['Mvir'][ia] > 0, a['Mvir'][ia], np.nan) - 1
    nd = int((dN != 0).sum()); nm = int((np.abs(rM) > 1e-6).sum())
    print('out_%d: %d / %d halos; centres in both %d; only A %d (Nfof %s), only B %d (Nfof %s); Nfof differs %d '
          '(|dN| max %d, median %s); Mvir differs %d (max |rel| %.2g)' % (
          s, len(a), len(b), len(common), len(onlya), sorted(a['Nfof'][onlya].tolist())[:6], len(onlyb),
          sorted(b['Nfof'][onlyb].tolist())[:6], nd, np.abs(dN).max() if nd else 0,
          np.median(np.abs(dN[dN != 0])) if nd else '-', nm, np.nanmax(np.abs(rM)) if nm else 0))
    if nd:
        j = np.argsort(-np.abs(dN))[:4]
        for q in j:
            if dN[q] == 0: continue
            print('    Nfof %d -> %d, Mvir %.4g -> %.4g, pid %d -> %d, flags %d -> %d' % (
                a['Nfof'][ia[q]], b['Nfof'][ib[q]], a['Mvir'][ia[q]], b['Mvir'][ib[q]], a['pid'][ia[q]] >= 0,
                b['pid'][ib[q]] >= 0, a['flags'][ia[q]], b['flags'][ib[q]]))
