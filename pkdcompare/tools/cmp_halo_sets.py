#!/usr/bin/env python3
"""Compare two halo_otf output directories as sets: the same halos with the same values, in any order.

halo_otf numbers halos in the order of their FOF roots, so two runs that find the same groups with different roots
(halo_otf_fof_threads 0 against > 0) write the same rows in another order, with other haloID. This matches the rows
of out_<s>.fofso by all their non-index columns, builds the haloID map of each output, and checks the index columns
through it: pid, upid (this output), prog_haloID (an earlier output: haloID = output << 32 | row, and tracked cores
and re-emerging hosts take progenitors from several outputs back) and the rows of out_<s>.links.

    cmp_halo_sets.py DIR_A DIR_B          exit 0 if all agree
"""
import glob, json, os, re, sys
import numpy as np

IDX = ('haloID', 'pid', 'upid', 'prog_haloID')


def read(fn):
    b = open(fn, 'rb').read()
    i = b.index(b'#SAHYADRI-BINARY v1 ')
    j = b.index(b'\n', i)
    h = b[i:j].decode()
    n = int(re.search(r'rows=(\d+)', h).group(1))
    dt = np.dtype([tuple(x) for x in json.loads(h[h.index('dtype=') + 6:])])
    return np.frombuffer(b[j + 1:j + 1 + n * dt.itemsize], dtype=dt)


def keyorder(T, cols):
    keys = [T[c] for c in reversed(cols)]
    return np.lexsort(keys)


def main(da, db):
    snaps = sorted(int(re.search(r'out_(\d+)\.fofso$', f).group(1)) for f in glob.glob(os.path.join(da, 'out_*.fofso')))
    bad = 0
    maps = {}
    gmap = {-1: -1}   # the haloID maps of all outputs so far (haloID carries its output in the upper 32 bits)
    for s in snaps:
        A = read(os.path.join(da, 'out_%d.fofso' % s))
        B = read(os.path.join(db, 'out_%d.fofso' % s))
        if A.dtype != B.dtype or A.size != B.size:
            print('out_%d: rows %d against %d or columns differ' % (s, A.size, B.size)); bad += 1; continue
        val = [c for c in A.dtype.names if c not in IDX]
        oa, ob = keyorder(A, val), keyorder(B, val)
        As, Bs = A[oa], B[ob]
        diff = [c for c in val if not np.array_equal(As[c], Bs[c], equal_nan=As[c].dtype.kind == 'f')]
        # keys unique? (else the map is ambiguous)
        kv = np.stack([As[c].astype(np.float64) for c in val[:8]], axis=1)
        dup = int((np.diff(kv, axis=0) == 0).all(axis=1).sum())
        m = dict(zip(As['haloID'].tolist(), Bs['haloID'].tolist()))
        m[-1] = -1
        maps[s] = m
        gmap.update(m)
        f = lambda x, mp: np.array([mp.get(int(v), -2) for v in x], dtype=np.int64)
        idxbad = []
        for c in ('pid', 'upid'):
            if c in A.dtype.names and not np.array_equal(f(As[c], m), Bs[c]): idxbad.append(c)
        if 'prog_haloID' in A.dtype.names and s - 1 in maps:
            if not np.array_equal(f(As['prog_haloID'], gmap), Bs['prog_haloID']): idxbad.append('prog_haloID')
        nperm = int((As['haloID'] != Bs['haloID']).sum())
        ok = not diff and not idxbad and dup == 0
        bad += not ok
        print('out_%d: %d halos, %d in other places; value columns that differ: %s; index columns that differ: %s; '
              'tied keys %d -> %s' % (s, A.size, nperm, ' '.join(diff) or '-', ' '.join(idxbad) or '-', dup,
                                      'ok' if ok else 'DIFFER'))
        la, lb = os.path.join(da, 'out_%d.links' % s), os.path.join(db, 'out_%d.links' % s)
        if os.path.exists(la) and s - 1 in maps:
            LA, LB = read(la), read(lb)
            pa = f(LA['prog_haloID'], gmap); da_ = f(LA['desc_haloID'], m)
            ta = sorted(zip(pa.tolist(), da_.tolist(), LA['nshared'].tolist(), LA['is_main_desc'].tolist()))
            tb = sorted(zip(LB['prog_haloID'].tolist(), LB['desc_haloID'].tolist(), LB['nshared'].tolist(),
                            LB['is_main_desc'].tolist()))
            okl = ta == tb
            bad += not okl
            print('out_%d.links: %d links, same set through the map: %s' % (s, LA.size, okl))
    return bad


if __name__ == '__main__':
    sys.exit(1 if main(sys.argv[1], sys.argv[2]) else 0)
