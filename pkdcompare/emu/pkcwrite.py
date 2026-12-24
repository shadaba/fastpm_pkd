#!/usr/bin/env python3
"""Minimal .pkc (snapcomp) writer, from pkdgrav3 docs/snapcomp_format.md, for particles changed in Python (notes
sec:emu: the corrected FastPM particles go through the production Rockstar unchanged).

write_like(template, path, pos, vel, ids): one file with the header of an existing .pkc file (same box, redshift,
quantisation, subsample, writer and info text), the given particles, IDs stored raw (id_coder 0) and no potential.
Positions in Mpc/h (wrapped into [0, L)), velocities in km/s. Blocks of the template's block size, particles sorted
by cell key then ID, as the format asks. Readers: pkcreader.py (the production one).

    pkcwrite.py --pp POSTPROCESS --test FILE.pkc     round trip of one file: decode, write, decode, compare
"""
import argparse
import os
import struct
import sys

import numpy as np
import zstandard

HEADER_SIZE = 4096
KIND = [1, 2, 3, 3, 3, 4, 4, 4, 5]


def zigzag(s):
    s = s.astype(np.int64)
    return ((s << 1) ^ (s >> 63)).astype(np.uint64)


def stream(v, kind, cctx):
    v = np.ascontiguousarray(v, dtype=np.uint64)
    mx = int(v.max()) if len(v) else 0
    w = 1 if mx < 1 << 8 else 2 if mx < 1 << 16 else 4 if mx < 1 << 32 else 8
    planes = np.empty((w, len(v)), np.uint8)
    for k in range(w):
        planes[k] = ((v >> np.uint64(8 * k)) & np.uint64(0xFF)).astype(np.uint8)
    data = cctx.compress(planes.tobytes())
    return struct.pack('<BBHII', w, kind, 0, len(v), len(data)), data


def write_like(template, path, pos, vel, ids, pp=None):
    if pp:
        sys.path.insert(0, pp)
    from pkcreader import parse_header
    hb = bytearray(open(template, 'rb').read(HEADER_SIZE))
    h = parse_header(hb)
    L, nc, sub = h['box_size'], h['ncell'], h['sub']
    Q = nc * sub
    n = len(ids)
    X = np.floor(np.mod(np.asarray(pos, np.float64), L) * (Q / L)).astype(np.int64)
    np.clip(X, 0, Q - 1, out=X)
    V = np.rint(np.asarray(vel, np.float64) / h['vel_step']).astype(np.int64)
    cell = X // sub
    off = X - cell * sub
    key = (cell[:, 2] * nc + cell[:, 1]) * nc + cell[:, 0]
    ids = np.asarray(ids, np.uint64)
    o = np.lexsort((ids, key))
    key, off, V, ids = key[o], off[o], V[o], ids[o]
    cctx = zstandard.ZstdCompressor(level=max(1, int(h['zstd_level'])), write_checksum=True)
    bs = int(h['block_size'])
    index = []
    with open(path, 'wb') as f:
        f.write(bytes(HEADER_SIZE))
        for b0 in range(0, n, bs):
            sl = slice(b0, min(n, b0 + bs))
            k = key[sl]
            uk, cnt = np.unique(k, return_counts=True)
            vals = [np.concatenate(([uk[0]], np.diff(uk))), cnt] + [off[sl, d] for d in range(3)] + \
                   [zigzag(V[sl, d]) for d in range(3)] + [ids[sl]]
            tab, dat = zip(*(stream(v, KIND[i], cctx) for i, v in enumerate(vals)))
            blk = b'PKB1' + struct.pack('<IIBBH', len(k), len(uk), len(vals), 0, 0) + b''.join(tab) + b''.join(dat)
            index.append(struct.pack('<QQIIQ', f.tell(), len(blk), len(k), 0, 0))
            f.write(blk)
        idx_off = f.tell()
        f.write(b''.join(index))
        f.write(b'PKCIDX\x00\x01' + struct.pack('<QQQ', idx_off, len(index), n))
        struct.pack_into('<QQ', hb, 16, n, len(index))
        if h['version'] == 2:      # version 2 must carry a potential: keep the layout, mark no potential via v3
            struct.pack_into('<I', hb, 8, 3)
        struct.pack_into('<dd', hb, 4080, 0.0, 1.0)  # no potential
        f.seek(0)
        f.write(bytes(hb))
    return len(index)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pp', required=True)
    ap.add_argument('--test', required=True)
    ap.add_argument('--tmp', default='/tmp')
    a = ap.parse_args()
    sys.path.insert(0, a.pp)
    from pkcreader import PKCFile
    F = PKCFile(a.test)
    x, v, i = F.read()
    out = os.path.join(a.tmp, 'pkcwrite_test.pkc')
    nb = write_like(a.test, out, x, v, i)
    G = PKCFile(out)
    x2, v2, i2 = G.read()
    o1, o2 = np.argsort(i), np.argsort(i2)
    ok = np.array_equal(i[o1], i2[o2]) and np.array_equal(x[o1], x2[o2]) and np.array_equal(v[o1], v2[o2])
    print('%s: %d particles, %d blocks; rewritten %d blocks, %d -> %d bytes; identical: %s; header %s' % (
        a.test, len(i), len(F.counts), nb, os.path.getsize(a.test), os.path.getsize(out), ok,
        {k: G.header[k] for k in ('version', 'n_particles', 'n_blocks', 'subsample', 'writer', 'redshift', 'pot_step')}))
    os.remove(out)
    if not ok:
        sys.exit(1)


if __name__ == '__main__':
    main()
