#!/usr/bin/env python3
"""The tree step of two versions of otf_to_parquet.py on the same halos: the phase-1 records (prep) of the first
version, then build_trees of each; times, peak memory of each call (resident set growth) and whether every output
array is identical (values and dtypes). With --profile, the second version's build_trees again with a timer after
every statement (prof_trees.instrumented).

  cmp_trees.py --old DIR --new DIR --otf HALODIR --pp POSTPROCESS --cal CAL.json --box L --npart N
               [--snaps all|a-b] [--nproc 8] [--profile] [--top 30]
"""
import argparse
import glob
import importlib.util
import os
import queue
import re
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load(name, d):
    sys.path.insert(0, d)                       # cpaint from the same directory
    spec = importlib.util.spec_from_file_location(name, os.path.join(d, 'otf_to_parquet.py'))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m                       # (the fork pool pickles its functions by module name)
    spec.loader.exec_module(m)
    sys.path.remove(d)
    return m


def rss_gb():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 1e6
    return float('nan')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('old', 'new', 'otf', 'pp', 'cal'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--box', type=float, required=True)
    ap.add_argument('--npart', type=int, required=True)
    ap.add_argument('--snaps', default='all')
    ap.add_argument('--nproc', type=int, default=8)
    ap.add_argument('--profile', action='store_true')
    ap.add_argument('--top', type=int, default=30)
    a = ap.parse_args()
    sys.path.insert(0, a.pp)
    import halo_table_io
    O, Nw = load('otf_old', a.old), load('otf_new', a.new)
    import cpaint
    for m in (O, Nw):
        m.A = argparse.Namespace(otf=a.otf, out=None, pp=a.pp, cal=a.cal, box=a.box, npart=a.npart, om=0.3137721,
                                 hubble=0.6736, tables='basic', seed=12345, nproc=a.nproc, snaps=a.snaps,
                                 data_model_md=None, host_rule=None, workers=1)
        m.HTI = halo_table_io
        m.CAL = cpaint.load(a.cal)
        m.HOST_RULE = m.CAL.get('host_rule', 'otf')
    snaps = sorted(int(re.search(r'out_(\d+)\.fofso$', f).group(1)) for f in glob.glob(os.path.join(a.otf, 'out_*.fofso')))
    if a.snaps != 'all':
        lo, hi = (int(v) for v in a.snaps.split('-'))
        snaps = [s for s in snaps if lo <= s <= hi]
    t0 = time.time()
    P = O.pmap(O.prep, snaps)
    print('prep (old): %d outputs, %d halos, %.1f s, RSS %.1f GB' % (len(P), sum(p['n'] for p in P), time.time() - t0,
                                                                  rss_gb()), flush=True)
    import hashlib
    from multiprocessing import get_context

    def status(key):
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith(key + ':'):
                    return int(line.split()[1]) / 1e6
        return float('nan')

    def child(name, q):
        m = O if name == 'old' else Nw
        r0 = status('VmRSS')
        t1 = time.time()
        T = m.build_trees(P, 0.3137721, 0.6736)
        dt = time.time() - t1
        if 'last_mm_k' in T:                      # (the new version keeps scale_of_last_MM as output indices)
            T['last_mm'] = m.last_mm_of(T, slice(None))
            del T['last_mm_k']
        hs = {k: (hashlib.sha1(np.ascontiguousarray(v).view(np.uint8)).hexdigest(), str(v.dtype), v.shape)
              if isinstance(v, np.ndarray) else repr(v) for k, v in T.items()}
        q.put(dict(t=dt, rss0=r0, hwm=status('VmHWM'), hashes=hs))

    res = {}
    ctx = get_context('fork')
    for name in ('new', 'old'):                   # each in its own process: its own peak
        q = ctx.Queue()
        pr = ctx.Process(target=child, args=(name, q))
        pr.start()
        while True:                                # a child killed by a signal (e.g. the OOM killer) sends nothing
            try:
                res[name] = q.get(timeout=30)
                break
            except queue.Empty:
                if not pr.is_alive():
                    raise RuntimeError('build_trees %s: the child process died, exit code %s (-9: killed, e.g. by '
                                       'the OOM killer; -11: segfault)' % (name, pr.exitcode))
        pr.join()
        r = res[name]
        print('build_trees %s: %.1f s; RSS at the start %.2f GB, peak %.2f GB (+%.2f GB)'
              % (name, r['t'], r['rss0'], r['hwm'], r['hwm'] - r['rss0']), flush=True)
    R, T = res['old']['hashes'], res['new']['hashes']
    bad = sorted(k for k in set(R) | set(T) if R.get(k) != T.get(k))
    print('old vs new: %s (%d arrays compared by sha1, dtype and shape)'
          % ('identical' if not bad else 'DIFFER in ' + ', '.join(bad), len(R)), flush=True)
    if a.profile:
        import prof_trees
        run, acc = prof_trees.instrumented(Nw)
        t1 = time.time()
        run(P, 0.3137721, 0.6736)
        tot = sum(acc.values())
        print('new, instrumented: %.1f s; top statements (s, share of %.1f s):' % (time.time() - t1, tot))
        for lab, v in sorted(acc.items(), key=lambda kv: -kv[1])[:a.top]:
            print('  %8.2f %5.1f%%  %s' % (v, 100 * v / tot, lab))


if __name__ == '__main__':
    main()
