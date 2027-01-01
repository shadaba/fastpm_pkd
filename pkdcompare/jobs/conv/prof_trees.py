#!/usr/bin/env python3
"""Where otf_to_parquet.py's tree step spends its time: build_trees with a timer after every statement (to depth 4 of
loops and conditionals; each statement's time is the wall time since the previous timer, summed over iterations).
The function is otf_to_parquet.build_trees itself, recompiled from its source with the timers inserted, so it runs
the same code; --check also runs the original and compares every output array.

  prof_trees.py --tools DIR --otf HALODIR --pp POSTPROCESS --cal CAL.json --box L --npart N [--snaps all|a,b,..]
                [--nproc 8] [--workers 2] [--check] [--top 40]
"""
import argparse
import ast
import inspect
import sys
import textwrap
import time

import numpy as np


def instrumented(O):
    src = textwrap.dedent(inspect.getsource(O.build_trees))
    start = inspect.getsourcelines(O.build_trees)[1]       # file line of the def
    lines = src.splitlines()
    tree = ast.parse(src)
    acc, last = {}, [0.0]

    def _tick(lab):
        t = time.perf_counter()
        acc[lab] = acc.get(lab, 0.0) + t - last[0]
        last[0] = t

    def instr(body, depth):
        out = []
        for st in body:
            if depth < 4 and isinstance(st, (ast.For, ast.While, ast.If, ast.With)):
                st.body = instr(st.body, depth + 1)
                if getattr(st, 'orelse', None):
                    st.orelse = instr(st.orelse, depth + 1)
            out.append(st)
            if not isinstance(st, (ast.FunctionDef, ast.Return, ast.Break, ast.Continue)):
                lab = '%4d %s' % (start + st.lineno - 1, lines[st.lineno - 1].strip()[:90])
                out.append(ast.parse('_tick(%r)' % lab).body[0])
        return out

    fn = tree.body[0]
    fn.body = instr(fn.body, 1)
    ast.fix_missing_locations(tree)
    g = dict(vars(O))
    g['_tick'] = _tick
    exec(compile(tree, '<build_trees instrumented>', 'exec'), g)

    def run(P, om, h):
        acc.clear()
        last[0] = time.perf_counter()
        return g['build_trees'](P, om, h)
    return run, acc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('tools', 'otf', 'pp', 'cal'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--box', type=float, required=True)
    ap.add_argument('--npart', type=int, required=True)
    ap.add_argument('--snaps', default='all')
    ap.add_argument('--nproc', type=int, default=8)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--top', type=int, default=40)
    a = ap.parse_args()
    sys.path.insert(0, a.tools)
    import glob
    import os
    import re
    import otf_to_parquet as O
    O.A = argparse.Namespace(otf=a.otf, out=None, pp=a.pp, cal=a.cal, box=a.box, npart=a.npart, om=0.3137721,
                             hubble=0.6736, tables='basic', seed=12345, nproc=a.nproc, snaps=a.snaps,
                             data_model_md=None, host_rule=None, workers=a.workers)
    sys.path.insert(0, a.pp)
    import halo_table_io
    import cpaint
    O.HTI = halo_table_io
    O.CAL = cpaint.load(a.cal)
    O.HOST_RULE = O.CAL.get('host_rule', 'otf')
    snaps = sorted(int(re.search(r'out_(\d+)\.fofso$', f).group(1)) for f in glob.glob(os.path.join(a.otf, 'out_*.fofso')))
    if a.snaps != 'all':
        lo, hi = (int(v) for v in a.snaps.split('-')) if '-' in a.snaps else (None, None)
        want = set(range(lo, hi + 1)) if lo is not None else {int(v) for v in a.snaps.split(',')}
        snaps = [s for s in snaps if s in want]
    t0 = time.time()
    P = O.pmap(O.prep, snaps)
    N = sum(p['n'] for p in P)
    print('prep: %d outputs, %d halos, %d main links, %.1f s' % (len(P), N, sum(len(p['lprog']) for p in P),
                                                                 time.time() - t0), flush=True)
    run, acc = instrumented(O)
    t1 = time.time()
    T = run(P, O.A.om, O.A.hubble)
    tt = time.time() - t1
    print('build_trees (instrumented): %.1f s' % tt, flush=True)
    tot = sum(acc.values())
    print('top statements (s, share of the timed total %.1f s):' % tot)
    for lab, v in sorted(acc.items(), key=lambda kv: -kv[1])[:a.top]:
        print('  %8.2f %5.1f%%  %s' % (v, 100 * v / tot, lab))
    if a.check:
        t2 = time.time()
        R = O.build_trees(P, O.A.om, O.A.hubble)
        print('build_trees (original): %.1f s' % (time.time() - t2))
        bad = [k for k in R if not (np.array_equal(R[k], T[k], equal_nan=True) if isinstance(R[k], np.ndarray)
                                    else R[k] == T[k])]
        print('instrumented vs original: %s' % ('identical' if not bad else 'DIFFER in ' + ', '.join(bad)))


if __name__ == '__main__':
    main()
