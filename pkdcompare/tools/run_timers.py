#!/usr/bin/env python3
"""Where the time of FastPM runs went, from their run.log files: FastPM's own profile at the end of the run (mean over
ranks of each timer: the force and its r2c, c2r, readout, ghosts, decomposition; the interpolation, which holds the
output steps, and halo_otf's steps within it), and the sums over outputs of the halo_otf lines (rank 0: halo steps,
and the fields' filters, c2r, readout and coarse grids).

    run_timers.py NAME=RUNLOG [NAME=RUNLOG ...] [--json out.json]

Columns: wall (the profile's last timestamp), force (fastpm_do_force), its r2c and c2r, the other force parts, the
P(k) of each step (write_powerspectrum), interpolation (outputs), of which halo steps and fields (halo_otf), and the
fields' four timers. All in seconds.
"""
import argparse
import json
import re


def parse(path):
    prof, snaps, fields = {}, [], []
    last_t = 0.0
    pat_prof = re.compile(r'^\[\s*([0-9.]+)\s*\]:\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\w+) : (\w+) : (\S+)')
    pat_snap = re.compile(r'halo_otf snap (\d+) \(z = ([0-9.]+)\): (\d+) halos; time (.*) total ([0-9.]+) s')
    pat_fld = re.compile(r'halo_otf: fields: .*kernels/filters ([0-9.]+) s, c2r ([0-9.]+) s, readout ([0-9.]+) s, '
                         r'coarse grids ([0-9.]+) s')
    with open(path, 'rb') as f:
        for raw in f:
            line = raw.decode('latin-1')
            m = re.match(r'^\[\s*([0-9.]+)\s*\]', line)
            if m:
                last_t = float(m.group(1))
            m = pat_prof.match(line)
            if m:
                key = '%s:%s' % (m.group(6), m.group(5))
                prof[key] = prof.get(key, 0.0) + float(m.group(4))   # mean over ranks
                continue
            m = pat_snap.search(line)
            if m:
                parts = dict((k, float(v)) for k, v in re.findall(r'(\S+) ([0-9.]+)', m.group(4)))
                parts['total'] = float(m.group(5))
                snaps.append(parts)
                continue
            m = pat_fld.search(line)
            if m:
                fields.append([float(x) for x in m.groups()])
    g = lambda k: prof.get(k, 0.0)
    out = {
        'wall': last_t,
        'force': g('fastpm_do_force:force'),
        'force_r2c': g('_fastpm_solver_compute_delta_k:r2c'),
        'force_c2r': g('fastpm_solver_compute_force_realspace:c2r'),
        'force_readout': g('fastpm_solver_compute_force_realspace:readout'),
        'force_reduce': g('fastpm_solver_compute_force_realspace:reduce'),
        'force_ghosts': g('_fastpm_solver_create_ghosts:ghosts'),
        'force_paint': g('_fastpm_solver_compute_delta_k:paint'),
        'force_decompose': g('fastpm_do_force:decompose'),
        'pk': g('write_powerspectrum:compute'),
        'interpolation': g('fastpm_do_interpolation:interpolation'),
        'halo': sum(s['total'] for s in snaps),
        'fields': sum(s.get('fields', 0.0) for s in snaps),
        'fofids': sum(s.get('fof+ids', 0.0) for s in snaps),
        'nout': len(snaps),
    }
    for i, k in enumerate(('f_filters', 'f_c2r', 'f_readout', 'f_coarse')):
        out[k] = sum(r[i] for r in fields)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='NAME=path/to/run.log')
    ap.add_argument('--json')
    A = ap.parse_args()
    res = {}
    for r in A.runs:
        name, path = r.split('=', 1)
        res[name] = parse(path)
    cols = ['wall', 'force', 'force_r2c', 'force_c2r', 'pk', 'interpolation', 'halo', 'fofids', 'fields',
            'f_filters', 'f_c2r', 'f_readout', 'f_coarse', 'nout']
    w = max(len(n) for n in res) + 2
    print('%-*s' % (w, 'run') + ''.join('%11s' % c for c in cols))
    for n, v in res.items():
        print('%-*s' % (w, n) + ''.join(('%11d' % v[c]) if c == 'nout' else ('%11.1f' % v[c]) for c in cols))
    if A.json:
        with open(A.json, 'w') as f:
            json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
