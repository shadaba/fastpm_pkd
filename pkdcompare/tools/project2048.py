#!/usr/bin/env python3
"""Project a 2048^3 run's time from a measured 2048^3 log and two 512^3 logs of the same configuration.

For each part (the halo_otf steps summed over outputs, and the solver's clocks, mean over ranks; the halo_otf steps as
logged, i.e. the slowest rank's), the 2048^3 time is scaled by the part's ratio at 512^3, new build against the build
of the 2048^3 run:  T_2048(new) = T_2048(old) * T_512(new) / T_512(old). The remainder of the wall time (what no part
covers) is kept as it was. Parts set by the balance over ranks (FOF, SO) scale with the rank count and the clustering,
so the projection is a guide, not a measurement.

    project2048.py --big run2048.log --old ref512.log --new new512.log [--wall 47832]
"""
import argparse
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_time_sums as hts  # noqa: E402

HALO = ['fof+ids', 'links', 'centre', 'SO', 'spheres', 'fields', 'write']
# solver clocks (name, function) outside halo_otf; 'force' contains the force's own clocks, which are listed for
# information; the projection uses the force total scaled part by part
FORCE_PARTS = [('paint', '_fastpm_solver_compute_delta_k'), ('r2c', '_fastpm_solver_compute_delta_k'),
               ('transfer', '_fastpm_solver_compute_delta_k'), ('event', '_force_event_on_delta_k'),
               ('transfer', 'fastpm_solver_compute_force_realspace'), ('c2r', 'fastpm_solver_compute_force_realspace'),
               ('readout', 'fastpm_solver_compute_force_realspace'), ('reduce', 'fastpm_solver_compute_force_realspace'),
               ('ghosts', '_fastpm_solver_create_ghosts')]
OTHER = [('decompose', 'fastpm_do_force'), ('drift', 'fastpm_do_drift'), ('kick', 'fastpm_do_kick'),
         ('beforetransit', 'fastpm_solver_evolve')]


def load(path):
    snaps, mem, extra, clocks = hts.parse(path)
    halo = {p: sum(s['t'].get(p, 0) for s in snaps) for p in HALO}
    return halo, clocks, len(snaps)


def clock(clocks, name, func):
    v = clocks.get((name, func))
    return v[1] if v else None   # mean over ranks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--big', required=True)
    ap.add_argument('--old', required=True)
    ap.add_argument('--new', required=True)
    ap.add_argument('--wall', type=float, default=None, help='the 2048^3 run\'s wall time [s] (default: evolve clock)')
    ap.add_argument('--unchanged', default='', help='comma-separated labels (as printed, up to the first space after '
                    'the clock name, e.g. "force r2c,force c2r") whose code the builds share: ratio 1, so that the load '
                    'of the node in the 512^3 runs does not enter')
    a = ap.parse_args()
    B, Bc, nb = load(a.big)
    O, Oc, no = load(a.old)
    N, Nc, nn = load(a.new)
    wall = a.wall or clock(Bc, 'evolve', 'run_fastpm')
    print('2048^3 %s (%d outputs); 512^3 old %s (%d), new %s (%d)' % (a.big, nb, a.old, no, a.new, nn))
    print('%-34s %10s %10s %10s %8s %10s' % ('part', '2048 old', '512 old', '512 new', 'ratio', '2048 new'))
    tot_old = tot_new = 0.0

    keep = [u.strip() for u in a.unchanged.split(',') if u.strip()]

    def row(label, b, o, n):
        nonlocal tot_old, tot_new
        if b is None or o is None or n is None or o <= 0:
            print('%-34s %10s %10s %10s' % (label, b, o, n))
            return
        r = n / o
        fixed = any(label.startswith(u) for u in keep)
        if fixed:
            r = 1.0
        print('%-34s %10.0f %10.1f %10.1f %8.3f %10.0f%s' % (label, b, o, n, r, b * r, '  (unchanged code: 1)' if fixed else ''))
        tot_old += b
        tot_new += b * r
    for p in HALO:
        row('halo_otf ' + p, B[p], O[p], N[p])
    for name, func in FORCE_PARTS:
        row('force %s (%s)' % (name, func.replace('fastpm_solver_compute_', '').replace('_fastpm_solver_', '')),
            clock(Bc, name, func), clock(Oc, name, func), clock(Nc, name, func))
    # the force total minus its listed parts (dealias, the gradient, the rest), kept as it was
    fb = clock(Bc, 'force', 'fastpm_do_force')
    parts = sum(clock(Bc, n, f) or 0 for n, f in FORCE_PARTS)
    print('%-34s %10.0f %10s %10s %8s %10.0f' % ('force rest (kept)', fb - parts, '', '', '', fb - parts))
    tot_old += fb - parts
    tot_new += fb - parts
    for name, func in OTHER:
        row('%s (%s)' % (name, func), clock(Bc, name, func), clock(Oc, name, func), clock(Nc, name, func))
    # the snapshots' set-up and undoing (drift, kick, units, the wraps) and the .pkc subsamples: the interpolation
    # clock (mean over ranks) less the halo finder's steps (rank 0's)
    snap = lambda c, h: clock(c, 'interpolation', 'fastpm_do_interpolation') - sum(h[p] for p in HALO)
    row('snapshots (interpolation - halo_otf)', snap(Bc, B), snap(Oc, O), snap(Nc, N))
    rest = wall - tot_old
    print('%-34s %10.0f %10s %10s %8s %10.0f' % ('rest of the wall (kept)', rest, '', '', '', rest))
    print('%-34s %10.0f %10s %10s %8s %10.0f  (%.1f h, %.0f core-h on 192 cores)'
          % ('wall', wall, '', '', '', tot_new + rest, (tot_new + rest) / 3600, (tot_new + rest) / 3600 * 192))


if __name__ == '__main__':
    main()
