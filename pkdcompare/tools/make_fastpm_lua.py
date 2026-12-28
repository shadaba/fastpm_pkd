#!/usr/bin/env python3
"""Write a FastPM parameter file that matches a Sahyadri pkdgrav3 run.

Same ICs as pkdgrav3 (pkdgrav3_seed = iSeed, CLASS P(k) at z = 49, flat matter + Lambda,
no radiation), outputs at the Sahyadri output scale factors (all 101, or a subset).

Time stepping (FastPM steps are independent of the output times):
  --steps N --scheme lin     N steps linear in a from a_start to 1
  --scheme loglin            --nlog steps uniform in log a from a_start to --a-switch, then linear to 1
                             (total N)
  --scheme linlog            --nlin steps linear in a from a_start to --a-switch, then uniform in log a to 1
                             (total N; more steps per dynamical time at high z than lin at the same N)
  --scheme outputs           one step per interval of ALL the outputs in --outputs-file (whatever --outputs
                             writes), after --nlin steps linear in a from a_start to the first output (default
                             --nlin 0: the median output spacing, 6 steps for the Sahyadri outputs); --steps ignored
  --scheme outlin            as outputs up to the last output at or below --a-switch, then the points of the N-step
                             grid linear in a (--steps N) above it (none closer than a quarter of its spacing):
                             --steps 40 --a-switch 0.3333334 = a step per output above z = 2, the 40-step grid below
                             (61 steps for the Sahyadri outputs)
  --scheme outramp           as outlin up to the last output at or below --a-switch, then steps growing by the factor
                             --ramp each (from the last output interval) up to the spacing of the N-step grid linear
                             in a, then steps of that spacing (rounded to end at a = 1): the step grows gently instead
                             of from 0.009 to 0.0245 in a within two steps at z = 2 (notes sec:o106)
Example:
  make_fastpm_lua.py --nc 256 --box 25 --seed 63048 --steps 40 --B 2 --outdir out \
      --outputs 18,27,46,64,100 > run.lua
"""
import argparse
import os
import numpy as np

PROD = '/user/shadab/sahyadri_scratch/sims/Sahyadri_L200N2048/default2048'
_here = os.path.dirname(os.path.abspath(__file__))
PSTEPS = next((f for f in (os.path.join(_here, 'p.par.r3'), os.path.join(_here, '..', 'config', 'L200N2048', 'p.par.r3'))
               if os.path.exists(f)), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nc', type=int, required=True)
    ap.add_argument('--box', type=float, required=True, help='Mpc/h')
    ap.add_argument('--seed', type=int, required=True, help='pkdgrav3 iSeed')
    ap.add_argument('--zstart', type=float, default=49.0,
                    help='redshift of the input P(k) (linear_density_redshift)')
    ap.add_argument('--zinit', type=float, default=None,
                    help='redshift of the first FastPM step (2LPT ICs there); default = zstart')
    ap.add_argument('--steps', type=int, default=40)
    ap.add_argument('--scheme', choices=['lin', 'loglin', 'linlog', 'outputs', 'outlin', 'outramp'], default='lin')
    ap.add_argument('--ramp', type=float, default=1.15, help='outramp: growth factor of the step per step (> 1)')
    ap.add_argument('--nlog', type=int, default=0)
    ap.add_argument('--nlin', type=int, default=0,
                    help='linlog: steps linear in a before --a-switch; outputs, outlin: steps before the first output')
    ap.add_argument('--a-switch', type=float, default=0.1)
    ap.add_argument('--B', type=float, default=2.0, help='pm_nc_factor')
    ap.add_argument('--np-alloc', type=float, default=1.5)
    ap.add_argument('--kernel', default='1_4_DIFF0')
    ap.add_argument('--force-mode', default='fastpm')
    ap.add_argument('--outputs', default='all', help="'all' or comma separated indices into outputs_a.txt")
    ap.add_argument('--outputs-file', default=PROD + '/outputs_a.txt')
    ap.add_argument('--pk', default='pk_z49.txt', help='two-column k P(k) at zstart (from class_pk_z49.dat)')
    ap.add_argument('--outdir', default='out')
    ap.add_argument('--fof', action='store_true', help='also write FastPM FOF catalogues')
    ap.add_argument('--no-snapshot', action='store_true')
    ap.add_argument('--no-sort', action='store_true',
                    help='sort_snapshot = false: skip the global sort by ID before each snapshot')
    ap.add_argument('--painter', default=None, help='painter_type (default cic)')
    ap.add_argument('--pkc', action='store_true',
                    help='write .pkc snapshots (write_pkc = <outdir>/snap) with pkdgrav3 step numbers')
    ap.add_argument('--psteps', default=PSTEPS,
                    help='p.par whose nSteps give the pkdgrav3 step number of each output')
    ap.add_argument('--bigfile', action='store_true', help='with --pkc: also write bigfile snapshots')
    ap.add_argument('--extra', action='append', default=[],
                    help='extra lua line(s), e.g. --extra "pgdc = true" --extra "pgdc_alpha0 = 0.4"')
    a = ap.parse_args()

    aout = np.loadtxt(a.outputs_file)
    idx = np.arange(len(aout)) if a.outputs == 'all' else np.array([int(i) for i in a.outputs.split(',')])
    aout = aout[idx]
    zout = 1 / aout - 1
    a0 = 1 / (1 + (a.zstart if a.zinit is None else a.zinit))
    if a.scheme == 'lin':
        ts = np.linspace(a0, 1, a.steps + 1)
    elif a.scheme == 'outputs':
        aall = np.sort(np.loadtxt(a.outputs_file))
        nl = a.nlin if a.nlin > 0 else max(1, int(round((aall[0] - a0) / np.median(np.diff(aall)))))
        ts = np.concatenate([np.linspace(a0, aall[0], nl + 1), aall[1:]])
    elif a.scheme == 'outlin':
        aall = np.sort(np.loadtxt(a.outputs_file))
        hi = aall[aall <= a.a_switch]
        if len(hi) == 0:
            raise SystemExit('outlin needs an output at or below --a-switch')
        nl = a.nlin if a.nlin > 0 else max(1, int(round((aall[0] - a0) / np.median(np.diff(aall)))))
        t1 = np.concatenate([np.linspace(a0, aall[0], nl + 1), hi[1:]])
        g = np.linspace(a0, 1, a.steps + 1)
        ts = np.concatenate([t1, g[g > t1[-1] + 0.25 * (g[1] - g[0])]])
    elif a.scheme == 'outramp':
        aall = np.sort(np.loadtxt(a.outputs_file))
        hi = aall[aall <= a.a_switch]
        if len(hi) < 2 or a.ramp <= 1:
            raise SystemExit('outramp needs two outputs at or below --a-switch and --ramp > 1')
        nl = a.nlin if a.nlin > 0 else max(1, int(round((aall[0] - a0) / np.median(np.diff(aall)))))
        t1 = list(np.concatenate([np.linspace(a0, aall[0], nl + 1), hi[1:]]))
        dg = (1 - a0) / a.steps
        d, x = t1[-1] - t1[-2], t1[-1]
        while d < dg:
            d = min(d * a.ramp, dg)
            if x + d > 1 - 0.5 * dg:
                break
            x += d
            t1.append(x)
        n = max(1, int(round((1 - x) / dg)))
        ts = np.concatenate([t1, np.linspace(x, 1, n + 1)[1:]])
    elif a.scheme == 'linlog':
        if not 0 < a.nlin < a.steps or not a0 < a.a_switch < 1:
            raise SystemExit('linlog needs 0 < --nlin < --steps and a_start < --a-switch < 1')
        t1 = np.linspace(a0, a.a_switch, a.nlin + 1)
        t2 = np.exp(np.linspace(np.log(a.a_switch), 0.0, a.steps - a.nlin + 1))[1:]
        ts = np.concatenate([t1, t2])
    else:
        nlog = a.nlog
        t1 = np.exp(np.linspace(np.log(a0), np.log(a.a_switch), nlog + 1))
        t2 = np.linspace(a.a_switch, 1, a.steps - nlog + 1)[1:]
        ts = np.concatenate([t1, t2])
    ts[-1] = 1.0

    L = []
    L.append('-- FastPM run matched to Sahyadri pkdgrav3 (written by make_fastpm_lua.py)')
    L.append('nc = %d' % a.nc)
    L.append('boxsize = %.10g' % a.box)
    L.append('time_step = {%s}' % ', '.join('%.10g' % t for t in ts))
    L.append('output_redshifts = {%s}' % ', '.join('%.10g' % max(z, 0.0) for z in zout))
    L.append('Omega_m = 0.3137721')
    L.append('h = 0.6736')
    L.append('T_cmb = 0')
    L.append('read_powerspectrum = "%s"' % a.pk)
    L.append('linear_density_redshift = %.10g' % a.zstart)
    L.append('pkdgrav3_seed = %d' % a.seed)
    L.append('force_mode = "%s"' % a.force_mode)
    L.append('kernel_type = "%s"' % a.kernel)
    L.append('pm_nc_factor = %.10g' % a.B)
    L.append('np_alloc_factor = %.10g' % a.np_alloc)
    if a.no_sort:
        L.append('sort_snapshot = false')
    if a.painter:
        L.append('painter_type = "%s"' % a.painter)
    if a.pkc:
        import re
        txt = open(a.psteps).read()
        nsteps = [int(v) for v in re.search(r'^nSteps\s*=\s*\[([^\]]*)\]', txt, re.M).group(1).split(',')]
        steps = np.cumsum(nsteps)[idx]
        L.append('write_pkc = "%s/snap"' % a.outdir)
        L.append('pkc_steps = {%s}' % ', '.join('%d' % v for v in steps))
        L.append('pkc_sim_name = "%s"' % a.outdir)
        L.append('pkc_n_s = 0.9649')
        L.append('pkc_sigma8 = 0.83048239')
    if not a.no_snapshot and (not a.pkc or a.bigfile):
        L.append('write_snapshot = "%s/fastpm"' % a.outdir)
    L.append('write_powerspectrum = "%s/powerspec"' % a.outdir)
    if a.fof:
        L.append('write_fof = "%s/fof"' % a.outdir)
    L.extend(a.extra)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
