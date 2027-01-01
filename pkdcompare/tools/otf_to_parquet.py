#!/usr/bin/env python3
"""FastPM on-the-fly halo catalogues -> Sahyadri production Parquet halo tables.

Reads halo_otf's out_<snap>.fofso / .links / .vahc / .vpot / .tens and writes, per output,

    <out>/out_<snap>_basic.parquet, out_<snap>_extended.parquet, out_<snap>_vahc.parquet [, out_<snap>_tens.parquet]

with the column names, order and dtypes of the production tables (Sahyadri_L200N2048/default2048/r*/parquet) and their
encodings (sahyadri fits_to_parquet.py: zstd level 3, statistics on, row groups of at most 2^20 rows or 256 MB; vahc
and tens floats byte-stream-split without dictionary). The four tables of an output have the same rows in the same
order. Extra FastPM columns follow the production ones. Every file carries its column definitions in the Parquet
key-value metadata ('data_model', JSON) and the run in 'fastpm_run'; docs/fastpm_halo_data_model.md is generated from
the same table (--data-model-md).

Calibrated and painted columns (cpaint calibration, e.g. calib/cpaint_L200N2048.json):
  * Mvir: FastPM's SO virial mass mapped per output to the pkdgrav3-equivalent mass (the calibration's abundance-
    matching mass map); Mvir_fastpm keeps FastPM's own. Rvir: virial radius of Mvir, Rvir_fastpm (Mvir/Mvir_fastpm)^(1/3).
  * pid, upid (host rule 'cal', the default when the calibration was fitted with it, see cpaint_remap.py): Rockstar's
    host rule re-applied with these Mvir and Rvir (cpaint.host_parents, the rule of halo_otf.c), so that no host lies
    inside a bigger halo's Rvir of the tables; host rule 'otf': halo_otf's in-run pid and upid (Mvir_fastpm,
    Rvir_fastpm). flags_fastpm keeps halo_otf's flags (bit 12: subhalo by the in-run rule).
  * rs = Rvir / c, c drawn from P(c | Mvir, environment) of pkdgrav3 Rockstar hosts (cpaint.paint; deterministic in
    (seed, output, haloID)); rs_fastpm is FastPM's own (Klypin) scale radius.
  * merger-history columns use the calibrated Mvir.

Merger history and tree columns follow consistent-trees: halo_trees_to_catalog.pl (Mpeak, Vpeak, Macc, Vacc,
Halfmass_Scale, accretion rates, Mpeak_Scale, Acc_Scale, First_Acc_*, Vmax@Mpeak, Log_, future mergers) and
find_parents_and_cleanup.c (scale_of_last_MM), on the in-run links: each halo's descendant is its is_main_desc = 1
link (possibly up to halo_otf_ngap outputs later), the main progenitor of a halo is its most massive progenitor.
Depth-first, breadth-first, tree-root and co-progenitor IDs are those of the resulting forest (one tree per halo
without descendant). Columns FastPM does not provide are NaN (floats) or -1 (integers).

usage: otf_to_parquet.py --otf HALODIR --out PARQUETDIR --pp POSTPROCESS --cal CAL.json --box L --npart N
                         [--om 0.3137721] [--hubble 0.6736] [--tables basic,extended,vahc[,tens]] [--seed 12345]
                         [--nproc 8] [--snaps all|a,b,..]
       otf_to_parquet.py --data-model-md FILE
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

G_ROCKSTAR = 4.30091727e-9      # Mpc (km/s)^2 / Msun (halo_otf.c, Rockstar)
G_CTREES = 4.30117902e-9        # consistent-trees MassConversions::Dyn_time
RHO_CRIT = 2.77519737e11        # (Msun/h) / (Mpc/h)^3
MAJOR_MERGER = 0.3              # consistent-trees MAJOR_MERGER (production merger_tree.cfg)
VERSION = 'otf_to_parquet.py 1.2 (2027-01-01)'

BASIC = ['id', 'pid', 'Mvir', 'Rvir', 'rs', 'vrms', 'x', 'y', 'z', 'vx', 'vy', 'vz', 'Mvir_all', 'M200b', 'M200c',
         'M500c', 'M2500c', 'T/|U|', 'Mpeak', 'Vpeak', 'b1']
# 1.2: the SO masses are painted (mdpaint.py) and FastPM's own go to <name>_fastpm; the production columns that held
# FastPM's own profile measurements (RAW_*) are NaN, those values in <name>_fastpm; FastPM's own radii R_fastpm
MDP = ['M200b', 'M200c', 'M500c', 'M2500c']
RAW_BASIC = ['vrms', 'Vpeak']
RAW_EXT = ['vmax', 'Jx', 'Jy', 'Jz', 'Xoff', 'Voff', 'Spin_Bullock', 'Halfmass_Radius', 'Vacc', 'Acc_Log_Vmax_Inst',
           'Acc_Log_Vmax_1*Tdyn', 'First_Acc_Vmax', 'Vmax\\@Mpeak', 'Log_']
RAW_EXTRA = ['R200b', 'R200c', 'R500c', 'R2500c', 'Rvmax']
BASIC_X = ['Mvir_fastpm', 'Rvir_fastpm', 'rs_fastpm'] + [c + '_fastpm' for c in MDP + RAW_BASIC]
EXTENDED = ['scale', 'desc_scale', 'desc_id', 'num_prog', 'upid', 'desc_pid', 'phantom', 'sam_Mvir', 'mmp?',
            'scale_of_last_MM', 'vmax', 'Jx', 'Jy', 'Jz', 'Spin', 'Breadth_first_ID', 'Depth_first_ID', 'Tree_root_ID',
            'Orig_halo_ID', 'Snap_idx', 'Next_coprogenitor_depthfirst_ID', 'Last_progenitor_depthfirst_ID',
            'Last_mainleaf_depthfirst_ID', 'Tidal_Force', 'Tidal_ID', 'Rs_Klypin', 'Xoff', 'Voff', 'Spin_Bullock',
            'b_to_a', 'c_to_a', 'A[x]', 'A[y]', 'A[z]', 'b_to_a_500c', 'c_to_a_500c', 'A[x]_500c', 'A[y]_500c',
            'A[z]_500c', 'M_pe_Behroozi', 'M_pe_Diemer', 'Halfmass_Radius', 'Macc', 'Vacc', 'Halfmass_Scale',
            'Acc_Rate_Inst', 'Acc_Rate_100Myr', 'Acc_Rate_1*Tdyn', 'Acc_Rate_2*Tdyn', 'Acc_Rate_Mpeak',
            'Acc_Log_Vmax_Inst', 'Acc_Log_Vmax_1*Tdyn', 'Mpeak_Scale', 'Acc_Scale', 'First_Acc_Scale',
            'First_Acc_Mvir', 'First_Acc_Vmax', 'Vmax\\@Mpeak', 'Tidal_Force_Tdyn', 'Log_', 'Time_to_future_merger',
            'Future_merger_MMP_ID', 'Spin_at_Mpeak_Scale']
EXTENDED_X = (['Nfof', 'Mfof'] + [c + '_fastpm' for c in RAW_EXTRA] + ['x_cm', 'y_cm', 'z_cm', 'vx_fof', 'vy_fof',
              'vz_fof', 'phi_min', 'flags_fastpm', 'logc_paint', 'paint_model'] + [c + '_fastpm' for c in RAW_EXT])
SCALES = ['R2R200b', 'R4R200b', 'R6R200b', 'R8R200b', 'R2Mpch', 'R3Mpch', 'R5Mpch']
VAHC = (['haloID'] + ['lam%d_%s' % (j, s) for s in SCALES for j in (1, 2, 3)]
        + ['lamH%d_%s' % (j, s) for s in SCALES[-2:] for j in (1, 2, 3)])
SPH = ['rs', 'R200b', 'R0p5vir', 'Rvir', 'R1p5vir']
VPOT = [c for s in SPH for c in ('Np_' + s, 'phi_' + s)] + ['phi_' + s for s in SCALES]
TENS = ['haloID'] + ['tens%s_%s' % (c, s) for s in SCALES for c in ('11', '22', '33', '12', '13', '23')]

INT64 = {'id', 'pid', 'desc_id', 'num_prog', 'upid', 'desc_pid', 'phantom', 'mmp?', 'Breadth_first_ID',
         'Depth_first_ID', 'Tree_root_ID', 'Orig_halo_ID', 'Snap_idx', 'Next_coprogenitor_depthfirst_ID',
         'Last_progenitor_depthfirst_ID', 'Last_mainleaf_depthfirst_ID', 'Tidal_ID', 'Future_merger_MMP_ID', 'haloID',
         'Nfof', 'flags_fastpm', 'paint_model'} | {c for c in VPOT if c.startswith('Np_')}
FLOAT64 = {'x', 'y', 'z', 'scale', 'desc_scale', 'scale_of_last_MM'}


def dtype_of(name):
    return np.int64 if name in INT64 else (np.float64 if name in FLOAT64 else np.float32)


# ---------------------------------------------------------------------------------------------- data model
# kind: production  = production definition, computed the same way (from FastPM's halos and links)
#       fastpm      = production quantity measured by FastPM's in-run halo finder (FOF + spherical overdensity around
#                     the shrinking-sphere centre, all particles, no unbinding, PM force resolution)
#       calibrated  = FastPM measurement mapped to the pkdgrav3-equivalent value (cpaint mass map)
#       painted     = drawn from the calibrated pkdgrav3 distribution given mass and environment
#       unavailable = not computed by FastPM: NaN (float) or -1 (integer)
#       extra       = FastPM column that production does not have
M = 'Msun/h'
DM = {
    # basic
    'id': ('production', '', 'halo ID, unique over all outputs: (output << 32) | index within the output'),
    'pid': ('fastpm', '', 'ID of the least massive halo whose Rvir holds this centre (Rockstar host rule applied '
            'to FOF groups with the calibrated Mvir and Rvir of these tables; FastPM has no subhalo finder, about 5% '
            'of rows have pid >= 0), -1 for hosts. Converter host rule otf (fastpm_run): with Mvir_fastpm, '
            'Rvir_fastpm, as halo_otf in the run'),
    'Mvir': ('calibrated', M, 'virial mass (Bryan & Norman), pkdgrav3-equivalent: Mvir_fastpm mapped with the '
             'calibration mass map of this output (host mass function matches pkdgrav3 Rockstar to a few %). '
             '0 for FOF groups whose centre does not reach the virial density (small groups: at 512^3 / 50 Mpc/h, '
             '20% of those with 20-30 particles, 10% with 30-50, 4% with 50-100, <1% above; 3% of all rows, 10% '
             'at z = 0); kept so that the trees stay connected: select Mvir > 0'),
    'Rvir': ('calibrated', 'kpc/h comoving', 'virial radius of Mvir: Rvir_fastpm (Mvir / Mvir_fastpm)^(1/3)'),
    'rs': ('painted', 'kpc/h comoving', 'NFW scale radius Rvir / c, c drawn from P(c | Mvir, tidal environment, '
           'b1) of pkdgrav3 Rockstar hosts (cpaint, normal-score model; fixed by seed, output and id)'),
    'vrms': ('fastpm', 'km/s', 'velocity dispersion of all particles within Rvir_fastpm about their mean velocity'),
    'x': ('fastpm', 'Mpc/h comoving', 'centre: shrinking sphere over FOF members (pkdgrav3 frame)'),
    'y': ('fastpm', 'Mpc/h comoving', 'centre, see x'), 'z': ('fastpm', 'Mpc/h comoving', 'centre, see x'),
    'vx': ('fastpm', 'km/s peculiar', 'core velocity: mean within 0.1 Rvir_fastpm'),
    'vy': ('fastpm', 'km/s peculiar', 'see vx'), 'vz': ('fastpm', 'km/s peculiar', 'see vx'),
    'Mvir_all': ('unavailable', M, 'no unbinding in FastPM; its all-particle virial mass is Mvir_fastpm'),
    'M200b': ('fastpm', M, 'SO mass, 200 x mean density (not calibrated)'),
    'M200c': ('fastpm', M, 'SO mass, 200 x critical density (not calibrated)'),
    'M500c': ('fastpm', M, 'SO mass, 500 x critical density (not calibrated)'),
    'M2500c': ('fastpm', M, 'SO mass, 2500 x critical density (not calibrated; 0 where the centre is below '
               'that density, common below ~1e12 at the production spacing)'),
    'T/|U|': ('unavailable', '', 'needs particle potential energies'),
    'Mpeak': ('calibrated', M, 'peak Mvir along the main branch (consistent-trees definition)'),
    'Vpeak': ('fastpm', 'km/s', 'peak vmax along the main branch (FastPM vmax, see vmax)'),
    'b1': ('fastpm', '', 'halo-by-halo linear bias, sahyadri vahc definition (production grid and kmax), from '
           'the FastPM density field'),
    'Mvir_fastpm': ('extra', M, "FastPM's own SO virial mass around the centre (all particles)"),
    'Rvir_fastpm': ('extra', 'kpc/h comoving', "FastPM's own virial radius"),
    'rs_fastpm': ('extra', 'kpc/h comoving', "FastPM's own scale radius from Vmax / Vvir (Klypin); not resolved at "
                  "the production spacing below ~1e13, use rs"),
    # extended
    'scale': ('production', '', 'scale factor of the output'),
    'desc_scale': ('production', '', 'scale factor of the descendant (0 if none); the descendant may be up to '
                   'halo_otf_ngap outputs later (halo missing at up to ngap - 1 outputs; no phantom halos)'),
    'desc_id': ('production', '', 'ID of the descendant (is_main_desc = 1 link), -1 if none'),
    'num_prog': ('production', '', 'number of halos whose descendant this is (FOF groups absorb infalling halos at '
                 'once, so massive hosts have many more progenitors than in Rockstar + consistent-trees)'),
    'upid': ('fastpm', '', 'ID of the most massive halo whose Rvir holds this centre (the rule of pid), -1 for '
             'hosts'),
    'desc_pid': ('production', '', 'pid of the descendant, -1 if none'),
    'phantom': ('production', '', 'always 0 (no phantom halos)'),
    'sam_Mvir': ('calibrated', M, 'equal to Mvir (consistent-trees smooths it; not done here)'),
    'mmp?': ('production', '', '1 if this is the most massive progenitor of its descendant (or has none)'),
    'scale_of_last_MM': ('production', '', 'scale of the last major merger (host progenitor with Mvir above 0.3/1.3 '
                         'of the descendant, or a halo with a host main progenitor entering Rvir with that ratio; '
                         'find_parents_and_cleanup.c); scale of the first appearance if none'),
    'vmax': ('fastpm', 'km/s', 'maximum circular velocity within Rvir_fastpm; resolution-limited (low) below '
             '~1e12 at the production spacing'),
    'Jx': ('fastpm', 'Msun/h Mpc/h km/s physical', 'angular momentum of the particles within Rvir_fastpm about the '
           'centre and core velocity (Rockstar definition, no unbinding)'),
    'Jy': ('fastpm', 'Msun/h Mpc/h km/s physical', 'see Jx'), 'Jz': ('fastpm', 'Msun/h Mpc/h km/s physical', 'see Jx'),
    'Spin': ('unavailable', '', 'Peebles spin needs the total energy'),
    'Breadth_first_ID': ('production', '', 'breadth-first order in the forest: trees in Depth_first_ID order, '
                         'within a tree by output (latest first) then Depth_first_ID'),
    'Depth_first_ID': ('production', '', 'depth-first order in the forest: roots by output (latest first) and '
                       'mass; progenitors most massive first'),
    'Tree_root_ID': ('production', '', 'ID of the last descendant of this branch (z = 0 for most halos)'),
    'Orig_halo_ID': ('production', '', 'index of the halo within its output (id & 0xffffffff)'),
    'Snap_idx': ('production', '', 'output index (0 .. 100 for the sahyadri outputs)'),
    'Next_coprogenitor_depthfirst_ID': ('production', '', 'Depth_first_ID of the next progenitor of the same '
                                        'descendant, -1 if none'),
    'Last_progenitor_depthfirst_ID': ('production', '', 'largest Depth_first_ID in the subtree of this halo'),
    'Last_mainleaf_depthfirst_ID': ('production', '', 'Depth_first_ID of the earliest halo of the main branch'),
    'Tidal_Force': ('unavailable', '', 'not computed'), 'Tidal_ID': ('unavailable', '', 'not computed (-1)'),
    'Rs_Klypin': ('unavailable', 'kpc/h comoving', "not resolved (FastPM's own estimate is rs_fastpm; painted: rs)"),
    'Xoff': ('fastpm', 'kpc/h comoving', 'offset of the mean position within Rvir_fastpm from the centre'),
    'Voff': ('fastpm', 'km/s', 'offset of the mean velocity within Rvir_fastpm from the core velocity'),
    'Spin_Bullock': ('fastpm', '', '|J| / (Mvir_fastpm sqrt(2 G Mvir_fastpm Rvir_fastpm)), Rockstar formula'),
    'b_to_a': ('unavailable', '', 'shapes not computed'), 'c_to_a': ('unavailable', '', 'shapes not computed'),
    'A[x]': ('unavailable', '', 'shapes not computed'), 'A[y]': ('unavailable', '', 'shapes not computed'),
    'A[z]': ('unavailable', '', 'shapes not computed'),
    'b_to_a_500c': ('unavailable', '', 'shapes not computed'), 'c_to_a_500c': ('unavailable', '', 'shapes not computed'),
    'A[x]_500c': ('unavailable', '', 'shapes not computed'), 'A[y]_500c': ('unavailable', '', 'shapes not computed'),
    'A[z]_500c': ('unavailable', '', 'shapes not computed'),
    'M_pe_Behroozi': ('unavailable', M, 'pseudo-evolution correction not computed'),
    'M_pe_Diemer': ('unavailable', M, 'pseudo-evolution correction not computed'),
    'Halfmass_Radius': ('fastpm', 'kpc/h comoving', 'radius holding half the particles within Rvir_fastpm'),
    'Macc': ('calibrated', M, 'Mvir at accretion (current Mvir for hosts; consistent-trees)'),
    'Vacc': ('fastpm', 'km/s', 'vmax at accretion (current vmax for hosts)'),
    'Halfmass_Scale': ('calibrated', '', 'scale of the last main-branch halo before Mvir first reaches Mpeak/2 '
                       '(consistent-trees algorithm)'),
    'Acc_Rate_Inst': ('calibrated', 'Msun/h/yr', 'Mvir growth since the main progenitor'),
    'Acc_Rate_100Myr': ('calibrated', 'Msun/h/yr', 'Mvir growth over the past 100 Myr (interpolated in time)'),
    'Acc_Rate_1*Tdyn': ('calibrated', 'Msun/h/yr', 'Mvir growth over one virial dynamical time'),
    'Acc_Rate_2*Tdyn': ('calibrated', 'Msun/h/yr', 'Mvir growth over two dynamical times'),
    'Acc_Rate_Mpeak': ('calibrated', 'Msun/h/yr', 'Mpeak growth since z + 0.5'),
    'Acc_Log_Vmax_Inst': ('fastpm', 'dex/yr', 'growth rate of log10 vmax since the main progenitor'),
    'Acc_Log_Vmax_1*Tdyn': ('fastpm', 'dex/yr', 'growth rate of log10 vmax over one dynamical time'),
    'Mpeak_Scale': ('calibrated', '', 'scale at which Mpeak was reached'),
    'Acc_Scale': ('fastpm', '', 'scale of the last accretion (current scale for hosts)'),
    'First_Acc_Scale': ('fastpm', '', 'scale of the first passage through a larger halo (consistent-trees rule)'),
    'First_Acc_Mvir': ('calibrated', M, 'Mvir at First_Acc_Scale'),
    'First_Acc_Vmax': ('fastpm', 'km/s', 'vmax at First_Acc_Scale'),
    'Vmax\\@Mpeak': ('fastpm', 'km/s', 'vmax at Mpeak_Scale'),
    'Tidal_Force_Tdyn': ('unavailable', '', 'not computed'),
    'Log_': ('fastpm', '', 'log10 of vmax over vmax one dynamical time ago, or Vmax@Mpeak if Mpeak was earlier '
             '(consistent-trees Log_(Vmax/Vmax_max(Tdyn;TMpeak)))'),
    'Time_to_future_merger': ('production', 'Gyr', 'time until the halo merges into a larger halo, -1 if never'),
    'Future_merger_MMP_ID': ('production', '', 'main progenitor of the halo it merges into (its own ID if it '
                             'never merges)'),
    'Spin_at_Mpeak_Scale': ('unavailable', '', 'Peebles spin not available'),
    'Nfof': ('extra', '', 'FOF group size (particles)'), 'Mfof': ('extra', M, 'FOF mass'),
    'R200b': ('extra', 'kpc/h comoving', 'radius of M200b'), 'R200c': ('extra', 'kpc/h comoving', 'radius of M200c'),
    'R500c': ('extra', 'kpc/h comoving', 'radius of M500c'), 'R2500c': ('extra', 'kpc/h comoving', 'radius of M2500c'),
    'Rvmax': ('extra', 'kpc/h comoving', 'radius of vmax'),
    'x_cm': ('extra', 'Mpc/h comoving', 'FOF centre of mass'), 'y_cm': ('extra', 'Mpc/h comoving', 'see x_cm'),
    'z_cm': ('extra', 'Mpc/h comoving', 'see x_cm'),
    'vx_fof': ('extra', 'km/s', 'FOF mean velocity'), 'vy_fof': ('extra', 'km/s', 'see vx_fof'),
    'vz_fof': ('extra', 'km/s', 'see vx_fof'),
    'phi_min': ('extra', '(km/s)^2', 'lowest particle potential in the FOF group'),
    'flags_fastpm': ('extra', '', 'halo_otf flags (bits 0-4: SO radius at the search edge for 200b, vir, 200c, '
                     '500c, 2500c; 8, 10, 11: progenitor from a fragment / own drift / tracked core; 9: split host; '
                     '12: centre inside a larger Rvir)'),
    'logc_paint': ('extra', '', 'log10 c of the painting model at zero residual (conditional median)'),
    'paint_model': ('extra', '', '1: c painted from mass and environment, 0: from mass only (no vahc row)'),
    'haloID': ('production', '', 'halo ID (= id of the basic table)'),
}

# 1.2: painted SO masses and the raw columns moved to <name>_fastpm
for _c in MDP:
    _k, _u, _d = DM[_c]
    DM[_c + '_fastpm'] = ('fastpm', _u, "FastPM's own " + _d.replace(' (not calibrated)', '').replace(
        '(not calibrated; ', '(').replace('SO mass', 'SO mass around the centre, all particles'))
DM['M200b'] = ('painted', M, 'drawn from the pkdgrav3 distribution given Mvir, the painted concentration and the '
               'environment (mdpaint.py; chained ratios M200b/Mvir, M200c/M200b, M500c/M200c, M2500c/M500c, fitted on '
               'the production hosts): M200b = Mvir 10^y1; NaN without the calibration\'s mdelta model')
DM['M200c'] = ('painted', M, 'see M200b: M200c = M200b 10^y2')
DM['M500c'] = ('painted', M, 'see M200b: M500c = M200c 10^y3')
DM['M2500c'] = ('painted', M, 'see M200b: M2500c = M500c 10^y4 (0 with the pkdgrav3 probability of a zero at this '
                'mass)')
for _c in RAW_BASIC + RAW_EXT:
    _k, _u, _d = DM[_c]
    DM[_c + '_fastpm'] = ('fastpm', _u, _d.replace('see vmax', 'see vmax_fastpm').replace('see Jx', 'see Jx_fastpm'))
    DM[_c] = ('unavailable', _u, "not calibrated for FastPM: NaN; FastPM's own value is %s_fastpm" % _c)
for _c in RAW_EXTRA:
    _k, _u, _d = DM.pop(_c)
    DM[_c + '_fastpm'] = ('extra', _u, "FastPM's own " + _d.replace('radius of M', 'radius of M').replace(
        'M200b', 'M200b_fastpm').replace('M200c', 'M200c_fastpm').replace('M500c', 'M500c_fastpm').replace(
        'M2500c', 'M2500c_fastpm'))
for c in VAHC[1:]:
    DM[c] = ('fastpm', '', 'tidal tensor eigenvalue (sahyadri vahc definition, from the FastPM density field on the '
             'production grid)')
SPH_TXT = {'rs': 'rs_fastpm', 'R200b': 'R200b', 'R0p5vir': '0.5 Rvir_fastpm', 'Rvir': 'Rvir_fastpm',
           'R1p5vir': '1.5 Rvir_fastpm'}
for s_ in SPH:
    DM['Np_' + s_] = ('fastpm', '', 'particles within %s of the centre (z <= 0.5 outputs only, as production)' % SPH_TXT[s_])
    DM['phi_' + s_] = ('fastpm', '(km/s)^2', 'mean FastPM particle potential within %s of the centre, self term '
                       'removed (z <= 0.5 outputs only)' % SPH_TXT[s_])
for s_ in SCALES:
    DM['phi_' + s_] = ('fastpm', '(km/s)^2', 'FastPM potential at the halo, Gaussian-smoothed on the scale %s '
                       '(sahyadri vahc definition; z <= 0.5 outputs only)' % s_[1:])
for c in TENS[1:]:
    DM[c] = ('fastpm', '', 'tidal tensor component (sahyadri vahc definition, FastPM density field)')


def data_model_markdown():
    L = ['# FastPM halo tables: data model', '',
         'Generated by `pkdcompare/tools/otf_to_parquet.py --data-model-md` (%s). Each Parquet file carries the '
         'entries of its columns in its key-value metadata (`data_model`, JSON).' % VERSION, '',
         'Kinds: **production** = production definition, computed the same way from FastPM halos and links; '
         '**fastpm** = the production quantity measured by FastPM\'s in-run halo finder (FOF + spherical overdensity '
         'around the shrinking-sphere centre, all particles, no unbinding, PM force resolution); **calibrated** = '
         'FastPM measurement mapped to the pkdgrav3-equivalent value; **painted** = drawn from the calibrated '
         'pkdgrav3 distribution; **unavailable** = not computed (NaN or -1); **extra** = FastPM-only column.', '']
    for title, cols in (('basic', BASIC + BASIC_X), ('extended', EXTENDED + EXTENDED_X),
                        ('vahc (potential columns at z <= 0.5 only)', VAHC + VPOT), ('tens (optional)', TENS)):
        L += ['## %s' % title, '', '| column | dtype | kind | unit | definition |', '|---|---|---|---|---|']
        for c in cols:
            k, u, d = DM[c]
            L.append('| `%s` | %s | %s | %s | %s |' % (c, np.dtype(dtype_of(c)).name, k, u, d.replace('|', '\\|')))
        L.append('')
    return '\n'.join(L)


# ---------------------------------------------------------------------------------------------- cosmology
def cosmic_time_yr(a, om, h):
    """flat LCDM age (yr), as consistent-trees Universe::Time (to_years = 1.39687707e10 * 0.7 / h)"""
    ol = 1.0 - om
    return (2.0 / (3.0 * np.sqrt(ol))) * np.arcsinh(np.sqrt(ol / om) * np.asarray(a, float)**1.5) \
        * 1.39687707e10 * 0.7 / h


def dyn_time_yr(a, om, h):
    """consistent-trees MassConversions::Dyn_time: 1 / sqrt(4/3 pi G Delta_vir rho_b), yr"""
    z = 1.0 / np.asarray(a, float) - 1
    omz = om * (1 + z)**3 / (om * (1 + z)**3 + 1 - om)
    x = omz - 1
    dvir = (18 * np.pi**2 + 82 * x - 39 * x * x) / (1 + x)
    bd = RHO_CRIT * om * (1 + z)**3
    return 1.0 / (np.sqrt(4.0 / 3 * np.pi * G_CTREES * dvir * bd) * h) * 9.77813106e11


# ---------------------------------------------------------------------------------------------- reading
A = None    # arguments
CAL = None  # calibration
HTI = None  # halo_table_io
HOST_RULE = 'otf'  # pid/upid: 'cal' (calibrated Mvir, Rvir) or 'otf' (halo_otf's in-run rule)


def path(s, ext):
    return os.path.join(A.otf, 'out_%d.%s' % (s, ext))


def header_info(fn):
    with open(fn, 'rb') as f:
        h = f.read(4096).decode('latin-1')
    out = {}
    for key, pat in (('a', r'a = ([0-9.eE+-]+)'), ('mpart', r'particle mass ([0-9.eE+-]+)'),
                     ('fof_b', r'FOF b = ([0-9.eE+-]+)'), ('nmin', r'>= (\d+) particles')):
        m = re.search(pat, h)
        if m:
            out[key] = float(m.group(1))
    return out


def read_aligned(fn, hid, names=None):
    """records of a value-added table, reordered to the rows hid (NaN rows where missing)"""
    r = HTI.read_records(fn)
    rid = np.asarray(r['haloID'], np.int64)
    if len(rid) == len(hid) and np.array_equal(rid, hid):
        return {n: np.asarray(r[n]) for n in (names or r.dtype.names)}
    pos = {v: i for i, v in enumerate(rid)}
    j = np.array([pos.get(v, -1) for v in hid])
    out = {}
    for n in (names or r.dtype.names):
        col = np.asarray(r[n])
        v = np.full(len(hid), -1 if col.dtype.kind == 'i' else np.nan, col.dtype)
        v[j >= 0] = col[j[j >= 0]]
        out[n] = v
    return out


def cal_snap(a):
    keys = sorted(CAL['outputs'], key=int)
    ca = np.array([CAL['outputs'][k]['a'] for k in keys])
    i = int(np.argmin(np.abs(ca - a)))
    return int(keys[i]), float(ca[i])


def prep(s):
    """phase 1 for one output: FastPM halos, painted c and calibrated mass, main links"""
    import pandas as pd
    import cpaint
    t0 = time.time()
    o = HTI.read_records(path(s, 'fofso'))
    info = header_info(path(s, 'fofso'))
    hid = np.asarray(o['haloID'], np.int64)
    n = len(hid)
    if not np.array_equal(hid & 0xffffffff, np.arange(n)) or np.any((hid >> 32) != s):
        raise RuntimeError('out_%d.fofso: haloID is not (snap << 32) | row' % s)
    env = ['b1'] + cpaint.VAHC_COLS
    if os.path.exists(path(s, 'vahc')):
        v = pd.DataFrame(read_aligned(path(s, 'vahc'), hid, ['haloID'] + env))
    else:
        v = pd.DataFrame({c: np.full(n, np.nan) for c in env})
    mf = np.asarray(o['Mvir'], float)
    cs, ca = cal_snap(info['a'])
    pid, upid = np.asarray(o['pid'], np.int64), np.asarray(o['upid'], np.int64)
    nsub_otf = int((pid >= 0).sum())
    if HOST_RULE == 'cal' and n:
        # Rockstar's rule with the calibrated Mvir (float32, as stored) and Rvir of the tables
        mc, rc = cpaint.cal_mass_radius(cpaint.model_for(CAL, cs), mf, np.asarray(o['Rvir'], float))
        xyz = np.stack([np.asarray(o[c], np.float64) for c in 'xyz'], 1)
        pr, ur = cpaint.host_parents(xyz, mc, rc, A.box, workers=A.workers)
        pid, upid = np.where(pr >= 0, hid[np.maximum(pr, 0)], -1), np.where(ur >= 0, hid[np.maximum(ur, 0)], -1)
    host = pid < 0
    if n:
        c, mu, model, mmap = cpaint.paint(CAL, cs, mf, v, hid, seed=A.seed, host=host)
    else:
        c = mu = mmap = np.zeros(0)
        model = np.zeros(0, np.int64)
    # the history and forest use the stored (float32) masses: FastPM masses are particle counts, so equal or exactly
    # proportional masses are common, and their ties must be decided as anyone recomputing from the tables would
    mcal = np.where(mf > 0, np.asarray(mmap, float), 0.0).astype(np.float32)
    out = dict(snap=s, n=n, a=info['a'], info=info, cal_snap=cs, cal_a=ca, M=mcal, Mf=mf.astype(np.float32),
               V=np.asarray(o['Vmax'], np.float32), pid=pid, upid=upid, c=np.asarray(c, np.float32),
               logc=np.asarray(mu, np.float32), model=np.asarray(model, np.int8), nsub_otf=nsub_otf,
               nsub=int((pid >= 0).sum()))
    lp = ld = np.zeros(0, np.int64)
    if os.path.exists(path(s, 'links')):
        L = HTI.read_records(path(s, 'links'))
        if len(L):
            m = np.asarray(L['is_main_desc']) == 1
            lp = np.asarray(L['prog_haloID'], np.int64)[m]
            ld = np.asarray(L['desc_haloID'], np.int64)[m]
    out['lprog'], out['ldesc'] = lp, ld
    out['t_prep'] = time.time() - t0
    return out


# ---------------------------------------------------------------------------------------------- trees
def _bf_order(DF, kof, root, K):
    """the order of np.lexsort((DF, -kof, DF[root])): by tree (the DF of its root), then by output, latest first, then
    by DF. DF is a permutation, so the order is total and any sort gives it: one argsort of a key made of DF[root], the
    output counted from the last and the DF offset in the tree, when the three fit in 63 bits; np.lexsort otherwise"""
    N = len(DF)
    if N == 0:
        return np.zeros(0, np.int64)
    dfr = DF[root]
    offs = DF - dfr
    bt, bk, bo = int(N - 1).bit_length(), int(K - 1).bit_length(), int(offs.max()).bit_length()
    if bt + bk + bo > 63:
        del offs
        return np.lexsort((DF, -kof.astype(np.int32), dfr))
    key = dfr.astype(np.int64)
    del dfr
    key <<= bk + bo
    key |= offs
    del offs
    kk = np.subtract(K - 1, kof, dtype=np.int64)
    kk <<= bo
    key |= kk
    del kk
    return np.argsort(key)


def build_trees(P, om, h, free=False, threads=5):
    """consistent-trees history and forest columns on the main links; P: per-output dicts in output order. free:
    delete each input (P's 'M', 'V', 'pid', 'lprog', 'ldesc') once it has been read, to lower the peak memory.

    Memory (the arithmetic is that of version 1.1, value for value): masses and Vmax are kept as the float32 values
    they are and cast to float64 wherever 1.1 computed with them; scale factors and times are looked up from the
    output index (ak[kof], tk[kof]) instead of kept per halo; Mpeak_Scale and scale_of_last_MM are kept as output
    indices (the scale factors of the outputs increase with the index, checked).
    threads: the four find_mass_years_ago walks and the half-mass walk of each output run side by side (numpy
    releases the GIL in them; none writes to a shared array, so the result does not depend on the threads)."""
    K = len(P)
    nk = np.array([p['n'] for p in P], np.int64)
    off = np.concatenate([[0], np.cumsum(nk)])
    N = int(off[-1])
    IT = np.int32 if N < 2**31 - 1 else np.int64      # halo indices (memory: ~1e9 halos at 2048^3)
    kof = np.repeat(np.arange(K, dtype=np.int16), nk)
    snaps = np.array([p['snap'] for p in P])
    k_of_snap = np.full(snaps.max() + 1, -1, np.int64)
    k_of_snap[snaps] = np.arange(K)
    ak = np.array([p['a'] for p in P])
    if K > 1 and not np.all(np.diff(ak) > 0):
        raise RuntimeError('the outputs are not in order of increasing scale factor')
    tk = cosmic_time_yr(ak, om, h)
    tdk = dyn_time_yr(ak, om, h)
    tzk = tk - cosmic_time_yr(1.0 / (0.5 + 1.0 / ak), om, h)        # time since z + 0.5
    f4, f8 = np.float32, np.float64

    def t_of(i):
        return tk[kof[i]]

    def gidx(hid):
        hid = np.asarray(hid, np.int64)
        sn = hid >> 32
        g = hid & 0xffffffff
        ok = (sn >= 0) & (sn < len(k_of_snap))
        kk = np.where(ok, k_of_snap[np.where(ok, sn, 0)], -1)
        ok &= kk >= 0
        ok &= g < np.where(ok, nk[np.maximum(kk, 0)], 0)
        return np.where(ok, off[np.maximum(kk, 0)] + g, -1).astype(IT)

    def cat(parts, dtype):
        return np.concatenate(parts).astype(dtype, copy=False) if N else np.zeros(0, dtype)

    # per output, then freed: masses (float32 values), Vmax, hosts, subhalos, parents
    M = cat([p['M'].astype(f4) for p in P], f4)
    V = cat([np.asarray(p['V'], f4) for p in P], f4)
    if free:
        for p in P:
            del p['M'], p['V']
    host = cat([p['pid'] < 0 for p in P], bool)
    sub = cat([p['upid'] > -1 for p in P], bool)
    pidg = cat([gidx(p['pid']) for p in P], IT)
    pid = cat([np.asarray(p['pid'], np.int64) for p in P], np.int64)
    if free:
        for p in P:
            del p['pid']

    desc = np.full(N, -1, IT)
    sib = []
    nbad = 0
    for k, p in enumerate(P):
        pg, dg = gidx(p['lprog']), gidx(p['ldesc'])
        if free:
            del p['lprog'], p['ldesc']
        ok = (pg >= 0) & (dg >= 0) & (dg >= off[k]) & (dg < off[k + 1]) & (pg < off[k])
        nbad += int((~ok).sum())
        pg, dg = pg[ok], dg[ok]
        # by descendant, most massive first, then by progenitor index (the order of np.lexsort((pg, -M[pg], dg))):
        # the progenitors in index order (they are distinct, checked here), then a stable sort on one key made of
        # the descendant's row and the order of -M (M holds float32 values >= 0, whose bits order as the values)
        o1 = np.arange(len(pg)) if np.all(pg[1:] > pg[:-1]) else np.argsort(pg)    # (links often sorted)
        ps1 = pg[o1]
        if len(ps1) > 1 and np.any(ps1[1:] == ps1[:-1]):
            raise RuntimeError('output %d: a progenitor with two main descendants' % p['snap'])
        desc[pg] = dg
        m1 = M[ps1]
        if np.all(m1 >= 0):
            mb = (m1 + f4(0)).view(np.uint32).astype(np.uint64)          # (+0: no -0)
            key = ((dg[o1] - off[k]).astype(np.uint64) << np.uint64(32)) | (np.uint64(0xffffffff) - mb)
            o = o1[np.argsort(key, kind='stable')]
            del mb, key
        else:
            o = np.lexsort((pg, -M[pg], dg))
        del o1, ps1, m1
        ps, ds = pg[o], dg[o]
        first = np.r_[True, ds[1:] != ds[:-1]] if len(ds) else np.zeros(0, bool)
        sib.append((ps, ds, first))
    prog = np.full(N, -1, IT)
    nprog = np.zeros(N, np.int32)
    for k, (ps, ds, first) in enumerate(sib):
        prog[ds[first]] = ps[first]
        nprog[off[k]:off[k + 1]] += np.bincount(ds - off[k], minlength=nk[k]).astype(np.int32)

    # ---- forward: calc_mass_vmax_acc, calc_halfmass, calc_accretion_rates (halo_trees_to_catalog.pl), last_mm
    size = np.ones(N, IT)
    mpeak = M.copy()                                  # float32 values; float64 wherever they enter arithmetic
    mpk = kof.copy()                                  # Mpeak_Scale = ak[mpk]
    vpeak, vmpeak, vacc, macc = V.copy(), V.copy(), V.copy(), M.copy()
    acc_scale, first_acc = ak.astype(f4)[kof], np.arange(N, dtype=IT)
    rec, prevrec, halfmass = np.arange(N, dtype=IT), np.full(N, -1, IT), ak.astype(f4)[kof]
    lmk = np.full(N, -1, np.int16)                    # scale_of_last_MM = ak[lmk] (0 for -1)
    gd, g2d, g100, gmp = (np.arange(N, dtype=IT) for _ in range(4))
    acc_inst = np.empty(N, f4)
    with np.errstate(divide='ignore', invalid='ignore'):
        for k in range(K):                            # leaves: Mvir / Tdyn for every rate
            acc_inst[off[k]:off[k + 1]] = M[off[k]:off[k + 1]].astype(f8) / tdk[k]
    acc_100, acc_dyn, acc_2dyn, acc_mpeak = (acc_inst.copy() for _ in range(4))
    dlv_inst, dlv_dyn, lvmax = np.zeros(N, f4), np.zeros(N, f4), np.zeros(N, f4)
    ratio = MAJOR_MERGER / (1.0 + MAJOR_MERGER)

    def find(gs, T, tnow, hh, interp=True):
        """find_mass_years_ago: main-branch halo at or before tnow - T (the leaf if none) and the mass there,
        linear in time toward its descendant (extrapolated beyond the leaf, as consistent-trees)"""
        g = gs.copy()
        # each walk on the rows still moving only: a row that does not move keeps its g, so it never moves again
        ia = np.arange(len(g))
        while len(ia):
            gi = g[ia]
            d = desc[gi]
            mv = (d >= 0) & ((tnow[ia] - t_of(gi)) > T)
            ia = ia[mv]
            g[ia] = d[mv]
        ia = np.arange(len(g))
        while len(ia):
            gi = g[ia]
            q = prog[gi]
            mv = (q >= 0) & ((tnow[ia] - t_of(gi)) < T)
            ia = ia[mv]
            g[ia] = q[mv]
        if not interp:
            return g, None
        g2 = np.where(desc[g] >= 0, desc[g], hh)
        mg = M[g].astype(f8)
        m = mg.copy()
        tg = t_of(g)
        dm, dt = M[g2].astype(f8) - mg, t_of(g2) - tg
        u = (dm != 0) & (dt != 0)
        m[u] += dm[u] * ((tnow[u] - tg[u]) - T) / dt[u]
        return g, m

    def halfwalk(hh):
        """Halfmass_Scale: walk back the records (strict running maxima) while still >= Mpeak / 2"""
        half = 0.5 * mpeak[hh].astype(f8)
        r = rec[hh].copy()
        ia = np.arange(len(hh))                      # the rows that moved at the last step
        while len(ia):
            pr = prevrec[r[ia]]
            mv = pr >= 0
            ia, pr = ia[mv], pr[mv]
            mv = M[pr] >= half[ia]
            ia = ia[mv]
            r[ia] = pr[mv]
        return np.where(prevrec[r] >= 0, prevrec[r], r)

    pool = None
    if threads > 1:
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(threads)
    for k in range(K):
        ps, ds, first = sib[k]
        size[off[k]:off[k + 1]] += np.bincount(ds - off[k], weights=size[ps], minlength=nk[k]).astype(IT)
        h = np.arange(off[k], off[k + 1])
        p = prog[h]
        w = p >= 0
        hh, pp = h[w], p[w]
        if len(hh):
            s_ = sub[hh]
            hs, pss = hh[s_], pp[s_]
            vacc[hs], macc[hs], acc_scale[hs], first_acc[hs] = vacc[pss], macc[pss], acc_scale[pss], first_acc[pss]
            hc, pc = hh[~s_], pp[~s_]
            hpf = first_acc[pc]
            keep = (hpf != pc) & (mpeak[hpf].astype(f8) * 2.0 > M[hc])
            first_acc[hc[keep]] = hpf[keep]
            vpeak[hh] = np.maximum(V[hh], vpeak[pp])
            newpk = M[hh] > mpeak[pp]
            nh, npp = hh[~newpk], pp[~newpk]
            mpeak[nh], mpk[nh], vmpeak[nh] = mpeak[npp], mpk[npp], vmpeak[npp]
            rec[nh] = rec[npp]
            prevrec[hh[newpk]] = rec[pp[newpk]]
            # Halfmass_Scale (halfwalk) and the accretion rates' walks (find), side by side
            tnow, td = np.full(len(hh), tk[k]), tdk[k]
            jobs = [(halfwalk, (hh,)), (find, (gd[pp], td, tnow, hh)), (find, (g2d[pp], 2 * td, tnow, hh)),
                    (find, (g100[pp], 1e8, tnow, hh)), (find, (gmp[pp], tzk[k], tnow, hh, False))]
            if pool is None or len(hh) < 20000:
                res = [fn(*args) for fn, args in jobs]
            else:
                res = [f.result() for f in [pool.submit(fn, *args) for fn, args in jobs]]
            hm, (gd_, m1), (g2_, m2), (g1_, m3), (gm_, _) = res
            halfmass[hh] = ak[kof[hm]]
            gd[hh], g2d[hh], g100[hh], gmp[hh] = gd_, g2_, g1_, gm_
            Mh, tp = M[hh].astype(f8), t_of(pp)
            with np.errstate(divide='ignore', invalid='ignore'):
                acc_dyn[hh] = (Mh - m1) / td
                acc_2dyn[hh] = (Mh - m2) / (2 * td)
                acc_100[hh] = (Mh - m3) / 1e8
                acc_inst[hh] = (Mh - M[pp].astype(f8)) / (tnow - tp)
                acc_mpeak[hh] = (mpeak[hh].astype(f8) - mpeak[gm_].astype(f8)) / (tnow - t_of(gm_))
                vv, vp, vd = V[hh].astype(f8), V[pp].astype(f8), V[gd_].astype(f8)
                ok = (vv > 0) & (vp > 0)
                dli = np.zeros(len(hh))
                dli[ok] = np.log10(vv[ok] / vp[ok]) / (tnow[ok] - tp[ok])
                dlv_inst[hh] = dli
                okd = (vv > 0) & (vd > 0)
                dld = dli.copy()
                dld[okd] = np.log10(vv[okd] / vd[okd]) / td
                dlv_dyn[hh] = dld
                hv = np.where(mpk[hh] < kof[gd_], vmpeak[hh], vd)     # Mpeak_Scale < scale of gd_
                okh = (hv > 0) & (vv > 0)
                lv = np.zeros(len(hh))
                lv[okh] = np.log10(vv[okh] / hv[okh])
                lvmax[hh] = lv
        # scale_of_last_MM (find_parents_and_cleanup.c): tag_children_of_centrals, then detect_major_mergers
        if len(ps):
            nm = ~first & host[ps] & (M[ps] > M[ds].astype(f8) * ratio)
            if nm.any():                             # np.maximum.at per descendant (ds is sorted)
                dn, vn = ds[nm], kof[ps[nm]]
                st = np.flatnonzero(np.r_[True, dn[1:] != dn[:-1]])
                u = dn[st]
                lmk[u] = np.maximum(lmk[u], np.maximum.reduceat(vn, st))
            dm_, pm_ = ds[first], ps[first]
            lmk[dm_] = np.maximum(lmk[dm_], lmk[pm_])
        z0 = h[lmk[h] < 0]
        lmk[z0] = k
        par = pidg[h]
        pc = prog[h]
        cprog = np.zeros(len(h), bool)
        cprog[pc >= 0] = host[pc[pc >= 0]]
        mm = (par >= 0) & cprog
        mm[mm] = M[h[mm]] > M[par[mm]].astype(f8) * ratio
        lmk[par[mm]] = k

    if pool is not None:
        pool.shutdown()
    # ---- backward: tree roots, future mergers (calc_future_merger_info)
    del rec, prevrec, gd, g2d, g100, gmp, host, sub, pidg
    root = np.arange(N, dtype=IT)
    ttm = np.full(N, -1.0)
    fm = np.arange(N, dtype=IT)
    for k in range(K - 1, -1, -1):
        h = np.arange(off[k], off[k + 1])
        d = desc[h]
        w = d >= 0
        hw, dw = h[w], d[w]
        root[hw] = root[dw]
        ism = prog[dw] == hw
        a1, d1 = hw[~ism], dw[~ism]
        ttm[a1] = 0.5 * (t_of(d1) - t_of(a1))
        fm[a1] = prog[d1]
        a2, d2 = hw[ism], dw[ism]
        tt = ttm[d2]
        ttm[a2] = np.where(tt > -1, tt + (t_of(d2) - t_of(a2)), -1.0)
        f = fm[d2]
        fm[a2] = np.where(f >= 0, prog[np.maximum(f, 0)], -1)
    ttm = np.where(ttm > -1, ttm / 1e9, -1.0).astype(f4)

    # ---- depth-first forest IDs
    roots = np.flatnonzero(desc < 0)
    o = np.lexsort((roots, -M[roots], -kof[roots]))
    rs_ = roots[o]
    del roots, o
    DF = np.full(N, -1, IT)
    DF[rs_] = np.cumsum(size[rs_]) - size[rs_]
    offp = np.zeros(N, IT)
    for ps, ds, first in sib:
        if not len(ps):
            continue
        sz = size[ps]
        cs = np.cumsum(sz) - sz
        gid = np.cumsum(first) - 1
        offp[ps] = 1 + cs - cs[np.flatnonzero(first)][gid]
    for k in range(K - 1, -1, -1):
        h = np.arange(off[k], off[k + 1])
        w = desc[h] >= 0
        DF[h[w]] = DF[desc[h[w]]] + offp[h[w]]
    del offp
    lastprog = DF + size - 1
    del size
    mainleaf = DF.copy()
    for k in range(K):
        h = np.arange(off[k], off[k + 1])
        w = prog[h] >= 0
        mainleaf[h[w]] = mainleaf[prog[h[w]]]
    nextcop = np.full(N, -1, IT)
    for ps, ds, first in sib:
        if len(ps) > 1:
            hn = np.flatnonzero(~first[1:])          # i such that ps[i + 1] has the same descendant
            nextcop[ps[hn]] = DF[ps[hn + 1]]
    del sib
    if N:
        # a permutation of 0..N-1: N values in [0, N) that fill every slot
        seen = np.zeros(N, bool)
        seen[DF] = True
        assert DF.min() >= 0 and DF.max() < N and seen.all(), 'depth-first IDs are not a permutation'
        del seen
    BF = np.empty(N, IT)
    BF[_bf_order(DF, kof, root, K)] = np.arange(N, dtype=IT)
    # stored: float32 where the Parquet column is float32
    mpeak_scale = ak.astype(f4)[mpk]
    del mpk
    T = dict(off=off, kof=kof, ak=ak, snap_of_k=snaps.astype(np.int64), N=N, pid=pid, desc=desc, prog=prog,
             nprog=nprog, M=M, V=V, mpeak=mpeak, mpeak_scale=mpeak_scale, vpeak=vpeak, vmpeak=vmpeak, macc=macc,
             vacc=vacc, acc_scale=acc_scale, first_acc=first_acc, halfmass=halfmass, last_mm_k=lmk,
             acc_inst=acc_inst, acc_100=acc_100, acc_dyn=acc_dyn, acc_2dyn=acc_2dyn, acc_mpeak=acc_mpeak,
             dlv_inst=dlv_inst, dlv_dyn=dlv_dyn, lvmax=lvmax, root=root, ttm_gyr=ttm, fm=fm, DF=DF,
             lastprog=lastprog, mainleaf=mainleaf, nextcop=nextcop, BF=BF, nbad_links=nbad)
    return T


def last_mm_of(T, sl):
    """scale_of_last_MM (float64) of a slice of the halos"""
    lk = T['last_mm_k'][sl]
    return np.where(lk >= 0, T['ak'][np.maximum(lk, 0)], 0.0)


def scale_of(T, g):
    """scale factor of global halo indices"""
    return T['ak'][T['kof'][np.asarray(g)]]


# ---------------------------------------------------------------------------------------------- writing
P_ALL = None
TREE = None


def write_parquet(fn, cols, names, meta, split):
    import pyarrow as pa
    import pyarrow.parquet as pq
    arrays = [pa.array(np.ascontiguousarray(cols[n], dtype=dtype_of(n))) for n in names]
    schema = pa.schema([pa.field(n, x.type) for n, x in zip(names, arrays)]).with_metadata(meta)
    table = pa.Table.from_arrays(arrays, schema=schema)
    rowbytes = sum(np.dtype(dtype_of(n)).itemsize for n in names)
    kw = dict(compression='zstd', compression_level=3, write_statistics=True)
    if split:
        floats = [n for n in names if np.dtype(dtype_of(n)).kind == 'f']
        kw.update(use_dictionary=[n for n in names if n not in floats], use_byte_stream_split=floats)
    tmp = fn + '.part'
    pq.write_table(table, tmp, row_group_size=max(1, min(1 << 20, (256 << 20) // rowbytes)), **kw)
    os.replace(tmp, fn)
    return os.path.getsize(fn)


def paint_mdelta(p, o, hid, vahc, pid, mstore):
    """the painted SO masses of one output, (N, 4) float32 in the order MDP, or None without the calibration's mdelta
    model: mdpaint.paint_all on the inputs of prep's cpaint.paint (FastPM's Mvir, the environment, the host flags of
    the host rule, the halo IDs, the seed), so with prep's normal scores of c (the painted c is checked against
    prep's), scaling the stored calibrated Mvir. Done here and not in prep, so that the main process does not hold
    them (16 B per halo, ~27 GB at 2048^3) through the tree step"""
    import pandas as pd
    import cpaint
    n, cs = len(hid), p['cal_snap']
    if not n or 'mdelta' not in cpaint.model_for(CAL, cs):
        return None
    import mdpaint
    env = ['b1'] + cpaint.VAHC_COLS
    if vahc:
        v = pd.DataFrame({c: vahc[c] for c in ['haloID'] + env})       # prep's frame: read_aligned of the same file
    else:
        v = pd.DataFrame({c: np.full(n, np.nan) for c in env})
    c, mu, model, mmap, Y = mdpaint.paint_all(CAL, cs, np.asarray(o['Mvir'], float), v, hid, seed=A.seed,
                                              host=pid < 0, want_ratios=True)
    if not np.array_equal(np.asarray(c, np.float32), p['c'], equal_nan=True):
        raise RuntimeError('out_%d: the concentrations painted with the SO masses are not those of prep' % p['snap'])
    return mdpaint.masses(mstore, Y).astype(np.float32)


def emit(k):
    """phase 3 for one output: the Parquet tables"""
    t0 = time.time()
    p, T = P_ALL[k], TREE
    s, n = p['snap'], p['n']
    sl = slice(T['off'][k], T['off'][k + 1])
    o = HTI.read_records(path(s, 'fofso'))
    names = o.dtype.names
    hid = (np.int64(s) << 32) | np.arange(n, dtype=np.int64)

    def idof(gi):
        """haloID of global halo indices (-1 for -1)"""
        gi = np.asarray(gi, np.int64)
        out = np.full(len(gi), -1, np.int64)
        w = gi >= 0
        kk = T['kof'][gi[w]]
        out[w] = (T['snap_of_k'][kk] << 32) | (gi[w] - T['off'][kk])
        return out

    def col(name, fill=np.nan):
        return np.asarray(o[name]) if name in names else np.full(n, fill)

    nanf = np.full(n, np.nan)
    a = p['a']
    mf, M = p['Mf'].astype(np.float64), T['M'][sl].astype(np.float64)
    rvf = col('Rvir').astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        rv = np.where(mf > 0, rvf * np.cbrt(M / mf), 0.0)
        rs = np.where((rv > 0) & (p['c'] > 0), rv / p['c'], np.nan)
        J = np.sqrt(col('Jx')**2 + col('Jy')**2 + col('Jz')**2).astype(float)
        lam_b = J / (mf * np.sqrt(2 * G_ROCKSTAR * mf * rvf * a / 1e3))
    lam_b[~(mf > 0)] = np.nan
    b1 = nanf
    vahc = {}
    if os.path.exists(path(s, 'vahc')):
        vahc = read_aligned(path(s, 'vahc'), hid)
        b1 = vahc.get('b1', nanf)
    gi = np.arange(sl.start, sl.stop)
    desc = T['desc'][sl]
    pid = T['pid'][sl]
    t1 = time.time()
    mdp = paint_mdelta(p, o, hid, vahc, pid, T['M'][sl])
    t_md = time.time() - t1
    w = desc >= 0
    dpid = np.where(w, T['pid'][np.maximum(desc, 0)], -1)
    mmp = np.where(desc >= 0, (T['prog'][np.maximum(desc, 0)] == gi).astype(np.int64), 1)
    C = {
        'id': hid, 'pid': pid, 'Mvir': M, 'Rvir': rv, 'rs': rs, 'vrms': nanf, 'vrms_fastpm': col('vrms'),
        'x': col('x'), 'y': col('y'), 'z': col('z'), 'vx': col('vx'), 'vy': col('vy'), 'vz': col('vz'),
        'Mvir_all': nanf,
        'T/|U|': nanf, 'Mpeak': T['mpeak'][sl], 'Vpeak': nanf, 'Vpeak_fastpm': T['vpeak'][sl], 'b1': b1,
        'Mvir_fastpm': mf, 'Rvir_fastpm': rvf, 'rs_fastpm': col('rs'),
        'scale': np.full(n, a), 'desc_scale': np.where(w, scale_of(T, np.maximum(desc, 0)), 0.0),
        'desc_id': idof(desc), 'num_prog': T['nprog'][sl], 'upid': p['upid'], 'desc_pid': dpid,
        'phantom': np.zeros(n, np.int64), 'sam_Mvir': M, 'mmp?': mmp, 'scale_of_last_MM': last_mm_of(T, sl),
        'vmax': nanf, 'vmax_fastpm': T['V'][sl], 'Jx_fastpm': col('Jx'), 'Jy_fastpm': col('Jy'), 'Jz_fastpm': col('Jz'),
        'Spin': nanf,
        'Breadth_first_ID': T['BF'][sl], 'Depth_first_ID': T['DF'][sl], 'Tree_root_ID': idof(T['root'][sl]),
        'Orig_halo_ID': hid & 0xffffffff, 'Snap_idx': np.full(n, s, np.int64),
        'Next_coprogenitor_depthfirst_ID': T['nextcop'][sl], 'Last_progenitor_depthfirst_ID': T['lastprog'][sl],
        'Last_mainleaf_depthfirst_ID': T['mainleaf'][sl], 'Tidal_Force': nanf, 'Tidal_ID': np.full(n, -1, np.int64),
        'Rs_Klypin': nanf, 'Xoff_fastpm': col('Xoff'), 'Voff_fastpm': col('Voff'), 'Spin_Bullock_fastpm': lam_b,
        'M_pe_Behroozi': nanf, 'M_pe_Diemer': nanf, 'Halfmass_Radius_fastpm': col('Halfmass_Radius'),
        'Macc': T['macc'][sl], 'Vacc_fastpm': T['vacc'][sl], 'Halfmass_Scale': T['halfmass'][sl],
        'Acc_Rate_Inst': T['acc_inst'][sl], 'Acc_Rate_100Myr': T['acc_100'][sl], 'Acc_Rate_1*Tdyn': T['acc_dyn'][sl],
        'Acc_Rate_2*Tdyn': T['acc_2dyn'][sl], 'Acc_Rate_Mpeak': T['acc_mpeak'][sl],
        'Acc_Log_Vmax_Inst_fastpm': T['dlv_inst'][sl], 'Acc_Log_Vmax_1*Tdyn_fastpm': T['dlv_dyn'][sl],
        'Mpeak_Scale': T['mpeak_scale'][sl], 'Acc_Scale': T['acc_scale'][sl],
        'First_Acc_Scale': scale_of(T, T['first_acc'][sl]), 'First_Acc_Mvir': T['M'][T['first_acc'][sl]],
        'First_Acc_Vmax_fastpm': T['V'][T['first_acc'][sl]], 'Vmax\\@Mpeak_fastpm': T['vmpeak'][sl],
        'Tidal_Force_Tdyn': nanf,
        'Log__fastpm': T['lvmax'][sl], 'Time_to_future_merger': T['ttm_gyr'][sl],
        'Future_merger_MMP_ID': idof(T['fm'][sl]), 'Spin_at_Mpeak_Scale': nanf,
        'Nfof': col('Nfof', -1), 'Mfof': col('Mfof'), 'x_cm': col('x_cm'),
        'y_cm': col('y_cm'), 'z_cm': col('z_cm'), 'vx_fof': col('vx_fof'), 'vy_fof': col('vy_fof'),
        'vz_fof': col('vz_fof'), 'phi_min': col('phi_min'), 'flags_fastpm': col('flags', -1),
        'logc_paint': p['logc'], 'paint_model': p['model'], 'haloID': hid,
    }
    for c in ('b_to_a', 'c_to_a', 'A[x]', 'A[y]', 'A[z]', 'b_to_a_500c', 'c_to_a_500c', 'A[x]_500c', 'A[y]_500c',
              'A[z]_500c'):
        C[c] = nanf
    for c in RAW_EXT:                    # 1.2: NaN in the production columns, FastPM's own in <name>_fastpm
        C[c] = nanf
    for i, c in enumerate(MDP):
        C[c] = mdp[:, i] if mdp is not None else nanf
        C[c + '_fastpm'] = col(c)
    for c in RAW_EXTRA:
        C[c + '_fastpm'] = col(c)
    run = {'code': 'FastPM (halo_otf)', 'box_mpch': A.box, 'n_particles_side': A.npart,
           'particle_mass_msunh': p['info'].get('mpart'), 'Omega_m': A.om, 'h': A.hubble, 'snap': s, 'scale': a,
           'redshift': 1 / a - 1, 'fof_b': p['info'].get('fof_b'), 'fof_nmin': p['info'].get('nmin'),
           'calibration': {'file': os.path.basename(A.cal), 'label': CAL.get('label', ''), 'output': p['cal_snap'],
                           'output_a': p['cal_a'], 'map': CAL.get('map', ''), 'seed': A.seed,
                           'mdelta': CAL.get('mdelta', {}).get('version') if mdp is not None else None},
           'host_rule': HOST_RULE, 'subhalos': p['nsub'], 'subhalos_in_run_rule': p['nsub_otf'],
           'halo_dir': os.path.abspath(A.otf), 'converter': VERSION}
    stats = {'snap': s, 'rows': n, 'host_rule': HOST_RULE, 'subhalos': p['nsub'], 'subhalos_in_run_rule': p['nsub_otf']}
    tabs = [t for t in A.tables.split(',') if t]
    for t in tabs:
        src = ['out_%d.fofso' % s, 'out_%d.links' % s]
        if t == 'basic':
            names_t, split = BASIC + BASIC_X, False
            src.append('out_%d.vahc' % s)
        elif t == 'extended':
            names_t, split = EXTENDED + EXTENDED_X, False
        elif t == 'vahc':
            if not vahc:
                continue
            for c in VAHC:
                C[c] = vahc.get(c, nanf) if c != 'haloID' else hid
            names_t, split = list(VAHC), True
            src = ['out_%d.vahc' % s]
            if os.path.exists(path(s, 'vpot')):
                vp = read_aligned(path(s, 'vpot'), hid)
                for c in VPOT:
                    C[c] = vp.get(c, nanf if not c.startswith('Np_') else np.full(n, -1))
                names_t = names_t + VPOT
                src.append('out_%d.vpot' % s)
        elif t == 'tens':
            if not os.path.exists(path(s, 'tens')):
                continue
            tt = read_aligned(path(s, 'tens'), hid)
            for c in TENS[1:]:
                C[c] = tt.get(c, nanf)
            names_t, split = list(TENS), True
            src = ['out_%d.tens' % s]
        else:
            raise ValueError('unknown table ' + t)
        meta = {'converter': VERSION, 'source': ','.join(src), 'fastpm_run': json.dumps(run),
                'data_model': json.dumps({c: dict(zip(('kind', 'unit', 'definition'), DM[c])) for c in names_t})}
        fn = os.path.join(A.out, 'out_%d_%s.parquet' % (s, t))
        stats[t + '_bytes'] = write_parquet(fn, C, names_t, meta, split)
    stats['seconds'] = round(time.time() - t0, 2)
    if mdp is not None:
        stats['seconds_mdelta'] = round(t_md, 2)
    return stats


# ---------------------------------------------------------------------------------------------- main
def mem_gb():
    """this process's resident memory and its peak (GB; Linux /proc, NaN elsewhere)"""
    r = {}
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith(('VmRSS:', 'VmHWM:')):
                    r[line[:5]] = int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 'memory %.1f GB (peak %.1f GB)' % (r.get('VmRSS', np.nan), r.get('VmHWM', np.nan))


def pmap(fn, items):
    """map over a fork pool (workers share the parent's arrays); serial for --nproc 1 (use it on macOS, where
    forking after numpy / pyarrow are loaded can deadlock)"""
    items = list(items)
    if A.nproc <= 1 or len(items) <= 1:
        return [fn(i) for i in items]
    with get_context('fork').Pool(A.nproc) as pool:
        return pool.map(fn, items, chunksize=1)


def main():
    global A, CAL, HTI, P_ALL, TREE, HOST_RULE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--otf', help='halo_otf directory (out_<snap>.fofso, .links, .vahc, .vpot, .tens)')
    ap.add_argument('--out', help='output directory of the Parquet tables')
    ap.add_argument('--pp', help='sahyadri post-process directory (halo_table_io)')
    ap.add_argument('--cal', help='cpaint calibration (mass map and concentration model)')
    ap.add_argument('--box', type=float)
    ap.add_argument('--npart', type=int, help='particles per side')
    ap.add_argument('--om', type=float, default=0.3137721)
    ap.add_argument('--hubble', type=float, default=0.6736)
    ap.add_argument('--tables', default='basic,extended,vahc', help='any of basic,extended,vahc,tens')
    ap.add_argument('--seed', type=int, default=12345, help='seed of the painted concentrations')
    ap.add_argument('--nproc', type=int, default=1 if sys.platform == 'darwin' else 8,
                    help='worker processes (fork; default 8, 1 on macOS)')
    ap.add_argument('--snaps', default='all', help="'all' (the forest needs every output) or a list for tests")
    ap.add_argument('--data-model-md', help='write the data model (markdown) to this file and exit')
    ap.add_argument('--host-rule', choices=['cal', 'otf'],
                    help="pid/upid: 'cal' = Rockstar's rule with the calibrated Mvir, Rvir; 'otf' = halo_otf's in-run "
                         "rule; default: the calibration's host_rule ('otf' if it has none)")
    ap.add_argument('--workers', type=int, default=8, help='threads of the host-rule tree queries')
    A = ap.parse_args()
    if A.data_model_md:
        with open(A.data_model_md, 'w') as f:
            f.write(data_model_markdown() + '\n')
        return
    for k in ('otf', 'out', 'pp', 'cal', 'box', 'npart'):
        if getattr(A, k) is None:
            ap.error('--%s is required' % k)
    sys.path.insert(0, A.pp)
    import halo_table_io
    HTI = halo_table_io
    import cpaint
    CAL = cpaint.load(A.cal)
    HOST_RULE = A.host_rule or CAL.get('host_rule', 'otf')
    print('host rule:', HOST_RULE, '(calibration: %s)' % CAL.get('host_rule', 'none'), flush=True)
    os.makedirs(A.out, exist_ok=True)
    snaps = sorted(int(re.search(r'out_(\d+)\.fofso$', f).group(1)) for f in glob.glob(os.path.join(A.otf, 'out_*.fofso')))
    if A.snaps != 'all':
        want = {int(v) for v in A.snaps.split(',')}
        snaps = [s for s in snaps if s in want]
    t0 = time.time()
    P_ALL = pmap(prep, snaps)
    t1 = time.time()
    da = max(abs(p['a'] - p['cal_a']) for p in P_ALL)
    print('read and painted %d outputs, %d halos, in %.1f s (largest |a - a_calibration| %.2g); %s'
          % (len(P_ALL), sum(p['n'] for p in P_ALL), t1 - t0, da, mem_gb()), flush=True)
    TREE = build_trees(P_ALL, A.om, A.hubble, free=True)      # (frees P_ALL's M, V, pid, lprog, ldesc)
    t2 = time.time()
    print('trees: %d roots, %d links dropped (halo not in the catalogue), %.1f s; %s'
          % (int((TREE['desc'] < 0).sum()), TREE['nbad_links'], t2 - t1, mem_gb()), flush=True)
    log = sorted(pmap(emit, range(len(P_ALL))), key=lambda r: r['snap'])
    with open(os.path.join(A.out, 'otf_to_parquet.jsonl'), 'a') as f:
        for r in log:
            f.write(json.dumps(r) + '\n')
    tot = sum(v for r in log for k, v in r.items() if k.endswith('_bytes'))
    print('wrote %d outputs (%s), %.2f GB, in %.1f s; total %.1f s; %s'
          % (len(log), A.tables, tot / 1e9, time.time() - t2, time.time() - t0, mem_gb()), flush=True)


if __name__ == '__main__':
    main()
