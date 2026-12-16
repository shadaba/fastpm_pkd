#!/usr/bin/env python3
"""Lua tables for FastPM halo_otf: the constants of sahyadri addvalue.AddValue / correlations.PowerSpectrum
for a given value-added grid, box, particle number and Omega_m.

Usage: SAHYADRI_LIBDIR=<dir with cic_update.so> python3 otf_tables.py <post-process dir> G L N Om > tables.lua

The k bins come from PowerSpectrum(grid=G, Lbox=L) itself (defaults as in AddValue); RGtab, mmin as in
AddValue.__init__ and HaloReader.calc_Npmin_default (constants of readers.py, checked below).
"""
import sys
import numpy as np

pp, G, L, N, Om = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
sys.path.insert(0, pp)
from correlations import PowerSpectrum  # noqa: E402

src = open(pp.rstrip('/') + '/readers.py').read()
assert 'self.NENCL_2R200B = 0.2' in src and 'self.MHALO_MAX = 3e15' in src, 'readers.py constants changed'
av = open(pp.rstrip('/') + '/addvalue.py').read()
for s in ('self.N_RG = 30', 'self.OM_DEF = 0.276', 'self.M_NORM = 6.4173e13', 'self.RG_2R200b_NORM = 0.894',
          'self.kmax = kmax', "kmax=0.1"):
    assert s in av, 'addvalue.py changed: ' + s
NENCL_2R200B, MHALO_MAX, N_RG, OM_DEF, M_NORM, RGN = 0.2, 3e15, 30, 0.276, 6.4173e13, 0.894
RHO_CRIT = 2.77519737e11

ps = PowerSpectrum(grid=G, Lbox=L, verbose=False)
RGmin = 0.325 * (L / 300.0) * (NENCL_2R200B / 8.0)**(1 / 3.) * (512.0 / G)
RGmax = 5 * RGN * ((MHALO_MAX / M_NORM) * (OM_DEF / Om))**(1 / 3.)
RGtab = np.logspace(np.log10(RGmin), np.log10(RGmax), N_RG)
mpart = Om * RHO_CRIT * L**3 / float(N)**3
Npmin = 200 * NENCL_2R200B * (float(N)**3 / 1024**3.) * (512. / G)**3


def arr(a):
    return '{' + ', '.join(repr(float(x)) for x in a) + '}'


print('-- halo_otf tables: G = %d, L = %g, N = %d, Om = %g (otf_tables.py)' % (G, L, N, Om))
print('halo_otf_pp_grid = %d' % G)
print('halo_otf_rgtab = ' + arr(RGtab))
print('halo_otf_rg_norm = %r' % RGN)
print('halo_otf_m_norm = %r' % M_NORM)
print('halo_otf_om_def = %r' % OM_DEF)
print('halo_otf_mmin = %r  -- mpart %r x Npmin %r' % (mpart * Npmin, mpart, Npmin))
print('halo_otf_k2edges = ' + arr(ps.k2_compare))
print('halo_otf_ktab = ' + arr(ps.ktab))
print('halo_otf_isize = ' + arr(ps.I_SIZE))
print('halo_otf_kmax_b1 = 0.1')
print('halo_otf_tiny = %r' % ps.TINY)
