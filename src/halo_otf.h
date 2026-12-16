#ifndef _FASTPM_HALO_OTF_H_
#define _FASTPM_HALO_OTF_H_
/*
 * Halo catalogues computed while the simulation runs (no particle output needed), at every output:
 *   out_<snap>.fofso  FOF groups (b = halo_otf_ll) with spherical-overdensity properties around the
 *                     potential minimum (M200b, Mvir, M200c, M500c, radii, Vmax, rs) and the main progenitor
 *                     at the previous output, found by shared particles
 *   out_<snap>.links  every (progenitor, descendant, shared particles) pair between this and the previous output
 *   out_<snap>.vahc, .tens, .vpot   the sahyadri value-added tables of vahc_fast.py (same columns, grids,
 *                     smoothing scales and binary format), from the density and the PM potential
 * All files are halo_table_io binary tables. Positions in the pkdgrav3 frame (FastPM + 0.5 L / N).
 */
#include <stdint.h>
#include <fastpm/libfastpm.h>

typedef struct {
    double ll;              /* FOF linking length in mean particle separations */
    int nmin;               /* minimum FOF group size */
    int kdtree_thresh;
    const char * prefix;    /* directory of the out_<snap>.* files */
    int nc;
    double boxsize;
    double Om;              /* Omega_m (flat LCDM background for the SO thresholds) */
    int pp_grid;            /* grid of the value-added fields (sahyadri PP_GRID) */
    double pot_maxz;        /* .vpot only for z <= this (pkdgrav3 dCompPotMaxRedshift) */
    int vahc;               /* 0: skip .vahc/.tens/.vpot */
    /* tables of addvalue.AddValue for (pp_grid, boxsize), written by tools/otf_tables.py */
    int n_rg;  double * rgtab;          /* smoothing radii (Mpc/h) used for the n x R200b scales */
    double rg_norm, m_norm, om_def;     /* RG_2R200b_NORM, M_NORM, OM_DEF */
    double mmin;                        /* Msun/h: value-added quantities only for m200b > mmin */
    int nbin; double * k2edges; double * ktab; double * isize; /* PowerSpectrum bins (k2_compare in grid units) */
    double kmax_b1;
    double tiny;
    double coarse_c;          /* > 0: a scale R uses a grid of >= coarse_c L / R cells (tricubic readout); 0: all on pp_grid */
} HaloOTFParams;

typedef struct {
    int have_prev;
    int prev_snap;
    int64_t * prev_offs;    /* NTask + 1: global halo index range owned by each rank at the previous output */
} HaloOTFState;

void
halo_otf_run(HaloOTFParams * P, HaloOTFState * S, FastPMSolver * fastpm, FastPMStore * p, int snap, double aout);

#endif
