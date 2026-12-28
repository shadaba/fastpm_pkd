#ifndef _FASTPM_HALO_OTF_H_
#define _FASTPM_HALO_OTF_H_
/*
 * Halo catalogues computed while the simulation runs (no particle output needed), at every output:
 *   out_<snap>.fofso  FOF groups (b = halo_otf_ll) with spherical-overdensity properties around the
 *                     shrinking-sphere centre (M200b, Mvir, M200c, M500c, M2500c, radii, Vmax, rs) and the main
 *                     progenitor at the previous output, found by shared particles; within Rvir as Rockstar
 *                     (all particles, no unbinding): vrms, Xoff, Voff, angular momentum J, half-mass radius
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
    int fof_threads;        /* FOF steps on threads: threads per rank (0: one, as before) */
    int fof_cores;          /* > 0: cores per node for the FOF steps, shared by load (overrides fof_threads) */
    int field_threads;      /* value-added fields: threads per rank for the loops (0: one, as before) */
    int field_fft_threads;  /* value-added fields: threads per rank for the FFT plans (0: one, as before) */
    int field_grad;         /* 1: tidal tensor and Hessian on pp_grid from 3 gradient FFTs and central differences */
    const char * prefix;    /* directory of the out_<snap>.* files */
    int nc;
    double boxsize;
    double Om;              /* Omega_m (flat LCDM background for the SO thresholds) */
    int pp_grid;            /* grid of the value-added fields (sahyadri PP_GRID) */
    double pot_maxz;        /* .vpot only for z <= this (pkdgrav3 dCompPotMaxRedshift) */
    int vahc;               /* 0: skip .vahc/.tens/.vpot */
    int tens;               /* 1: also write .tens (tidal tensor components; the production run manager may skip them) */
    /* tables of addvalue.AddValue for (pp_grid, boxsize), written by tools/otf_tables.py */
    int n_rg;  double * rgtab;          /* smoothing radii (Mpc/h) used for the n x R200b scales */
    double rg_norm, m_norm, om_def;     /* RG_2R200b_NORM, M_NORM, OM_DEF */
    double mmin;                        /* Msun/h: value-added quantities only for m200b > mmin */
    int nbin; double * k2edges; double * ktab; double * isize; /* PowerSpectrum bins (k2_compare in grid units) */
    double kmax_b1;
    double tiny;
    int ngap;                 /* links reach back over up to this many outputs (1..OTF_NGAP) */
    int link_fragments;       /* progenitors for halos that separate from a FOF-bridged group */
    double split_ll;          /* > 0: split FOF groups into hosts using cores at this linking length */
    double split_rfac;        /* a core is a separate host beyond split_rfac x Rvir of the cores kept before it */
    double split_hyst;        /* > 0: a core mostly in a split host at the previous output stays one beyond split_hyst x that radius */
    int track_cores;          /* split: rejected cores (subhalos) are tracked internally, so a host that re-emerges finds its progenitor */
    double split_rout;        /* split: outskirts join a split host within split_rout x its estimated Rvir (1: as before) */
    int split_rsym;           /* split outskirts: the main core's radius from its own core particles, as a split host's */
    int split_vel;            /* split outskirts: kept core nearest in phase space, d^2/r^2 + |v - v_core|^2 / sigma_core^2 */
    int split_bound;          /* split outskirts: a particle bound to a split host's core (point mass) goes to it first */
    int dump_cores;           /* debug: write the split's cores of >= nmin particles and its decisions, cores_<snap>.<rank>.txt */
    double split_racc;        /* > 0: the main's acceptance radius at most split_racc x Rvir(main core's own particles) */
    double split_so;          /* > 0: the main's acceptance radius is split_so x its SO radius (Delta_vir) about the main core */
    double split_ll2;         /* > 0: a core holding several cores at this shorter linking length is cut into fragments */
    int split_nmin2;          /* split_ll2: minimum size of the finer cores (0: nmin) */
    int so_excl;              /* SO step: particles of other halos of this output are not counted (needs hprev) */
    double coarse_c;          /* > 0: a scale R uses a grid of >= coarse_c L / R cells (tricubic readout); 0: all on pp_grid */
} HaloOTFParams;

/* Links reach back over up to OTF_NGAP outputs: a particle keeps the key of the last halo it was in,
 * hprev = ((snap & 3) << 30) | (split host << 29) | (tracked core << 28) | (index + 1), for up to OTF_NGAP outputs.
 * A tracked core is a core of >= nmin particles that the split left inside its group (a subhalo); it is not
 * written, but carries the last real halo it descends from (vanc), so that a host re-emerging from it links back. Per output slot (snap & 3) the
 * state keeps the owner ranges of that output's halos and which of them already have a descendant. */
#define OTF_NGAP 3
typedef struct { double x[3], v[3], m, r; } OTFLite;                /* centre, velocity, FOF mass, R200b (Mpc/h) */
typedef struct { int64_t prev; double x[3], v[3], m, r, a; } OTFMerged;  /* a progenitor that merged into a halo */
typedef struct {
    int have_prev;
    int prev_snap;
    int valid[4], snapof[4];
    int64_t * offs[4];       /* NTask + 1: global halo index range owned by each rank at that output */
    uint8_t * hasdesc[4];    /* owned halos of that output that already have a descendant */
    int64_t nown[4];
    double aof[4];           /* scale factor of that output */
    OTFLite * lite[4];       /* owned halos of that output */
    int64_t * mstart[4];     /* nown + 1: merged progenitors of owned halo k are mlist[mstart[k] .. mstart[k + 1]) */
    OTFMerged * mlist[4];
    int64_t * voffs[4];      /* NTask + 1: tracked-core index range owned by each rank at that output */
    int64_t vnown[4];
    int64_t * vanc[4];       /* owned tracked cores: ID of the last real halo they descend from, or -1 */
} HaloOTFState;

void
halo_otf_run(HaloOTFParams * P, HaloOTFState * S, FastPMSolver * fastpm, FastPMStore * p, int snap, double aout);

#endif
