FASTPM_BEGIN_DECLS
#define FASTPM_EVENT_FORCE "FORCE"
#define FASTPM_EVENT_LPT "LPT"
#define FASTPM_EVENT_TRANSITION "TRANSITION"
#define FASTPM_EVENT_INTERPOLATION "INTERPOLATION"

typedef struct VPM VPM;

typedef struct VPMInit {
    double a_start;
    double pm_nc_factor;
} VPMInit;

typedef struct FastPMDriftFactor FastPMDriftFactor;
typedef struct FastPMKickFactor FastPMKickFactor;

typedef struct {
    FastPMEvent base;
    FastPMDriftFactor * drift;
    FastPMKickFactor * kick;
    double a1;
    double a2;
    int whence; /* TIMESTEP_START, TIMESTEP_CUR, TIMESTEP_END */
} FastPMInterpolationEvent;

typedef struct {
    FastPMEvent base;
    FastPMTransition * transition;
} FastPMTransitionEvent;

typedef struct {
    FastPMEvent base;
    PM * pm;
    FastPMFloat * delta_k;
    FastPMStore * p;
} FastPMLPTEvent;

typedef struct {
    FastPMEvent base;
    FastPMKernelType kernel;
    FastPMPainter * painter;
    PM * pm;
    FastPMFloat * delta_k;
    double N; /* total number of particles painted. */
    double a_f;
    double a_n; /* time of next force calculation; or -1. if already the last force calculation. */
    int delta_k_unused; /* set by a FORCE_BEFORE handler: no FORCE_AFTER handler reads delta_k at this force */
} FastPMForceEvent;

typedef struct {
    size_t nc;
    double boxsize;
    double alloc_factor;
    double lpt_nc_factor;

    FastPMCosmology * cosmology;

    VPMInit * vpminit;
    int USE_DX1_ONLY;
    int USE_SHIFT;

    FastPMColumnTags ExtraAttributes;

    double nLPT;
    /* FIXME: give them better looking names. */
    FastPMPainterType PAINTER_TYPE;
    int painter_support;
    FastPMForceType FORCE_TYPE;
    FastPMKernelType KERNEL_TYPE;       /* kernel of the 2LPT ICs; also of the PM force unless USE_FORCE_KERNEL */
    int USE_FORCE_KERNEL;               /* 1: the PM force uses FORCE_KERNEL_TYPE (the ICs keep KERNEL_TYPE) */
    FastPMKernelType FORCE_KERNEL_TYPE;
    FastPMSofteningType SOFTENING_TYPE;

    int NprocY;  /* Use 0 for auto */
    int UseFFTW; /* Use 0 for PFFT 1 for FFTW */
    double store_trim_slack; /* >= 0: after each decompose release particle slots above np * (1 + slack); < 0: never */
    int force_realspace_gradient; /* 1: one mesh field per force (potential in place, 4-point gradient in real space) */
    int force_readout_cores;     /* > 0: the realspace force's readout on this budget of cores per node, shared by the
                                  * ranks' particles and ghosts (fastpm_fof_thread_count); 0: the default team */
    int pgdc;
    double pgdc_alpha0;
    double pgdc_A;
    double pgdc_B;
    double pgdc_kl;
    double pgdc_ks;
} FastPMConfig;

#define FASTPM_SOLVER_NSPECIES 6

typedef struct {
    /* FIXME: Use a linked list and change the num of species to a string. */
    FastPMStore *species[FASTPM_SOLVER_NSPECIES];
    char has_species[FASTPM_SOLVER_NSPECIES];

    FastPMStore cdm[1];

    MPI_Comm comm;
    int NTask;
    int ThisTask;

    /* input parameters */
    FastPMConfig config[1];

    FastPMPGDCorrection pgdc[1];

    /* cosmology */
    FastPMCosmology cosmology[1];

    /* Extensions */
    FastPMEventHandler * event_handlers;

    VPM * vpm_list;

    PM * basepm;
    PM * lptpm;
} FastPMSolver;

enum FastPMAction {
    FASTPM_ACTION_FORCE,
    FASTPM_ACTION_KICK,
    FASTPM_ACTION_DRIFT,
};

struct FastPMDriftFactor {
    FastPMForceType forcemode;
    double ai;
    double ac;
    double af;

    /* */
    int nsamples;
    double Dv1; /* at ac */
    double Dv2; /* at ac */

    double dyyy[32];
    double da1[32];
    double da2[32];
};

struct FastPMKickFactor {
    FastPMForceType forcemode;

    double ai;
    double ac;
    double af;

    int nsamples;
    double q1;
    double q2;
    double dda[32];
    double Dv1[32];
    double Dv2[32];
};

void
fastpm_solver_init(FastPMSolver * fastpm, FastPMConfig * config, MPI_Comm comm);

void 
fastpm_solver_destroy(FastPMSolver * fastpm);

FastPMStore *
fastpm_solver_get_species(FastPMSolver * fastpm, enum FastPMSpecies species);

void
fastpm_solver_add_species(FastPMSolver * fastpm, enum FastPMSpecies species, FastPMStore * store);

void 
fastpm_solver_setup_lpt(FastPMSolver * fastpm, 
                        enum FastPMSpecies species,
                        FastPMFloat * delta_k_ic,
                        FastPMFuncK * growth_rate_func_k_ic,
                        double a0);

PM *
fastpm_find_pm(FastPMSolver * fastpm, double a);

void
fastpm_solver_evolve(FastPMSolver * fastpm, double * time_step, int nstep);

void fastpm_drift_init(FastPMDriftFactor * drift, FastPMSolver * fastpm, double ai, double ac, double af);
void fastpm_kick_init(FastPMKickFactor * kick, FastPMSolver * fastpm, double ai, double ac, double af);
void fastpm_kick_one(FastPMKickFactor * kick, FastPMStore * p,  ptrdiff_t i, float vo[3], double af);
void fastpm_drift_one(FastPMDriftFactor * drift, FastPMStore * p, ptrdiff_t i, double xo[3], double ae);

void 
fastpm_kick_store(FastPMKickFactor * kick,
    FastPMStore * pi, FastPMStore * po, double af);

void 
fastpm_drift_store(FastPMDriftFactor * drift,
               FastPMStore * pi, FastPMStore * po,
               double af);

void 
fastpm_set_snapshot(FastPMSolver * fastpm,
                FastPMSolver * snapshot,
                FastPMDriftFactor * drift, FastPMKickFactor * kick,
                double aout);
void 
fastpm_set_species_snapshot(FastPMSolver * fastpm,
                FastPMStore * p,
                FastPMDriftFactor * drift, FastPMKickFactor * kick,
                FastPMStore * po,
                double aout);
void 
fastpm_unset_snapshot(FastPMSolver * fastpm,
                FastPMSolver * snapshot,
                FastPMDriftFactor * drift, FastPMKickFactor * kick,
                double aout);
void 
fastpm_unset_species_snapshot(FastPMSolver * fastpm,
                FastPMStore * p,
                FastPMDriftFactor * drift, FastPMKickFactor * kick,
                FastPMStore * po,
                double aout);

FASTPM_END_DECLS
