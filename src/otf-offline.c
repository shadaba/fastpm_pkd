/*
 * otf-offline: FastPM's in-run halo finder (halo_otf.c) on pkdgrav3 snapshots, to check the port of it in the
 * pkdgrav-coarse branch of pkdgrav3 on exactly the same particles.
 *
 * Input: one raw file per output, in increasing order of output index, made from a pkdgrav3 HDF5 snapshot written
 * with bHDF5, bDoublePos and bDoubleVel (pkdgrav3 drops those flags for tipsy files) and the potential (in the
 * memory model with bHaloOTF) by pkdcompare/tools/pkd_h5_to_raw.py: little-endian double a, int64 N, then in
 * particle order double x[N][3] (box units, [-0.5, 0.5)), double v[N][3] (dx/dt, code units), float pot[N] (code
 * units). hprev is carried from one output to the next by particle order. The tables go to
 * <out dir>/out_<snap>.fofso and .links, as in a FastPM run.
 *
 * Usage: otf-offline <out dir> <nc> <boxsize Mpc/h> <Omega_m> <snap>:<raw file> [<snap>:<raw file> ...]
 * Environment (defaults: the ysl15 settings of the production FastPM runs, value-added tables off):
 *   OTF_SPLIT (1; 0: FOF groups only), OTF_SO_EXCL (1), OTF_TRACK_CORES (0), OTF_LINK_FRAGMENTS (0),
 *   OTF_DUMP_CORES (0; 1: the split decisions, cores_<snap>.0.txt).
 * Run on one MPI rank (mpirun -np 1, or as a singleton).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <mpi.h>

#include <fastpm/libfastpm.h>
#include <fastpm/logging.h>
#include <fastpm/string.h>
#include "halo_otf.h"

#define C_KMS 299792.458

static int envi(const char * k, int def) { const char * s = getenv(k); return s ? atoi(s) : def; }
static double wrap(double x, double L) { x = fmod(x, L); if(x < 0) x += L; if(x >= L) x -= L; return x; }

int
main(int argc, char * argv[])
{
    MPI_Init(&argc, &argv);
    libfastpm_init();
    MPI_Comm comm = MPI_COMM_WORLD;
    fastpm_set_msg_handler(fastpm_default_msg_handler, comm, NULL);
    int NTask;
    MPI_Comm_size(comm, &NTask);
    if(argc < 6 || NTask != 1) {
        fprintf(stderr, "usage: otf-offline <out dir> <nc> <boxsize> <Omega_m> <snap>:<raw file> ... (one MPI rank)\n");
        MPI_Abort(comm, 1);
    }
    const char * out = argv[1];
    const int nc = atoi(argv[2]);
    const double L = atof(argv[3]), Om = atof(argv[4]);
    const size_t N = (size_t) nc * nc * nc;
    const double H0 = sqrt(8 * M_PI / 3);   /* pkdgrav3 code units */

    FastPMSolver fastpm[1];
    memset(fastpm, 0, sizeof fastpm);
    fastpm->comm = comm;
    fastpm->config->NprocY = 0;
    fastpm->basepm = fastpm_create_pm(nc, 0, 1, L, comm);

    FastPMStore p[1];
    fastpm_store_init(p, "1", 2 * N, COLUMN_POS | COLUMN_VEL | COLUMN_ID | COLUMN_POTENTIAL | COLUMN_HPREV | COLUMN_MASK,
                      FASTPM_MEMORY_HEAP);
    uint32_t * hp = calloc(N, sizeof(uint32_t));   /* hprev by particle order, carried between outputs */
    double * bx = malloc(sizeof(double) * 3 * N), * bv = malloc(sizeof(double) * 3 * N);
    float * bp = malloc(sizeof(float) * N);

    HaloOTFParams P;
    memset(&P, 0, sizeof P);
    P.ll = 0.2; P.nmin = 20; P.kdtree_thresh = 8; P.prefix = out; P.nc = nc; P.boxsize = L; P.Om = Om;
    P.pp_grid = nc; P.pot_maxz = 0.5; P.vahc = 0; P.tens = 0; P.tiny = 1e-15;
    P.ngap = 3;
    P.link_fragments = envi("OTF_LINK_FRAGMENTS", 0);
    P.track_cores = envi("OTF_TRACK_CORES", 0);
    if(envi("OTF_SPLIT", 1)) {
        P.split_ll = 0.1; P.split_rfac = 1.0; P.split_hyst = 0; P.split_rout = 1.5; P.split_rsym = 1;
        P.split_so = 1.0; P.split_ll2 = 0.07; P.split_nmin2 = 0;
    }
    P.so_excl = envi("OTF_SO_EXCL", 1);
    P.dump_cores = envi("OTF_DUMP_CORES", 0);   /* debug: cores_<snap>.<rank>.txt */
    HaloOTFState S;
    memset(&S, 0, sizeof S);
    {
        char * cmd = fastpm_strdup_printf("mkdir -p %s", out);
        if(system(cmd) != 0) fastpm_raise(-1, "cannot create %s\n", out);
        free(cmd);
    }

    int f;
    for(f = 5; f < argc; f ++) {
        int snap = atoi(argv[f]);
        const char * fn = strchr(argv[f], ':');
        if(!fn) fastpm_raise(-1, "argument %s is not <snap>:<file>\n", argv[f]);
        fn ++;
        FILE * fp = fopen(fn, "rb");
        if(!fp) fastpm_raise(-1, "cannot open %s\n", fn);
        double a;
        int64_t n;
        if(fread(&a, 8, 1, fp) != 1 || fread(&n, 8, 1, fp) != 1 || n != (int64_t) N
        || fread(bx, sizeof(double), 3 * N, fp) != 3 * N || fread(bv, sizeof(double), 3 * N, fp) != 3 * N
        || fread(bp, sizeof(float), N, fp) != N || fgetc(fp) != EOF)
            fastpm_raise(-1, "%s: not a raw dump of %zu particles\n", fn, N);
        fclose(fp);
        const double vfac = a * L * 100 / H0, pfac = pow(L * 100 / H0, 2) / a / (C_KMS * C_KMS), shift = 0.5 * L / nc;
        size_t i;
        p->np = N;
        for(i = 0; i < N; i ++) {
            int d;
            for(d = 0; d < 3; d ++) {
                p->x[i][d] = wrap((bx[3 * i + d] + 0.5) * L - shift, L);   /* FastPM frame */
                p->v[i][d] = bv[3 * i + d] * vfac;
            }
            p->potential[i] = bp[i] * pfac;
            p->id[i] = i;
            p->hprev[i] = hp[i];
            p->mask[i] = 1;
        }
        double t0 = MPI_Wtime();
        halo_otf_run(&P, &S, fastpm, p, snap, a);
        for(i = 0; i < p->np; i ++) hp[p->id[i]] = p->hprev[i];
        fastpm_info("otf-offline: snap %d (a = %.6f, %s) %.2f s\n", snap, a, fn, MPI_Wtime() - t0);
    }
    free(bx);
    free(bv);
    free(bp);
    free(hp);
    fastpm_store_destroy(p);
    fastpm_free_pm(fastpm->basepm);
    libfastpm_cleanup();
    MPI_Finalize();
    return 0;
}
