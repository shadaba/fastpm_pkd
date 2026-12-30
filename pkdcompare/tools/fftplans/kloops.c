/* kloops: time per mode of FastPM's k-space loops on one mesh in the solver's layout (transposed, NprocY = 0):
 *   laplace   fastpm_apply_laplace_transfer (libfastpm, the force's potential transfer with a multiply by -1)
 *   roundtrip fastpm_apply_decic_cic_transfer (libfastpm, the force event without P(k))
 *   grad      a copy of halo_otf.c's loop of the tidal gradients on the field grid (i s_j / (s^2 + tiny)), compiled
 *             here against the same pmpfft.h as the library
 *   nested    laplace as nested loops over the rank's k region in memory order, without the iterator (its hash must
 *             equal laplace's)
 *   stream    y = 2 x over the rank's array (the memory traffic of a pass: ns per complex mode)
 *   decic, cic fastpm_apply_decic_transfer, fastpm_apply_cic_transfer (the force event with P(k), around it)
 *   pk        fastpm_powerspectrum_init_from_delta (the force's P(k)); its hash is of the bins (f, k, Nmodes)
 * and a hash of each result (to compare builds bit for bit). job_kloops.pbs builds it against two libfastpm trees.
 *   mpirun -np <ranks> kloops <Nmesh> [reps] [memory per rank, MB]
 * Times: the slowest rank's, best of the reps; ns per mode of the rank's share. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <mpi.h>
#include <fastpm/libfastpm.h>
#include <fastpm/logging.h>
#include <fastpm/transfer.h>
#include "pmpfft.h"

static double
hashval(uint64_t i)
{
    i ^= i >> 33; i *= 0xff51afd7ed558ccdULL; i ^= i >> 33; i *= 0xc4ceb9fe1a85ec53ULL; i ^= i >> 33;
    return (double) (i >> 11) / (double) (1ULL << 53) * 2 - 1;
}

static uint64_t
hash_field(PM * pm, FastPMFloat * f, MPI_Comm comm)
{
    uint64_t h = 1469598103934665603ULL;
    ptrdiff_t i;
    for(i = 0; i < pm->allocsize; i ++) {
        uint32_t u;
        memcpy(&u, &f[i], 4);
        h = (h ^ u) * 1099511628211ULL;
    }
    uint64_t x = 0;
    MPI_Allreduce(&h, &x, 1, MPI_UINT64_T, MPI_BXOR, comm);
    return x;
}

static void
grad_loop(PM * pm, FastPMFloat * BK, FastPMFloat * work, const double * S01, const double * S2, int j, double tiny)
{
    PMKIter kiter;
    for(pm_kiter_init(pm, &kiter); !pm_kiter_stop(&kiter); pm_kiter_next(&kiter)) {
        double s[3] = { S01[kiter.iabs[0]], S01[kiter.iabs[1]], S2[kiter.iabs[2]] };
        double f = s[j];
        f /= (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + tiny);
        double re = BK[kiter.ind], im = BK[kiter.ind + 1];
        work[kiter.ind] = -f * im;
        work[kiter.ind + 1] = f * re;
    }
}

/* the Laplace pass of fastpm_apply_laplace_transfer (order 1: kk_finite tables), as nested loops over the rank's
 * k region in memory order (transposed layout: y, z, x), without the iterator */
static void
laplace_nested(PM * pm, FastPMFloat * from, FastPMFloat * to)
{
    PMKIter kiter;
    pm_kiter_init(pm, &kiter);   /* only for its kk_finite tables */
    float * t[3] = {kiter.kk_finite[0], kiter.kk_finite[1], kiter.kk_finite[2]};
    ptrdiff_t * st = pm->ORegion.start, * sz = pm->ORegion.size, * sr = pm->ORegion.strides;
    ptrdiff_t a, b, c;
    for(a = 0; a < sz[1]; a ++)
    for(b = 0; b < sz[2]; b ++)
    for(c = 0; c < sz[0]; c ++) {
        ptrdiff_t ind = 2 * (c * sr[0] + a * sr[1] + b * sr[2]);
        double kk = 0;
        kk += t[0][c + st[0]];
        kk += t[1][a + st[1]];
        kk += t[2][b + st[2]];
        if(kk != 0) {
            to[ind + 0] = from[ind + 0] * (1 / kk);
            to[ind + 1] = from[ind + 1] * (1 / kk);
        } else {
            to[ind + 0] = 0;
            to[ind + 1] = 0;
        }
    }
    kiter.ind = kiter.end;
    pm_kiter_stop(&kiter);   /* frees the tables */
}

static void
stream(PM * pm, FastPMFloat * from, FastPMFloat * to)
{
    ptrdiff_t i;
    for(i = 0; i < pm->allocsize; i ++) to[i] = from[i] * 2.0f;
}

int
main(int argc, char ** argv)
{
    MPI_Init(&argc, &argv);
    libfastpm_init();
    MPI_Comm comm = MPI_COMM_WORLD;
    int N = argc > 1 ? atoi(argv[1]) : 256, reps = argc > 2 ? atoi(argv[2]) : 5;
    size_t mb = argc > 3 ? atol(argv[3]) : 4096;
    libfastpm_set_memory_bound(mb * 1024 * 1024);
    int ThisTask;
    MPI_Comm_rank(comm, &ThisTask);
    PM * pm = fastpm_create_pm(N, 0, 1, 100., comm);
    FastPMFloat * x = pm_alloc(pm), * y = pm_alloc(pm);
    ptrdiff_t i;
    for(i = 0; i < pm->allocsize; i ++) x[i] = hashval((uint64_t) i + (uint64_t) ThisTask * pm->allocsize);
    double * S01 = malloc(sizeof(double) * N), * S2 = malloc(sizeof(double) * N);
    for(i = 0; i < N; i ++) S01[i] = S2[i] = sin(2 * M_PI * (i < N / 2 ? i : i - N) / N);
    double modes = (double) pm->ORegion.total;
    double best[8] = {1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30};
    uint64_t hs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int rep, k;
    for(rep = 0; rep < reps; rep ++) {
        for(k = 0; k < 8; k ++) {
            memset(y, 0, sizeof(y[0]) * pm->allocsize);   /* hashes: only what the loop writes */
            MPI_Barrier(comm);
            double t0 = MPI_Wtime();
            if(k == 0) fastpm_apply_laplace_transfer(pm, x, y, 1);
            if(k == 1) { memcpy(y, x, sizeof(x[0]) * pm->allocsize); t0 = MPI_Wtime(); fastpm_apply_decic_cic_transfer(pm, y, y); }
            if(k == 2) grad_loop(pm, x, y, S01, S2, 1, 1e-30);
            if(k == 3) laplace_nested(pm, x, y);
            if(k == 4) stream(pm, x, y);
            if(k == 5) fastpm_apply_decic_transfer(pm, x, y);
            if(k == 6) fastpm_apply_cic_transfer(pm, x, y);
            FastPMPowerSpectrum ps;
            if(k == 7) fastpm_powerspectrum_init_from_delta(&ps, pm, x, x);
            double t = MPI_Wtime() - t0;
            MPI_Allreduce(MPI_IN_PLACE, &t, 1, MPI_DOUBLE, MPI_MAX, comm);
            if(t < best[k]) best[k] = t;
            if(rep == 0 && k < 7) hs[k] = hash_field(pm, y, comm);
            if(k == 7) {
                if(rep == 0) {   /* the same on every rank after the library's reductions */
                    uint64_t h = 1469598103934665603ULL;
                    const double * arr[3] = {ps.base.f, ps.base.k, ps.Nmodes};
                    int a; size_t b, j;
                    for(a = 0; a < 3; a ++) for(j = 0; j < ps.base.size; j ++) {
                        unsigned char c[8];
                        memcpy(c, &arr[a][j], 8);
                        for(b = 0; b < 8; b ++) h = (h ^ c[b]) * 1099511628211ULL;
                    }
                    hs[7] = h;
                }
                fastpm_powerspectrum_destroy(&ps);
            }
        }
    }
    if(ThisTask == 0)
        printf("kloops: Nmesh %d (%.3g modes a rank): laplace %.2f ns/mode, roundtrip %.2f, grad %.2f, laplace nested %.2f, "
               "stream %.2f, decic %.2f, cic %.2f, pk %.2f; hashes %016llx %016llx %016llx %016llx, decic %016llx cic %016llx "
               "pk %016llx\n",
               N, modes, best[0] / modes * 1e9, best[1] / modes * 1e9, best[2] / modes * 1e9, best[3] / modes * 1e9,
               best[4] / modes * 1e9, best[5] / modes * 1e9, best[6] / modes * 1e9, best[7] / modes * 1e9,
               (unsigned long long) hs[0], (unsigned long long) hs[1], (unsigned long long) hs[2],
               (unsigned long long) hs[3], (unsigned long long) hs[5], (unsigned long long) hs[6],
               (unsigned long long) hs[7]);
    free(S2); free(S01);
    pm_free(pm, y); pm_free(pm, x);
    fastpm_free_pm(pm);
    libfastpm_cleanup();
    MPI_Finalize();
    return 0;
}
