/* fftplans: libfastpm's three FFT plans on one mesh, in the solver's layout (transposed, NprocY = 0):
 *   oop  pm_r2c(pm, x, y), out of place (_fastpm_solver_compute_delta_k when canvas and delta_k differ)
 *   ip   pm_r2c_inplace(pm, y) after copying x into y (the force with force_realspace_gradient, as production)
 *   c2r  pm_c2r(pm, y), in place (one per force with force_realspace_gradient)
 * and counts the values of ip's result that differ from oop's (bit for bit), and those of c2r(oop) more than 1e-4
 * from the input. tools/fftbench.c times the in-place plans with FFT threads; job_fftplans.pbs here builds this one
 * and runs it on pawna.
 *   mpirun -np <ranks> fftplans <Nmesh> [reps] [memory per rank, MB]
 * The input is a fixed pseudo-random field in the rank's IRegion (padding zero), so it does not depend on the ranks.
 * Times: the slowest rank's, mean over the reps after the first (which touches the pages). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <mpi.h>
#include <fastpm/libfastpm.h>
#include <fastpm/logging.h>
#include "pmpfft.h"

static double
hashval(uint64_t i)
{
    i ^= i >> 33; i *= 0xff51afd7ed558ccdULL; i ^= i >> 33; i *= 0xc4ceb9fe1a85ec53ULL; i ^= i >> 33;
    return (double) (i >> 11) / (double) (1ULL << 53) * 2 - 1;
}

static double
tmax(double t, MPI_Comm comm)
{
    MPI_Allreduce(MPI_IN_PLACE, &t, 1, MPI_DOUBLE, MPI_MAX, comm);
    return t;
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
    int ThisTask, NTask;
    MPI_Comm_rank(comm, &ThisTask);
    MPI_Comm_size(comm, &NTask);
    PM * pm = fastpm_create_pm(N, 0, 1, 100., comm);
    FastPMFloat * x = pm_alloc(pm), * y = pm_alloc(pm), * r = pm_alloc(pm), * in = pm_alloc(pm);
    size_t as = pm->allocsize;
    memset(in, 0, sizeof(in[0]) * as);
    ptrdiff_t i, j, k;
    for(i = 0; i < pm->IRegion.size[0]; i ++)
    for(j = 0; j < pm->IRegion.size[1]; j ++)
    for(k = 0; k < pm->IRegion.size[2]; k ++) {
        uint64_t g = ((uint64_t) (i + pm->IRegion.start[0]) * N + (j + pm->IRegion.start[1])) * N + (k + pm->IRegion.start[2]);
        in[i * pm->IRegion.strides[0] + j * pm->IRegion.strides[1] + k * pm->IRegion.strides[2]] = hashval(g);
    }
    if(ThisTask == 0)
        printf("fftplans: Nmesh %d, %d ranks (Nproc %d x %d), allocsize %td floats a rank, %d reps\n",
               N, NTask, pm->Nproc[0], pm->Nproc[1], (ptrdiff_t) as, reps);
    double s[3] = {0, 0, 0};
    long long ndiff = 0, nbad = 0;
    int rep;
    for(rep = 0; rep < reps; rep ++) {
        double t[3];
        memcpy(x, in, sizeof(x[0]) * as);
        MPI_Barrier(comm);
        double t0 = MPI_Wtime();
        pm_r2c(pm, x, r);
        t[0] = tmax(MPI_Wtime() - t0, comm);
        memcpy(y, in, sizeof(y[0]) * as);
        MPI_Barrier(comm);
        t0 = MPI_Wtime();
        pm_r2c_inplace(pm, y);
        t[1] = tmax(MPI_Wtime() - t0, comm);
        long long d = 0;
        for(i = 0; i < as; i ++) d += memcmp(&y[i], &r[i], sizeof(y[0])) != 0;
        MPI_Allreduce(MPI_IN_PLACE, &d, 1, MPI_LONG_LONG, MPI_SUM, comm);
        memcpy(y, r, sizeof(y[0]) * as);
        MPI_Barrier(comm);
        t0 = MPI_Wtime();
        pm_c2r(pm, y);
        t[2] = tmax(MPI_Wtime() - t0, comm);
        /* the round trip: c2r(r2c(in)) = in up to rounding (pm_r2c divides by Norm) */
        long long b = 0;
        for(i = 0; i < pm->IRegion.size[0]; i ++)
        for(j = 0; j < pm->IRegion.size[1]; j ++)
        for(k = 0; k < pm->IRegion.size[2]; k ++) {
            ptrdiff_t o = i * pm->IRegion.strides[0] + j * pm->IRegion.strides[1] + k * pm->IRegion.strides[2];
            double e = y[o] - in[o];
            b += e > 1e-4 || e < -1e-4;
        }
        MPI_Allreduce(MPI_IN_PLACE, &b, 1, MPI_LONG_LONG, MPI_SUM, comm);
        if(ThisTask == 0)
            printf("rep %d: r2c out of place %.3f s, r2c in place %.3f s, c2r %.3f s; in place against out of place: %lld values differ; round trip: %lld beyond 1e-4\n",
                   rep, t[0], t[1], t[2], d, b);
        if(rep > 0) { s[0] += t[0]; s[1] += t[1]; s[2] += t[2]; }
        ndiff += d; nbad += b;
    }
    if(ThisTask == 0 && reps > 1)
        printf("fftplans: Nmesh %d, %d ranks: mean r2c out of place %.3f s, in place %.3f s, c2r %.3f s; %lld values differ in all; round trip %lld\n",
               N, NTask, s[0] / (reps - 1), s[1] / (reps - 1), s[2] / (reps - 1), ndiff, nbad);
    pm_free(pm, in); pm_free(pm, r); pm_free(pm, y); pm_free(pm, x);
    fastpm_free_pm(pm);
    libfastpm_cleanup();
    MPI_Finalize();
    return 0;
}
