/* fftbench: wall time of FastPM's PM transforms (pm_r2c_inplace and pm_c2r of libfastpm/pmpfft.c, as the force and
 * the value-added fields use them) on an Nmesh^3 mesh with the force's process grid (NprocY = 0), FFT plans on
 * <threads> threads per rank (pm_set_fft_threads), and the round-trip error (r2c then c2r returns the input:
 * pm_r2c divides by Nmesh^3). Times are per transform, between barriers, the median of <repeats> after one warm-up
 * pair; the ranks are timed together, so this is the time of the slowest rank.
 * usage: mpirun -np <NTask> fftbench <Nmesh> [repeats, default 5] [threads, default 1]
 * build in a FastPM build tree, after make:
 *     make -C <tree>/tests -f <this dir>/fftbench.mk FFTBENCH_SRC=<this dir>/fftbench.c */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <fastpm/libfastpm.h>
#include <fastpm/logging.h>

int pm_set_fft_threads(int n);   /* libfastpm/pmpfft.c (halo_otf_field_threads, cca3655) */

static int
cmpd(const void * a, const void * b)
{
    double x = *(const double *) a, y = *(const double *) b;
    return x < y ? -1 : x > y;
}

int
main(int argc, char * argv[])
{
    MPI_Init(&argc, &argv);
    libfastpm_init();
    MPI_Comm comm = MPI_COMM_WORLD;
    fastpm_set_msg_handler(fastpm_default_msg_handler, comm, NULL);
    int rank, ntask;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ntask);
    if(argc < 2) {
        if(rank == 0) fprintf(stderr, "usage: fftbench <Nmesh> [repeats] [threads]\n");
        MPI_Abort(comm, 1);
    }
    int nmesh = atoi(argv[1]);
    int nrep = argc > 2 ? atoi(argv[2]) : 5;
    int nth = argc > 3 ? atoi(argv[3]) : 1;

    double tp = MPI_Wtime();
    int prev = nth > 1 ? pm_set_fft_threads(nth) : 0;
    PM * pm = fastpm_create_pm(nmesh, 0, 1, 1.0, comm);
    if(nth > 1) pm_set_fft_threads(prev);
    tp = MPI_Wtime() - tp;
    FastPMFloat * a = pm_alloc(pm);
    FastPMFloat * a0 = pm_alloc(pm);
    ptrdiff_t i;
    PMXIter xi;
    for(pm_xiter_init(pm, &xi); !pm_xiter_stop(&xi); pm_xiter_next(&xi))
        a0[xi.ind] = sin(0.37 * xi.iabs[0] + 1.3 * xi.iabs[1] * xi.iabs[1] + 0.11 * xi.iabs[2]) + 0.25 * cos(2.9 * xi.iabs[2]);
#ifdef _OPENMP
    if(nth > 1) omp_set_num_threads(nth);   /* FFTW and PFFT run threaded loops with the default team */
#endif
    memcpy(a, a0, sizeof(FastPMFloat) * pm_allocsize(pm));
    pm_r2c_inplace(pm, a);   /* warm-up pair, and the round trip */
    pm_c2r(pm, a);
    double err = 0, ref = 0;
    for(pm_xiter_init(pm, &xi); !pm_xiter_stop(&xi); pm_xiter_next(&xi)) {
        double d = a[xi.ind] - a0[xi.ind];
        err += d * d;
        ref += (double) a0[xi.ind] * a0[xi.ind];
    }
    MPI_Allreduce(MPI_IN_PLACE, &err, 1, MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, &ref, 1, MPI_DOUBLE, MPI_SUM, comm);
    double * t1 = malloc(sizeof(double) * nrep), * t2 = malloc(sizeof(double) * nrep);
    int r;
    for(r = 0; r < nrep; r ++) {
        memcpy(a, a0, sizeof(FastPMFloat) * pm_allocsize(pm));
        MPI_Barrier(comm);
        double s0 = MPI_Wtime();
        pm_r2c_inplace(pm, a);
        MPI_Barrier(comm);
        double s1 = MPI_Wtime();
        pm_c2r(pm, a);
        MPI_Barrier(comm);
        double s2 = MPI_Wtime();
        t1[r] = s1 - s0;
        t2[r] = s2 - s1;
    }
    qsort(t1, nrep, sizeof(double), cmpd);
    qsort(t2, nrep, sizeof(double), cmpd);
    if(rank == 0)
        printf("fftbench: Nmesh %d, %d ranks (grid %d x %d), %d FFT threads per rank, %d-byte floats: "
               "r2c_inplace %.4f s (min %.4f), c2r %.4f s (min %.4f), median of %d; plans %.2f s; "
               "round-trip rms error / rms %.3g\n",
               nmesh, ntask, pm_nproc(pm)[0], pm_nproc(pm)[1], nth, (int) sizeof(FastPMFloat),
               t1[nrep / 2], t1[0], t2[nrep / 2], t2[0], nrep, tp, sqrt(err / ref));
    free(t2); free(t1);
    pm_free(pm, a0);
    pm_free(pm, a);
    fastpm_free_pm(pm);
    libfastpm_cleanup();
    MPI_Finalize();
    return 0;
}
