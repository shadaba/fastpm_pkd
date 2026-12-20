/* fftmem: memory the PM FFTs take beyond the mesh, per rank, on the force's process grid.
 * The force (libfastpm/gravity.c) transforms its one mesh in place: pm_r2c_inplace, then pm_c2r. PFFT's global
 * transposes run in FFTW's MPI transpose solvers, which may allocate a buffer during the transform; at 2048^3 that
 * buffer comes on top of the particles and the 4096^3 mesh. This program runs the same calls on an Nmesh^3 mesh
 * with the solver's process grid (NprocY = 0: the largest divisor of NTask <= sqrt(NTask), transposed output, as
 * fastpm_solver_init) and measures per rank, for each transform, the peak resident size above the resident size
 * before it: the peak (VmHWM) is reset with clear_refs (Linux >= 4.0) before the transform and read after it, so
 * nothing is missed between samples. The buffer is a fraction of the local mesh that depends on the process grid,
 * not on Nmesh, so a smaller mesh on the production number of ranks gives the production fraction.
 * usage: mpirun -np <NTask> fftmem <Nmesh> [repeats, default 3] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <fastpm/libfastpm.h>

static long
status_kb(const char * key)
{
    FILE * f = fopen("/proc/self/status", "r");
    char line[256];
    long v = -1;
    size_t n = strlen(key);
    while(f && fgets(line, sizeof line, f)) {
        if(!strncmp(line, key, n) && line[n] == ':') { v = atol(line + n + 1); break; }
    }
    if(f) fclose(f);
    return v;
}

static int
reset_peak(void)
{
    FILE * f = fopen("/proc/self/clear_refs", "w");
    if(!f) return 0;
    int ok = fputs("5", f) >= 0;
    return (fclose(f) == 0) && ok;
}

static void
report(const char * what, long extra_kb, double mesh_kb, MPI_Comm comm)
{
    double x = extra_kb, mx, sum;
    MPI_Allreduce(&x, &mx, 1, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(&x, &sum, 1, MPI_DOUBLE, MPI_SUM, comm);
    int ntask, rank;
    MPI_Comm_size(comm, &ntask);
    MPI_Comm_rank(comm, &rank);
    if(rank == 0)
        printf("  %-14s extra per rank: max %10.0f kB, mean %10.0f kB = %.4f of the local mesh (max %.4f); all ranks %.3f GB\n",
            what, mx, sum / ntask, sum / ntask / mesh_kb, mx / mesh_kb, sum * 1024. / 1e9);
}

int
main(int argc, char * argv[])
{
    MPI_Init(&argc, &argv);
    libfastpm_init();
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, ntask;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ntask);
    if(argc < 2) {
        if(rank == 0) fprintf(stderr, "usage: fftmem <Nmesh> [repeats]\n");
        MPI_Abort(comm, 1);
    }
    int nmesh = atoi(argv[1]);
    int nrep = argc > 2 ? atoi(argv[2]) : 3;

    PM * pm = fastpm_create_pm(nmesh, 0, 1, 1.0, comm);
    FastPMFloat * a = pm_alloc(pm);      /* zero-filled by pm_alloc: resident */
    ptrdiff_t i;
    for(i = 0; i < (ptrdiff_t) pm_allocsize(pm); i ++) a[i] = (i % 7) * 0.1;
    double mesh_kb = pm_allocsize(pm) * sizeof(FastPMFloat) / 1024.;
    int ok = reset_peak();
    int allok;
    MPI_Allreduce(&ok, &allok, 1, MPI_INT, MPI_MIN, comm);
    if(rank == 0) {
        printf("fftmem: Nmesh %d, %d ranks, process grid %d x %d, local mesh %.0f kB per rank (%.3f GB in all), "
               "FFT precision %d bytes, peak reset %s\n", nmesh, ntask, pm_nproc(pm)[0], pm_nproc(pm)[1], mesh_kb,
               mesh_kb * 1024. * ntask / 1e9, (int) sizeof(FastPMFloat), allok ? "works" : "FAILED (results invalid)");
    }
    int r;
    for(r = 0; r < nrep; r ++) {
        if(rank == 0) printf(" repeat %d\n", r);
        MPI_Barrier(comm);
        reset_peak();
        long r0 = status_kb("VmRSS");
        pm_r2c_inplace(pm, a);
        long h1 = status_kb("VmHWM");
        MPI_Barrier(comm);
        reset_peak();
        long r1 = status_kb("VmRSS");
        pm_c2r(pm, a);
        long h2 = status_kb("VmHWM");
        report("pm_r2c_inplace", h1 - r0, mesh_kb, comm);
        report("pm_c2r", h2 - r1, mesh_kb, comm);
    }
    pm_free(pm, a);
    fastpm_free_pm(pm);
    libfastpm_cleanup();
    MPI_Finalize();
    return 0;
}
