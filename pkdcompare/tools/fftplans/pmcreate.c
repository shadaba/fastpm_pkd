/* The cost of making a PM (fastpm_create_pm: the PFFT plans r2c, c2r and r2c in place, with PFFT_ESTIMATE |
 * PFFT_TUNE, which times the global transpositions while planning) and of freeing it, against one c2r on it. The halo
 * finder makes and frees its field mesh in every output's SO step, and one mesh per coarse level in the field step.
 *
 *   mpirun -np 16 pmcreate MB N1 [N2 ...]      (MB: the memory bound a rank in MB; 3 repetitions a size)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <fastpm/libfastpm.h>
#include <fastpm/logging.h>
#include "pmpfft.h"

int
main(int argc, char ** argv)
{
    MPI_Init(&argc, &argv);
    libfastpm_init();
    MPI_Comm comm = MPI_COMM_WORLD;
    int r, nt;
    MPI_Comm_rank(comm, &r);
    MPI_Comm_size(comm, &nt);
    if(argc < 3) {
        if(r == 0) fprintf(stderr, "usage: pmcreate MB N1 [N2 ...]\n");
        MPI_Abort(comm, 1);
    }
    libfastpm_set_memory_bound((size_t) atol(argv[1]) * 1024 * 1024);
    int a;
    for(a = 2; a < argc; a ++) {
        int N = atoi(argv[a]);
        double tc[3], tr[3], tf[3];
        int rep;
        for(rep = 0; rep < 3; rep ++) {
            MPI_Barrier(comm);
            double t0 = MPI_Wtime();
            PM * pm = fastpm_create_pm(N, 0, 1, 100.0, comm);
            MPI_Barrier(comm);
            double t1 = MPI_Wtime();
            FastPMFloat * x = pm_alloc(pm);
            memset(x, 0, sizeof(x[0]) * pm_allocsize(pm));
            MPI_Barrier(comm);
            double t2 = MPI_Wtime();
            pm_c2r(pm, x);
            MPI_Barrier(comm);
            double t3 = MPI_Wtime();
            pm_free(pm, x);
            fastpm_free_pm(pm);
            MPI_Barrier(comm);
            double t4 = MPI_Wtime();
            tc[rep] = t1 - t0; tr[rep] = t3 - t2; tf[rep] = t4 - t3;
        }
        if(r == 0)
            printf("pmcreate: N %d on %d ranks: create %.3f %.3f %.3f s; c2r %.3f %.3f %.3f s; free %.3f %.3f %.3f s\n",
                   N, nt, tc[0], tc[1], tc[2], tr[0], tr[1], tr[2], tf[0], tf[1], tf[2]);
    }
    libfastpm_cleanup();
    MPI_Finalize();
    return 0;
}
