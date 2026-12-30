/* Are the PFFT plans of a PM the same from one creation to the next? fastpm_create_pm plans with PFFT_ESTIMATE |
 * PFFT_TUNE; with PFFT_TUNE the serial transforms are planned in place and out of place, timed, and the faster kept
 * (pfft kernel/sertrafo.c), and in-place and out-of-place plans need not give the same bits. The halo finder makes its
 * coarse field meshes anew in every output. This makes a transposed PM REP times per size, transforms the same input
 * (c2r of a fixed k-space field, r2c in place of a fixed real field) and prints a hash of each result.
 *
 * With PMTUNE_SHIFT=1 every creation is preceded by a held malloc of 16 (rep + 1) bytes and one of 1 MB + 16 rep, so
 * that the PM's small arrays (below fastpm_memory's mmap threshold: plain malloc) start at other alignments.
 *
 *   mpirun -np 16 pmtune MB REP N1 [N2 ...]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <mpi.h>
#include <fastpm/libfastpm.h>
#include <fastpm/logging.h>
#include "pmpfft.h"

static uint64_t mix(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x; }
static double val(uint64_t i) { return (mix(i + 1) >> 11) * (1.0 / 9007199254740992.0) - 0.5; }

/* FNV-1a of this rank's bytes, then the ranks' hashes combined in rank order */
static uint64_t hash(const void * p, size_t n, MPI_Comm comm) {
    const unsigned char * b = p;
    uint64_t h = 1469598103934665603ULL;
    size_t i;
    for(i = 0; i < n; i ++) { h ^= b[i]; h *= 1099511628211ULL; }
    int nt, r;
    MPI_Comm_size(comm, &nt);
    uint64_t * all = malloc(sizeof(uint64_t) * nt);
    MPI_Allgather(&h, 1, MPI_UINT64_T, all, 1, MPI_UINT64_T, comm);
    uint64_t g = 1469598103934665603ULL;
    for(r = 0; r < nt; r ++) { g ^= all[r]; g *= 1099511628211ULL; }
    free(all);
    return g;
}

int
main(int argc, char ** argv)
{
    MPI_Init(&argc, &argv);
    libfastpm_init();
    MPI_Comm comm = MPI_COMM_WORLD;
    int r;
    MPI_Comm_rank(comm, &r);
    if(argc < 4) {
        if(r == 0) fprintf(stderr, "usage: pmtune MB REP N1 [N2 ...]\n");
        MPI_Abort(comm, 1);
    }
    /* MB 0: unbounded (floating) memory, as production: below 16 MB a PM array is a plain malloc */
    if(atol(argv[1]) > 0) libfastpm_set_memory_bound((size_t) atol(argv[1]) * 1024 * 1024);
    int REP = atoi(argv[2]);
    int a;
    for(a = 3; a < argc; a ++) {
        int N = atoi(argv[a]);
        uint64_t hc[64], hr[64];
        int rep, nc = 0, nr = 0;
        const char * sh = getenv("PMTUNE_SHIFT");
        void * hold[2 * 64];
        int nhold = 0;
        for(rep = 0; rep < REP && rep < 64; rep ++) {
            if(sh && atoi(sh) > 0) {
                hold[nhold ++] = malloc(16 * (rep + 1));
                hold[nhold ++] = malloc((1 << 20) + 16 * rep);
            }
            PM * pm = fastpm_create_pm(N, 0, 1, 100.0, comm);
            if(r == 0 && sh) {
                FastPMFloat * probe = pm_alloc(pm);
                printf("pmtune: N %d rep %d: a PM array at %% 64 = %d\n", N, rep, (int) ((uintptr_t) probe % 64));
                pm_free(pm, probe);
            }
            FastPMFloat * x = pm_alloc(pm);
            /* c2r of a fixed field: the value of each mode from its global index (hermitian symmetry is not needed
             * for the bits to be comparable) */
            memset(x, 0, sizeof(x[0]) * pm_allocsize(pm));
            PMKIter kiter;
            for(pm_kiter_init(pm, &kiter); !pm_kiter_stop(&kiter); pm_kiter_next(&kiter)) {
                uint64_t g = ((uint64_t) kiter.iabs[0] * N + kiter.iabs[1]) * (N / 2 + 1) + kiter.iabs[2];
                x[kiter.ind] = val(2 * g);
                x[kiter.ind + 1] = val(2 * g + 1);
            }
            pm_c2r(pm, x);
            /* the real cells only (the padding is not part of the result) */
            size_t nloc = pm->IRegion.size[0] * pm->IRegion.size[1] * pm->IRegion.size[2];
            FastPMFloat * y = malloc(sizeof(y[0]) * (nloc + 1));
            PMXIter xiter;
            size_t k = 0;
            for(pm_xiter_init(pm, &xiter); !pm_xiter_stop(&xiter); pm_xiter_next(&xiter)) y[k ++] = x[xiter.ind];
            hc[rep] = hash(y, sizeof(y[0]) * k, comm);
            /* r2c in place of a fixed real field */
            memset(x, 0, sizeof(x[0]) * pm_allocsize(pm));
            for(pm_xiter_init(pm, &xiter); !pm_xiter_stop(&xiter); pm_xiter_next(&xiter)) {
                uint64_t g = ((uint64_t) xiter.iabs[0] * N + xiter.iabs[1]) * N + xiter.iabs[2];
                x[xiter.ind] = val(g);
            }
            pm_r2c(pm, x, x);
            size_t nk = 0;
            FastPMFloat * z = malloc(sizeof(z[0]) * 2 * (pm_allocsize(pm) / 2 + 1));
            for(pm_kiter_init(pm, &kiter); !pm_kiter_stop(&kiter); pm_kiter_next(&kiter)) {
                z[nk ++] = x[kiter.ind]; z[nk ++] = x[kiter.ind + 1];
            }
            hr[rep] = hash(z, sizeof(z[0]) * nk, comm);
            free(y); free(z);
            pm_free(pm, x);
            fastpm_free_pm(pm);
            int j;
            for(j = 0; j < rep && hc[j] != hc[rep]; j ++);
            if(j == rep) nc ++;
            for(j = 0; j < rep && hr[j] != hr[rep]; j ++);
            if(j == rep) nr ++;
        }
        while(nhold > 0) free(hold[-- nhold]);
        if(r == 0) {
            printf("pmtune: N %d, %d creations: %d distinct c2r results, %d distinct r2c results;", N, REP, nc, nr);
            for(rep = 0; rep < REP && rep < 64; rep ++) printf(" %04llx/%04llx", (unsigned long long) (hc[rep] & 0xffff),
                                                                  (unsigned long long) (hr[rep] & 0xffff));
            printf("\n");
        }
    }
    libfastpm_cleanup();
    MPI_Finalize();
    return 0;
}
