#ifndef _FASTPM_FOF_H
#define _FASTPM_FOF_H

#define FASTPM_EVENT_HALO "HALO"
typedef struct FastPMFOFFinderPrivate FastPMFOFFinderPrivate;

typedef struct {
    int nmin;
    int periodic;
    int kdtree_thresh;

    FastPMStore * p;
    PM * pm;

    FastPMFOFFinderPrivate * priv;

    /* the local FOF on threads (libfastpm/fof_slabs.c): 0 as before (one thread); n > 0: n threads per rank;
     * n < 0: -n cores per node, shared by its ranks in proportion to their particles. With n != 0 every group's
     * root is its smallest index, so the result does not depend on the number of threads. */
    int nthreads;

    /* the merge's group tags of the local particles (unique over ranks), NULL for index + rank * (largest np);
     * a FOF on a part of a store passes the tags its particles have in the whole store, so that groups, their minid
     * and every order that depends on it are those of a mask on the whole store */
    const uint64_t * tags;

} FastPMFOFFinder;

/* threads of this rank for work of the given load: nthreads if >= 0; if < 0, -nthreads cores per node shared by the
 * node's ranks in proportion to load, every rank at least one (collective over comm; libfastpm/fof_slabs.c) */
int
fastpm_fof_thread_count(int nthreads, double load, MPI_Comm comm);

/* the same budget shared by the costs measured at the previous call with this key (libfastpm/fof_shares.c): a
 * linking length for the local FOF, a negative key for other steps; n: this call's particles */
int
fastpm_fof_share_threads(int nthreads, double key, double n, MPI_Comm comm);

/* record a call's cost under key: n particles, serial seconds, thread seconds */
void
fastpm_fof_share_record_cost(double key, double n, double serial, double threadtime);

/* linking length is in absolute units (aka not b, but b * mean_sep)*/
void
fastpm_fof_init(FastPMFOFFinder * finder,
                double max_linkinglength,
                FastPMStore * store, PM * pm);

/* create a halo catalog from the heap.
 * halos->name shall be set before this.
 *
 * if active is not NULL, only run fof on particles active[i] != 0.
 * returns ihalo to the halo id of each particle in p,
 * halos contains every halo that spans to the rank. primary halos
 * has mask[ihalo] == 1. use subsample to remove non-primary halos.
 *
 * halos is created on the heap, ownership transferred to the caller.
 * ihalo is created ho the stack, ownership transferred to the caller.
 * */
ptrdiff_t *
fastpm_fof_execute(FastPMFOFFinder * finder,
                   double linkinglength,
                   FastPMStore * halos,
                   FastPMParticleMaskType * active);

void
fastpm_fof_subsample_and_relabel(FastPMFOFFinder * finder,
    FastPMStore * halos,
    FastPMParticleMaskType * mask,
    ptrdiff_t * head);

void
fastpm_fof_destroy(FastPMFOFFinder * finder);

void
fastpm_fof_allocate_halos(FastPMStore * halos,
    size_t nhalos,
    FastPMStore * p,
    int include_q,
    MPI_Comm comm);

#endif
