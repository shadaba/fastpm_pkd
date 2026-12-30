#ifndef _FASTPM_FOF_SLABS_H
#define _FASTPM_FOF_SLABS_H
/* the local FOF of fastpm_fof_execute on threads (fof_slabs.c) */
#include <stddef.h>
#include <mpi.h>

struct KDTree;   /* kdcount/kdtree.h, which has no include guard */

typedef struct {
    int threads;            /* threads used */
    int slabs;              /* slabs (1: one tree) */
    ptrdiff_t nboundary;    /* particles within a linking length of a slab boundary */
    double tsort;           /* grouping the particles by slab */
    double tslabs;          /* trees and kd_fof of the slabs (on threads) */
    double tstitch;         /* the FOF of the boundary particles (by cut, on threads) and the joins */
    double tslabmax;        /* the longest slab (its tree and kd_fof) */
    double tslabsum;        /* all slabs together (thread time) */
    double tlayermax;       /* the longest layer of the stitch */
    double troots;          /* canonical roots (fof.c sets it) */
} FastPMFOFSlabStats;

/* link the active particles of tree (input, ind, boxsize and thresh set; not built; ind is reordered) at linking
 * length ll into head, on nthreads threads in slabs along axis. head[i] = i on entry for every index. On exit the
 * groups are those of kd_fof on the whole tree; roots are not canonical (fastpm_fof_canonical_roots). */
void
fastpm_fof_slabs(struct KDTree * tree, double ll, ptrdiff_t * head, int nthreads, int axis, FastPMFOFSlabStats * stats);

/* make head flat with every group's root its smallest index (head of n entries, union-find form on entry) */
void
fastpm_fof_canonical_roots(ptrdiff_t * head, ptrdiff_t n);

/* the same on nth threads: the same head (each group's smallest index is unique) */
void
fastpm_fof_canonical_roots_threads(ptrdiff_t * head, ptrdiff_t n, int nth);

/* threads of this rank: nthreads if >= 0; if < 0, a budget of -nthreads cores per node shared by the ranks of the
 * node in proportion to load (collective over comm) */
int
fastpm_fof_thread_count(int nthreads, double load, MPI_Comm comm);

/* threads of this rank for a local FOF of n particles at linking length ll: nthreads if >= 0; if < 0, the budget of
 * -nthreads cores per node shared by the costs measured at the previous call at ll (fof_shares.c; collective over
 * comm); fastpm_fof_share_record stores this call's costs (st from fastpm_fof_slabs) */
int
fastpm_fof_share_threads(int nthreads, double ll, double n, MPI_Comm comm);

void
fastpm_fof_share_record(double ll, double n, const FastPMFOFSlabStats * st);
#endif
