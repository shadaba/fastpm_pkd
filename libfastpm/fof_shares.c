/* Thread shares of the local FOF from the cost measured at the previous call with the same linking length.
 *
 * fastpm_fof_thread_count shares a node's budget of FOF cores by particle count. A rank's FOF cost per particle
 * depends on its density (a cluster's core costs much more a particle than a void), which changes little from one
 * output to the next, so the slowest rank's local FOF is ~1.37 times the mean at 512^3 and 2048^3. Here each rank
 * keeps, for every linking length it has linked at, its last costs per particle: a, the serial part (the grouping
 * by slab and the stitch), and b, the slab FOFs' thread time; its next local FOF of n particles on T threads is
 * predicted to take n (a + b / T). The node's budget goes one thread at a time to the rank with the largest
 * prediction (ties: the lowest rank), every rank at least one. Without a record on every rank of the node (the first
 * call at a linking length) the shares are fastpm_fof_thread_count's. FASTPM_FOF_SHARE=count always uses
 * fastpm_fof_thread_count. The groups do not depend on the threads (fof_slabs.c), so neither do the halos.
 * Other threaded steps whose results do not depend on the threads use the same rule under a key of their own
 * (fastpm_fof_share_record_cost; the halo finder's SO step: a negative key). */
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "fof_slabs.h"

#define SHARE_KEYS 8

static struct {
    double ll;
    double a, b;        /* seconds a particle: serial, thread time */
    int used;
} share_hist[SHARE_KEYS];

static int
share_slot(double ll, int create)
{
    int k;
    for(k = 0; k < SHARE_KEYS; k ++) if(share_hist[k].used && share_hist[k].ll == ll) return k;
    if(!create) return -1;
    for(k = 0; k < SHARE_KEYS; k ++)
        if(!share_hist[k].used) {
            share_hist[k].ll = ll;
            share_hist[k].used = 1;
            return k;
        }
    return -1;
}

void
fastpm_fof_share_record_cost(double key, double n, double serial, double threadtime)
{
    int k = share_slot(key, 1);
    if(k < 0) return;
    share_hist[k].a = n > 0 ? serial / n : 0;
    share_hist[k].b = n > 0 ? threadtime / n : 0;
}

void
fastpm_fof_share_record(double ll, double n, const FastPMFOFSlabStats * st)
{
    fastpm_fof_share_record_cost(ll, n, st->tsort + st->tstitch, st->tslabsum);
}

int
fastpm_fof_share_threads(int nthreads, double ll, double n, MPI_Comm comm)
{
    const char * mode = getenv("FASTPM_FOF_SHARE");
    if(nthreads >= 0 || (mode != NULL && strcmp(mode, "count") == 0))
        return fastpm_fof_thread_count(nthreads, n, comm);
    int budget = -nthreads;
    MPI_Comm node;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int m, r;
    MPI_Comm_size(node, &m);
    MPI_Comm_rank(node, &r);
    int k = share_slot(ll, 0);
    double mine[4] = {n, k >= 0 ? share_hist[k].a : 0, k >= 0 ? share_hist[k].b : 0, k >= 0 ? 1 : 0};
    double * all = malloc(sizeof(double) * 4 * m);
    MPI_Allgather(mine, 4, MPI_DOUBLE, all, 4, MPI_DOUBLE, node);
    int j, have = 1;
    double na = 0, sa = 0, sb = 0;
    for(j = 0; j < m; j ++) {
        if(all[4 * j + 3] == 0) have = 0;
        if(all[4 * j + 1] + all[4 * j + 2] > 0) { na ++; sa += all[4 * j + 1]; sb += all[4 * j + 2]; }
    }
    /* without a cost on every rank of the node: fastpm_fof_thread_count's shares (loads n, the same comparison) */
    const int cost = have && na > 0;
    double * A = malloc(sizeof(double) * m), * B = malloc(sizeof(double) * m);
    int * t = malloc(sizeof(int) * m);
    for(j = 0; j < m; j ++) {
        double a = all[4 * j + 1], b = all[4 * j + 2];
        /* a rank without a cost (no particles last time) gets the node's mean cost a particle */
        if(a + b == 0 && na > 0) { a = sa / na; b = sb / na; }
        A[j] = cost ? all[4 * j] * a : 0;
        B[j] = cost ? all[4 * j] * b : all[4 * j];
        t[j] = 1;
    }
    int left;
    for(left = budget - m; left > 0; left --) {
        int best = 0;
        for(j = 1; j < m; j ++)
            if(cost ? A[j] + B[j] / t[j] > A[best] + B[best] / t[best] : B[j] * t[best] > B[best] * t[j]) best = j;
        t[best] ++;
    }
    int T = t[r];
    free(t);
    free(B);
    free(A);
    free(all);
    MPI_Comm_free(&node);
    return T;
}
