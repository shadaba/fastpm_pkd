/* The local friends-of-friends of fastpm_fof_execute (fof.c) on threads.
 *
 * kdcount's kd_fof runs on one thread. Here a rank's particles (local and ghosts, the active ones of the tree) are cut
 * into slabs along one axis; each slab gets its own kd-tree and kd_fof, the slabs spread over threads. Groups that
 * cross a slab boundary are then joined: an edge (a pair closer than the linking length) between two slabs has both
 * ends within one linking length of a boundary of their own slab, so one more kd_fof on just those particles finds
 * every such edge. The groups are exactly those of the single tree (FOF groups are the connected components of the
 * edges; no edge is lost or added).
 *
 * Group roots: kd_fof's root of a group depends on the order of the traversal. fastpm_fof_canonical_roots makes every
 * group's root its smallest index, in this path and in the single-tree path alike, so the result is the same for any
 * number of threads and slabs. (Halos are numbered in the order of their roots; this order differs from that of the
 * serial code without fof threads, which keeps kd_fof's roots.)
 *
 * Thread safety: each slab's tree has its own index range and node allocator (plain malloc: FastPM's memory stack is
 * not thread safe), and head is written only at the indices of the slab's particles. kdcount's kd_fof also stores
 * performance counters in a global struct (last_traverse); nothing reads them, and concurrent stores to them are
 * harmless. */
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <mpi.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <kdcount/kdtree.h>

#include <fastpm/libfastpm.h>
#include <fastpm/logging.h>

#include "fof_slabs.h"

#define SLABS_PER_THREAD 8          /* slabs per thread: several, so that dynamic scheduling evens out dense slabs */
#define SLAB_MIN_WIDTH_LL 4.0       /* slab width >= 4 linking lengths */
#define SLAB_MIN_PARTICLES 50000    /* fewer particles in the tree: one tree, no threads */

/* a node allocator per tree: blocks of plain malloc, released together */
typedef struct SlabArena {
    struct SlabArena * prev;
    size_t used;
    size_t size;
    size_t pad;
    char mem[];
} SlabArena;

static void *
slab_malloc(void * userdata, size_t size)
{
    SlabArena ** pa = (SlabArena **) userdata;
    SlabArena * a = *pa;
    size = (size + 15) & ~((size_t) 15);
    if(a == NULL || a->used + size > a->size) {
        size_t n = (size_t) 8 << 20;
        if(n < size) n = size;
        SlabArena * b = malloc(sizeof(SlabArena) + n);
        if(b == NULL) {
            fprintf(stderr, "fof_slabs: out of memory (%zu bytes for kd-tree nodes)\n", n);
            abort();
        }
        b->prev = a;
        b->used = 0;
        b->size = n;
        *pa = b;
        a = b;
    }
    void * r = a->mem + a->used;
    a->used += size;
    return r;
}

static void
slab_free(void * userdata, size_t size, void * ptr)
{
    /* released with the arena */
}

static void
slab_release(SlabArena * a)
{
    while(a) {
        SlabArena * p = a->prev;
        free(a);
        a = p;
    }
}

static inline ptrdiff_t
uf_find(ptrdiff_t * head, ptrdiff_t i)
{
    while(head[i] != i) {
        head[i] = head[head[i]];   /* path halving */
        i = head[i];
    }
    return i;
}

static inline void
uf_unite(ptrdiff_t * head, ptrdiff_t a, ptrdiff_t b)
{
    a = uf_find(head, a);
    b = uf_find(head, b);
    if(a == b) return;
    if(a < b) head[b] = a;
    else head[a] = b;
}

void
fastpm_fof_canonical_roots(ptrdiff_t * head, ptrdiff_t n)
{
    /* in increasing index, the first particle met of a group becomes its root; the later ones point to it */
    ptrdiff_t i;
    for(i = 0; i < n; i ++) {
        ptrdiff_t r = uf_find(head, i);
        if(r > i) {
            head[r] = i;
            head[i] = i;
        } else {
            head[i] = r;
        }
    }
}

int
fastpm_fof_thread_count(int nthreads, double load, MPI_Comm comm)
{
    if(nthreads >= 0) return nthreads;
    /* a budget of -nthreads cores per node, shared by the node's ranks in proportion to their load: every rank one,
     * then one more at a time to the rank with the most load per thread (ties: the lowest rank) */
    int budget = -nthreads;
    MPI_Comm node;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int m, r;
    MPI_Comm_size(node, &m);
    MPI_Comm_rank(node, &r);
    double * w = malloc(sizeof(double) * m);
    int * t = malloc(sizeof(int) * m);
    MPI_Allgather(&load, 1, MPI_DOUBLE, w, 1, MPI_DOUBLE, node);
    int k;
    for(k = 0; k < m; k ++) t[k] = 1;
    int left;
    for(left = budget - m; left > 0; left --) {
        int best = 0;
        for(k = 1; k < m; k ++)
            if(w[k] * t[best] > w[best] * t[k]) best = k;
        t[best] ++;
    }
    int T = t[r];
    free(t);
    free(w);
    MPI_Comm_free(&node);
    return T;
}

static inline int
slab_of(double z, double z0, double scale, int S)
{
    int s = (int) floor((z - z0) * scale);
    if(s < 0) s = 0;
    if(s >= S) s = S - 1;
    return s;
}

void
fastpm_fof_slabs(KDTree * tree, double ll, ptrdiff_t * head, int nthreads, int axis, FastPMFOFSlabStats * stats)
{
    memset(stats, 0, sizeof(stats[0]));
    ptrdiff_t n = tree->ind_size;
    ptrdiff_t * ind = tree->ind;
    KDArray * in = &tree->input;
    int periodic = tree->boxsize != NULL;
    ptrdiff_t k;

    /* the slab range: the box along axis, or the particles' extent without a box */
    double z0, z1;
    if(periodic) {
        z0 = 0;
        z1 = tree->boxsize[axis];
    } else {
        z0 = n > 0 ? kd_array_get(in, ind[0], axis) : 0;
        z1 = z0;
        for(k = 0; k < n; k ++) {
            double z = kd_array_get(in, ind[k], axis);
            if(z < z0) z0 = z;
            if(z > z1) z1 = z;
        }
        z1 += 1e-6 * (z1 - z0) + 1e-30;
    }
    int T = nthreads > 1 && n >= SLAB_MIN_PARTICLES ? nthreads : 1;
    int S = T * SLABS_PER_THREAD;
    int Smax = (int) floor((z1 - z0) / (SLAB_MIN_WIDTH_LL * ll));
    if(S > Smax) S = Smax;
    if(S < 2 || T < 2) {
        /* one tree */
        SlabArena * ar = NULL;
        KDTree t = *tree;
        t.malloc = slab_malloc;
        t.free = slab_free;
        t.userdata = &ar;
        double t0 = MPI_Wtime();
        KDNode * root = kd_build(&t);
        kd_fof(root, ll, head);
        slab_release(ar);
        stats->threads = 1;
        stats->slabs = 1;
        stats->tslabs = MPI_Wtime() - t0;
        return;
    }
    double scale = S / (z1 - z0);
    double w = (z1 - z0) / S;

    double t0 = MPI_Wtime();
    /* the active indices, grouped by slab in place (cycle leader): ind[st[s] .. st[s + 1]) are slab s */
    ptrdiff_t * st = calloc(S + 1, sizeof(ptrdiff_t));
    ptrdiff_t * nx = malloc(sizeof(ptrdiff_t) * S);
    for(k = 0; k < n; k ++) st[slab_of(kd_array_get(in, ind[k], axis), z0, scale, S) + 1] ++;
    int s;
    for(s = 0; s < S; s ++) st[s + 1] += st[s];
    for(s = 0; s < S; s ++) nx[s] = st[s];
    for(s = 0; s < S; s ++) {
        while(nx[s] < st[s + 1]) {
            ptrdiff_t v = ind[nx[s]];
            int b = slab_of(kd_array_get(in, v, axis), z0, scale, S);
            if(b == s) {
                nx[s] ++;
            } else {
                ind[nx[s]] = ind[nx[b]];
                ind[nx[b] ++] = v;
            }
        }
    }
    free(nx);
    /* the largest slabs first */
    int * order = malloc(sizeof(int) * S);
    for(s = 0; s < S; s ++) order[s] = s;
    {
        int a, b;
        for(a = 1; a < S; a ++) {   /* insertion sort, S is small */
            int x = order[a];
            ptrdiff_t nxs = st[x + 1] - st[x];
            for(b = a; b > 0 && st[order[b - 1] + 1] - st[order[b - 1]] < nxs; b --) order[b] = order[b - 1];
            order[b] = x;
        }
    }
    double t1 = MPI_Wtime();

    int q;
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
    for(q = 0; q < S; q ++) {
        int sl = order[q];
        SlabArena * ar = NULL;
        KDTree t = *tree;
        t.ind = ind + st[sl];
        t.ind_size = st[sl + 1] - st[sl];
        t.malloc = slab_malloc;
        t.free = slab_free;
        t.userdata = &ar;
        if(t.ind_size > 0) {
            KDNode * root = kd_build(&t);
            kd_fof(root, ll, head);
        }
        slab_release(ar);
    }
    free(order);
    double t2 = MPI_Wtime();

    /* the particles within ll of a boundary of their slab (both boundaries in a periodic box, where the last slab
     * meets the first; the outer two are not boundaries without a box) */
    ptrdiff_t nb = 0;
    int pass;
    double llb = ll * (1 + 1e-6);   /* a margin for rounding: an edge shorter than ll has both ends within llb */
    double * bx = NULL;
    ptrdiff_t * bidx = NULL;
    for(pass = 0; pass < 2; pass ++) {
        nb = 0;
        for(s = 0; s < S; s ++) {
            double lo = z0 + s * w, hi = z0 + (s + 1) * w;
            int uselo = periodic || s > 0, usehi = periodic || s < S - 1;
            for(k = st[s]; k < st[s + 1]; k ++) {
                ptrdiff_t i = ind[k];
                double z = kd_array_get(in, i, axis);
                if(!((uselo && z - lo < llb) || (usehi && hi - z < llb))) continue;
                if(pass == 1) {
                    int d;
                    for(d = 0; d < 3; d ++) bx[3 * nb + d] = kd_array_get(in, i, d);
                    bidx[nb] = i;
                }
                nb ++;
            }
        }
        if(pass == 0) {
            bx = malloc(sizeof(double) * 3 * (nb + 1));
            bidx = malloc(sizeof(ptrdiff_t) * (nb + 1));
        }
    }
    free(st);
    if(nb > 0) {
        ptrdiff_t * head2 = malloc(sizeof(ptrdiff_t) * nb);
        ptrdiff_t * bind = malloc(sizeof(ptrdiff_t) * nb);
        for(k = 0; k < nb; k ++) bind[k] = k;
        SlabArena * ar = NULL;
        KDTree tb = {0};
        tb.input.buffer = (char *) bx;
        tb.input.dims[0] = nb;
        tb.input.dims[1] = 3;
        tb.input.strides[0] = 3 * sizeof(double);
        tb.input.strides[1] = sizeof(double);
        tb.input.elsize = sizeof(double);
        tb.input.cast = NULL;
        tb.ind = bind;
        tb.ind_size = nb;
        tb.thresh = tree->thresh;
        tb.boxsize = tree->boxsize;
        tb.malloc = slab_malloc;
        tb.free = slab_free;
        tb.userdata = &ar;
        KDNode * root = kd_build(&tb);
        kd_fof(root, ll, head2);
        slab_release(ar);
        for(k = 0; k < nb; k ++)
            if(head2[k] != k) uf_unite(head, bidx[k], bidx[head2[k]]);
        free(bind);
        free(head2);
    }
    free(bidx);
    free(bx);
    double t3 = MPI_Wtime();

    stats->threads = T;
    stats->slabs = S;
    stats->nboundary = nb;
    stats->tsort = t1 - t0;
    stats->tslabs = t2 - t1;
    stats->tstitch = t3 - t2;
}
