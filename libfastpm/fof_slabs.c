/* The local friends-of-friends of fastpm_fof_execute (fof.c) on threads.
 *
 * kdcount's kd_fof runs on one thread. Here a rank's particles (local and ghosts, the active ones of the tree) are cut
 * into slabs along one axis, at about equal particle counts (a cluster's dense core, where kd_fof spends most of its
 * time, then spans several slabs; each slab is at least 4 linking lengths wide); each slab gets its own kd-tree and
 * kd_fof, the slabs spread over threads (on one thread too, so that only the slabs in hand have trees: about 1/8 of
 * the rank's particles). Groups that cross a cut are then joined: an edge (a pair closer than the
 * linking length) between two slabs crosses one cut and has both ends within one linking length of it, so a kd_fof on
 * the particles near each cut (one layer per cut, the layers on threads) finds every such edge. The groups are exactly
 * those of the single tree (FOF groups are the connected components of the edges; no edge is lost or added).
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
#include <sys/mman.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <kdcount/kdtree.h>

#include <fastpm/libfastpm.h>
#include <fastpm/logging.h>

#include "fof_slabs.h"
#include "fof_kdfast.h"

#ifndef SLABS_PER_THREAD
#define SLABS_PER_THREAD 8          /* slabs per thread: several, so that dynamic scheduling evens out dense slabs */
#endif
#define SLAB_MIN_WIDTH_LL 4.0       /* slab width >= 4 linking lengths (> 2: a particle is near one cut at most) */
#ifndef SLAB_MIN_PARTICLES
#define SLAB_MIN_PARTICLES 50000    /* fewer particles in the tree: one tree, no threads (tests set it lower) */
#endif

/* a node allocator per tree: blocks mapped with mmap and unmapped together, so the memory goes back to the system
 * at once (malloc keeps freed blocks of a thread's arena, which raised the peak of the busiest rank by 20-30% at
 * 512^3 with equal-width slabs) */
typedef struct SlabArena {
    struct SlabArena * prev;
    size_t used;
    size_t size;
    size_t mapped;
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
        size_t bytes = sizeof(SlabArena) + n;
        void * m = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if(m == MAP_FAILED) {
            fprintf(stderr, "fof_slabs: out of memory (%zu bytes for kd-tree nodes)\n", n);
            abort();
        }
        SlabArena * b = (SlabArena *) m;
        b->prev = a;
        b->used = 0;
        b->size = n;
        b->mapped = bytes;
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
        munmap(a, a->mapped);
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

/* Canonical roots on nth threads. The result is unique (every group's smallest index, the tree flat), so any order
 * that computes it gives the same head. Four passes, each on the threads, with atomic loads and stores of the entries:
 *  1. every index to its current root (a walk up the tree; the walks of others only shorten paths, and a root is an
 *     entry equal to its index or, once marked, negative); a root marks itself with -1 - r;
 *  2. every member i lowers its root's value to the smallest member: atomic maximum of -1 - i (members' entries, the
 *     root's index, are not written in this pass);
 *  3. every member takes -1 - (its root's value);
 *  4. every root (still negative) takes -1 - (its value). */
static inline ptrdiff_t cr_load(const ptrdiff_t * a) { return __atomic_load_n(a, __ATOMIC_RELAXED); }
static inline void cr_store(ptrdiff_t * a, ptrdiff_t v) { __atomic_store_n(a, v, __ATOMIC_RELAXED); }

void
fastpm_fof_canonical_roots_threads(ptrdiff_t * head, ptrdiff_t n, int nth)
{
    /* four passes: slower than the one-thread loop on 2 threads, faster from 4 (20 million entries, random forests:
     * 0.14 s on one thread, 0.21 on 2, 0.11 on 4, 0.06 on 8; scratchpad crtest.c, same head every time) */
    if(nth < 4) { fastpm_fof_canonical_roots(head, n); return; }
    ptrdiff_t i;
#pragma omp parallel for schedule(static) num_threads(nth)
    for(i = 0; i < n; i ++) {
        ptrdiff_t x = i, h;
        while((h = cr_load(&head[x])) >= 0 && h != x) x = h;
        if(x == i) cr_store(&head[i], -1 - i);
        else cr_store(&head[i], x);
    }
#pragma omp parallel for schedule(static) num_threads(nth)
    for(i = 0; i < n; i ++) {
        ptrdiff_t r = cr_load(&head[i]);
        if(r < 0) continue;
        ptrdiff_t want = -1 - i, cur = cr_load(&head[r]);
        while(want > cur && !__atomic_compare_exchange_n(&head[r], &cur, want, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    }
#pragma omp parallel for schedule(static) num_threads(nth)
    for(i = 0; i < n; i ++) {
        ptrdiff_t r = cr_load(&head[i]);
        if(r >= 0) cr_store(&head[i], -1 - cr_load(&head[r]));
    }
#pragma omp parallel for schedule(static) num_threads(nth)
    for(i = 0; i < n; i ++) {
        ptrdiff_t v = cr_load(&head[i]);
        if(v < 0) cr_store(&head[i], -1 - v);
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

/* slab s holds cuts[s] <= z < cuts[s + 1] (cuts[0] = z0, cuts[S] = z1); values outside go to the end slabs */
static inline int
slab_find(double z, const double * cuts, int S)
{
    int lo = 0, hi = S - 1;
    while(lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if(cuts[mid] <= z) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

/* cuts at about equal particle counts, so that a dense region (a cluster's core, whose FOF costs the most) is shared by
 * several slabs: a histogram along axis with bins of width ll (at least S, at most 2^22 bins); a cut at the first bin
 * edge where the count reaches j n / S, unless it would leave a slab narrower than minw. Returns the number of slabs. */
static int
slab_cuts(KDArray * in, const ptrdiff_t * ind, ptrdiff_t n, int axis, double z0, double z1, int S, double ll,
          double minw, double * cuts)
{
    double ext = z1 - z0;
    double fb = ceil(ext / ll);
    ptrdiff_t NB = fb > (double) (1 << 22) ? (1 << 22) : (ptrdiff_t) fb;
    if(NB < S) NB = S;
    double bscale = NB / ext;
    ptrdiff_t * h = calloc(NB, sizeof(ptrdiff_t));
    ptrdiff_t k, b;
    for(k = 0; k < n; k ++) {
        double f = floor((kd_array_get(in, ind[k], axis) - z0) * bscale);
        b = f < 0 ? 0 : (f >= NB ? NB - 1 : (ptrdiff_t) f);
        h[b] ++;
    }
    int m = 0, j = 1;
    double last = z0;
    ptrdiff_t cum = 0;
    cuts[m ++] = z0;
    for(b = 0; b < NB - 1 && j < S; b ++) {
        cum += h[b];
        if((double) cum * S < (double) j * n) continue;
        double edge = z0 + (b + 1) / bscale;
        if(edge - last >= minw && z1 - edge >= minw) {
            cuts[m ++] = edge;
            last = edge;
        }
        while(j < S && (double) cum * S >= (double) j * n) j ++;
    }
    cuts[m] = z1;
    free(h);
    return m;
}

static double
wtime(void)
{
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return MPI_Wtime();
#endif
}

/* the FOF of one tree, by the environment variable FASTPM_FOF_KERNEL (all give kdcount's kd_fof groups):
 * unset: fof_kdslab.c (kd_build's tree rebuilt on a compact copy, then fof_kdfast.c's traversal; for float input, and
 * else as "kdtree"); "kdtree": kd_build, then fof_kdfast.c; "kdcount": kd_build, then kdcount's kd_fof. */
enum { SLAB_KERNEL_SLAB = 0, SLAB_KERNEL_KDTREE = 1, SLAB_KERNEL_KDCOUNT = 2 };

static void
slab_fof(KDTree * t, double ll, ptrdiff_t * head, int kernel)
{
    if(kernel == SLAB_KERNEL_SLAB && fastpm_kd_fof_slab(t, ll, head, NULL)) return;
    KDNode * root = kd_build(t);
    if(kernel == SLAB_KERNEL_KDCOUNT) kd_fof(root, ll, head);
    else fastpm_kd_fof(root, ll, head, FASTPM_KDFOF_ALL, NULL);
}

void
fastpm_fof_slabs(KDTree * tree, double ll, ptrdiff_t * head, int nthreads, int axis, FastPMFOFSlabStats * stats)
{
    const char * kname = getenv("FASTPM_FOF_KERNEL");
    int kernel = SLAB_KERNEL_SLAB;
    if(kname != NULL && strcmp(kname, "kdtree") == 0) kernel = SLAB_KERNEL_KDTREE;
    if(kname != NULL && strcmp(kname, "kdcount") == 0) kernel = SLAB_KERNEL_KDCOUNT;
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
    /* slabs on one thread too: then only the slab in hand has a tree (a tree of the whole rank cost 40 bytes a
     * particle at leaf 8 with kdcount's nodes; 512^3 test kdfast/t1) */
    int S = n >= SLAB_MIN_PARTICLES ? T * SLABS_PER_THREAD : 1;
    double minw = SLAB_MIN_WIDTH_LL * ll;
    int Smax = (int) floor((z1 - z0) / minw);
    if(S > Smax) S = Smax;
    double * cuts = NULL;
    double t0 = MPI_Wtime();
    if(S >= 2) {
        cuts = malloc(sizeof(double) * (S + 1));
        S = slab_cuts(in, ind, n, axis, z0, z1, S, ll, minw, cuts);
    }
    if(S < 2) {
        /* one tree */
        free(cuts);
        SlabArena * ar = NULL;
        KDTree t = *tree;
        t.malloc = slab_malloc;
        t.free = slab_free;
        t.userdata = &ar;
        double ts = MPI_Wtime();
        slab_fof(&t, ll, head, kernel);
        slab_release(ar);
        stats->threads = 1;
        stats->slabs = 1;
        stats->tsort = ts - t0;
        stats->tslabs = MPI_Wtime() - ts;
        stats->tslabmax = stats->tslabsum = stats->tslabs;
        return;
    }

    /* the active indices, grouped by slab in place (cycle leader): ind[st[s] .. st[s + 1]) are slab s. The counts on
     * the threads (each its own row of counts; integer sums, so the same counts). The counting pass also writes each
     * index's slab into the index's top bits (indices < 2^48, slabs < 2^14), so that the cycle leader reads the slab
     * from the entry in hand instead of fetching the position and searching the cuts again; it makes the same moves,
     * and the bits are cleared after it: the same ind. */
#define SLAB_TAG_SHIFT 48
    const ptrdiff_t tagmask = ((ptrdiff_t) 1 << SLAB_TAG_SHIFT) - 1;
    const int tagged = in->dims[0] <= tagmask && S < (1 << 14);
    ptrdiff_t * st = calloc(S + 1, sizeof(ptrdiff_t));
    ptrdiff_t * nx = malloc(sizeof(ptrdiff_t) * S);
    {
        ptrdiff_t * cnt = calloc((size_t) T * (S + 1), sizeof(ptrdiff_t));
#pragma omp parallel num_threads(T)
        {
            int th = 0;
#ifdef _OPENMP
            th = omp_get_thread_num();
#endif
            ptrdiff_t * c = cnt + (size_t) th * (S + 1);
            ptrdiff_t kk;
#pragma omp for schedule(static)
            for(kk = 0; kk < n; kk ++) {
                int b = slab_find(kd_array_get(in, ind[kk], axis), cuts, S);
                c[b + 1] ++;
                if(tagged) ind[kk] |= (ptrdiff_t) b << SLAB_TAG_SHIFT;
            }
        }
        int t2, s2;
        for(t2 = 0; t2 < T; t2 ++) for(s2 = 0; s2 <= S; s2 ++) st[s2] += cnt[(size_t) t2 * (S + 1) + s2];
        free(cnt);
    }
    int s;
    for(s = 0; s < S; s ++) st[s + 1] += st[s];
    for(s = 0; s < S; s ++) nx[s] = st[s];
    for(s = 0; s < S; s ++) {
        while(nx[s] < st[s + 1]) {
            ptrdiff_t v = ind[nx[s]];
            int b = tagged ? (int) (v >> SLAB_TAG_SHIFT) : slab_find(kd_array_get(in, v, axis), cuts, S);
            if(b == s) {
                nx[s] ++;
            } else {
                ind[nx[s]] = ind[nx[b]];
                ind[nx[b] ++] = v;
            }
        }
    }
    free(nx);
    if(tagged) {
#pragma omp parallel for schedule(static) num_threads(T)
        for(k = 0; k < n; k ++) ind[k] &= tagmask;
    }
#undef SLAB_TAG_SHIFT
    /* the densest slabs first (count / width; the counts are about equal), so that dynamic scheduling ends evenly */
    int * order = malloc(sizeof(int) * S);
    double * key = malloc(sizeof(double) * S);
    for(s = 0; s < S; s ++) {
        order[s] = s;
        key[s] = (double) (st[s + 1] - st[s]) * (st[s + 1] - st[s]) / (cuts[s + 1] - cuts[s]);
    }
    {
        int a, b;
        for(a = 1; a < S; a ++) {   /* insertion sort, S is small */
            int x = order[a];
            for(b = a; b > 0 && key[order[b - 1]] < key[x]; b --) order[b] = order[b - 1];
            order[b] = x;
        }
    }
    double t1 = MPI_Wtime();

    double * tsl = calloc(S, sizeof(double));
    int q;
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
    for(q = 0; q < S; q ++) {
        int sl = order[q];
        double tq = wtime();
        SlabArena * ar = NULL;
        KDTree t = *tree;
        t.ind = ind + st[sl];
        t.ind_size = st[sl + 1] - st[sl];
        t.malloc = slab_malloc;
        t.free = slab_free;
        t.userdata = &ar;
        if(t.ind_size > 0) slab_fof(&t, ll, head, kernel);
        slab_release(ar);
        tsl[sl] = wtime() - tq;
    }
    double t2 = MPI_Wtime();

    /* the particles within ll of a cut, in layers by cut: layer c holds those of cut c (cuts[c]; c = 0 is where the
     * last slab meets the first in a periodic box, and is empty without a box). An edge between two slabs crosses a
     * cut and has both ends in that cut's layer; a slab is wider than 2 ll, so a particle is in at most one layer. */
    double llb = ll * (1 + 1e-6);   /* a margin for rounding: an edge shorter than ll has both ends within llb */
    ptrdiff_t * lofs = calloc(S + 1, sizeof(ptrdiff_t));
    double * bx = NULL;
    ptrdiff_t * bidx = NULL;
    /* Two passes over the slabs, on the threads: count, then fill. Layer c holds the particles of slab c - 1 near cut c
     * (its upper edge), then those of slab c near cut c (its lower edge), each in slab order; layer 0 those of slab 0,
     * then those of slab S - 1. That is the order in which one thread filled the layers slab by slab, so each slab's
     * two parts have fixed offsets (wlo, whi) and are filled at once: the same arrays. */
    ptrdiff_t * nlo = calloc(S, sizeof(ptrdiff_t)), * nhi = calloc(S, sizeof(ptrdiff_t));
    ptrdiff_t * wlo = malloc(sizeof(ptrdiff_t) * S), * whi = malloc(sizeof(ptrdiff_t) * S);
    int pass;
    for(pass = 0; pass < 2; pass ++) {
        if(pass == 1) {
            for(s = 0; s < S; s ++) lofs[s + 1] = nlo[s] + nhi[(s + S - 1) % S];
            for(s = 0; s < S; s ++) lofs[s + 1] += lofs[s];
            for(s = 0; s < S; s ++) {
                wlo[s] = s == 0 ? lofs[0] : lofs[s] + nhi[s - 1];
                whi[s] = s + 1 < S ? lofs[s + 1] : lofs[0] + nlo[0];
            }
            bx = malloc(sizeof(double) * 3 * (lofs[S] + 1));
            bidx = malloc(sizeof(ptrdiff_t) * (lofs[S] + 1));
        }
        int s2;
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
        for(s2 = 0; s2 < S; s2 ++) {
            double lo = cuts[s2], hi = cuts[s2 + 1];
            int uselo = periodic || s2 > 0, usehi = periodic || s2 < S - 1;
            ptrdiff_t elo = pass ? wlo[s2] : 0, ehi = pass ? whi[s2] : 0, cl = 0, ch = 0, k2;
            for(k2 = st[s2]; k2 < st[s2 + 1]; k2 ++) {
                ptrdiff_t i = ind[k2];
                double z = kd_array_get(in, i, axis);
                ptrdiff_t e;
                if(uselo && z - lo < llb) { if(!pass) { cl ++; continue; } e = elo ++; }
                else if(usehi && hi - z < llb) { if(!pass) { ch ++; continue; } e = ehi ++; }
                else continue;
                int d;
                for(d = 0; d < 3; d ++) bx[3 * e + d] = kd_array_get(in, i, d);
                bidx[e] = i;
            }
            if(!pass) { nlo[s2] = cl; nhi[s2] = ch; }
        }
    }
    free(nlo); free(nhi); free(wlo); free(whi);
    ptrdiff_t nb = lofs[S];
    free(st);
    free(order);
    free(key);
    free(cuts);
    /* the layers on threads, the largest first; the joins afterwards on this thread */
    double * tly = calloc(S, sizeof(double));
    if(nb > 0) {
        ptrdiff_t * head2 = malloc(sizeof(ptrdiff_t) * nb);
        ptrdiff_t * bind = malloc(sizeof(ptrdiff_t) * nb);
        int * lorder = malloc(sizeof(int) * S);
        int c;
        for(c = 0; c < S; c ++) {
            lorder[c] = c;
            for(k = lofs[c]; k < lofs[c + 1]; k ++) bind[k] = k - lofs[c];
        }
        {
            int a, b;
            for(a = 1; a < S; a ++) {
                int x = lorder[a];
                ptrdiff_t nl = lofs[x + 1] - lofs[x];
                for(b = a; b > 0 && lofs[lorder[b - 1] + 1] - lofs[lorder[b - 1]] < nl; b --) lorder[b] = lorder[b - 1];
                lorder[b] = x;
            }
        }
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
        for(q = 0; q < S; q ++) {
            int cl = lorder[q];
            ptrdiff_t nl = lofs[cl + 1] - lofs[cl];
            if(nl == 0) continue;
            double tq = wtime();
            SlabArena * ar = NULL;
            KDTree tb = {0};
            tb.input.buffer = (char *) (bx + 3 * lofs[cl]);
            tb.input.dims[0] = nl;
            tb.input.dims[1] = 3;
            tb.input.strides[0] = 3 * sizeof(double);
            tb.input.strides[1] = sizeof(double);
            tb.input.elsize = sizeof(double);
            tb.input.cast = NULL;
            tb.ind = bind + lofs[cl];
            tb.ind_size = nl;
            tb.thresh = tree->thresh;
            tb.boxsize = tree->boxsize;
            tb.malloc = slab_malloc;
            tb.free = slab_free;
            tb.userdata = &ar;
            slab_fof(&tb, ll, head2 + lofs[cl], kernel);
            slab_release(ar);
            tly[cl] = wtime() - tq;
        }
        for(c = 0; c < S; c ++) {
            ptrdiff_t * h2 = head2 + lofs[c];
            const ptrdiff_t * bi = bidx + lofs[c];
            ptrdiff_t nl = lofs[c + 1] - lofs[c];
            for(k = 0; k < nl; k ++)
                if(h2[k] != k) uf_unite(head, bi[k], bi[h2[k]]);
        }
        free(lorder);
        free(bind);
        free(head2);
    }
    free(lofs);
    free(bidx);
    free(bx);
    double t3 = MPI_Wtime();

    stats->threads = T;
    stats->slabs = S;
    stats->nboundary = nb;
    stats->tsort = t1 - t0;
    stats->tslabs = t2 - t1;
    stats->tstitch = t3 - t2;
    for(s = 0; s < S; s ++) {
        stats->tslabsum += tsl[s];
        if(tsl[s] > stats->tslabmax) stats->tslabmax = tsl[s];
        if(tly[s] > stats->tlayermax) stats->tlayermax = tly[s];
    }
    free(tsl);
    free(tly);
}
