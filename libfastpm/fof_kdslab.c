/* The FOF of fof_kdfast.c (its TREE traversal with all the shortcuts, FASTPM_KDFOF_ALL) on a compact copy of the
 * particles, for the slab trees of fof_slabs.c:
 *
 *  - kd_build's tree, built here with kd_build's rules (the middle of the hinted box along its longest side, then the
 *    median of three, then the middle of the tight box), so that tree->ind ends in kd_build's order and the nodes
 *    hold the same particles;
 *  - the positions copied once in tree order (12 bytes a particle) and moved with ind during the build, so that the
 *    build and the pair loops read them in order instead of through ind;
 *  - 40-byte nodes (kdcount's take 112): float bounds, which hold the bounds exactly, because every bound of a node
 *    is a coordinate of one of its particles; the left child next to its parent, the right one by index;
 *  - the union-find over tree order (4 bytes a particle), copied out to head at the end.
 *
 * The distances are kd_fof's (double, from the same values, kdcount's periodic difference, the terms in the same
 * order), so the groups are kd_fof's. The memory (positions, union-find, nodes) is mapped for each call and unmapped
 * at its end; the node array is reserved for the most nodes a tree can have (2n - 1) and only the pages used are
 * touched.
 *
 * The input must be float, or double values that are all exactly floats (the stitch layers of fof_slabs.c); for
 * other input fastpm_kd_fof_slab returns 0 and does nothing, and the caller uses kd_build and fastpm_kd_fof. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>
#include <kdcount/kdtree.h>

#include "fof_kdfast.h"

#define F_CONN 1    /* node smaller than ll: connect() joined its particles; never opened by the traversal */
#define F_ONE  2    /* all the node's particles are in one group (stays so: groups only grow) */

typedef struct {
    float min[3], max[3];
    int32_t start, size;
    int32_t right;      /* the right child; the left child is the next node (pre-order); -1 for a leaf */
    int32_t flag;
} PNode;

typedef struct {
    PNode * node;
    int32_t nnode;
    float * x;          /* positions in tree order */
    int32_t * h;        /* union-find over tree order; a root is the first of its group in tree order */
    ptrdiff_t * ind;    /* tree order -> particle: the caller's ind, permuted as kd_build permutes it */
    int thresh;
    int periodic;
    double box[3], half[3];
    double ll2;
    FastPMKDFofStats st;
} PT;

/* ---- the tree: kd_build's ---- */

/* kd_build_update_min_max */
static void
tight(const PT * t, int32_t start, int32_t size, double * min, double * max)
{
    const float * x = t->x + 3 * (ptrdiff_t) start;
    int d;
    for(d = 0; d < 3; d ++) min[d] = max[d] = x[d];
    int32_t i;
    for(i = 1; i < size; i ++)
        for(d = 0; d < 3; d ++) {
            double v = x[3 * (ptrdiff_t) i + d];
            if(max[d] < v) max[d] = v;
            if(min[d] > v) min[d] = v;
        }
}

/* kd_build_pivot, moving the positions with ind */
static int32_t
pivot(PT * t, int32_t start, int32_t size, int dim, double split)
{
    float * x = t->x;
    ptrdiff_t * ind = t->ind;
    ptrdiff_t p = start, q = (ptrdiff_t) start + size - 1;
    while(p <= q) {
        if(x[3 * p + dim] < split) {
            p ++;
        } else if(x[3 * q + dim] >= split) {
            q --;
        } else {
            float a0 = x[3 * p], a1 = x[3 * p + 1], a2 = x[3 * p + 2];
            x[3 * p] = x[3 * q];
            x[3 * p + 1] = x[3 * q + 1];
            x[3 * p + 2] = x[3 * q + 2];
            x[3 * q] = a0;
            x[3 * q + 1] = a1;
            x[3 * q + 2] = a2;
            ptrdiff_t s = ind[p];
            ind[p] = ind[q];
            ind[q] = s;
            p ++;
            q --;
        }
    }
    return (int32_t) p;
}

/* kd_build_find_longest_dim */
static int
longest(const double * min, const double * max)
{
    double l = max[0] - min[0];
    int dim = 0, d;
    for(d = 1; d < 3; d ++) {
        double tmp = max[d] - min[d];
        if(tmp > l) {
            dim = d;
            l = tmp;
        }
    }
    return dim;
}

/* kd_build_split: node k holds [start, start + size) */
static void
build(PT * t, int32_t k, int32_t start, int32_t size, const double * minhint, const double * maxhint)
{
    PNode * nd = &t->node[k];
    nd->start = start;
    nd->size = size;
    nd->right = -1;
    nd->flag = 0;
    double min[3], max[3];
    int d;
    if(size <= t->thresh) {
        tight(t, start, size, min, max);
    } else {
        for(d = 0; d < 3; d ++) {
            min[d] = minhint[d];
            max[d] = maxhint[d];
        }
        int dim = longest(min, max);
        double split = (max[dim] + min[dim]) * 0.5;
        int32_t p = pivot(t, start, size, dim, split);
        if(p == start || p == start + size) {
            /* the median of three samples (a poor split moves nothing, so these are kd_build's samples) */
            const float * x = t->x;
            double a = x[3 * (ptrdiff_t) start + dim];
            double b = x[3 * ((ptrdiff_t) start + size / 2) + dim];
            double c = x[3 * ((ptrdiff_t) start + size - 1) + dim];
            split = fmax(fmin(a, b), fmin(fmax(a, b), c));
            p = pivot(t, start, size, dim, split);
        }
        if(p == start || p == start + size) {
            tight(t, start, size, min, max);
            dim = longest(min, max);
            split = (max[dim] + min[dim]) * 0.5;
            p = pivot(t, start, size, dim, split);
        }
        if(!(p == start || p == start + size)) {
            double mid[3];
            int32_t l = t->nnode ++;
            for(d = 0; d < 3; d ++) mid[d] = max[d];
            mid[dim] = split;
            build(t, l, start, p - start, min, mid);
            int32_t r = t->nnode ++;
            for(d = 0; d < 3; d ++) mid[d] = min[d];
            mid[dim] = split;
            build(t, r, p, start + size - p, mid, max);
            nd = &t->node[k];
            nd->right = r;
            const PNode * a = &t->node[l], * b = &t->node[r];
            for(d = 0; d < 3; d ++) {
                nd->min[d] = a->min[d] < b->min[d] ? a->min[d] : b->min[d];
                nd->max[d] = a->max[d] > b->max[d] ? a->max[d] : b->max[d];
            }
            return;
        }
        /* cannot be split (all the particles are very close): a leaf; min and max are tight here */
    }
    for(d = 0; d < 3; d ++) {
        nd->min[d] = (float) min[d];
        nd->max[d] = (float) max[d];
    }
}

/* ---- the FOF: fof_kdfast.c's TREE traversal ---- */

static inline int32_t
find(int32_t * h, int32_t i)
{
    while(h[i] != i) {
        h[i] = h[h[i]];   /* path halving */
        i = h[i];
    }
    return i;
}

static inline void
unite(PT * t, int32_t a, int32_t b)
{
    int32_t * h = t->h;
    if(h[a] == h[b]) return;
    a = find(h, a);
    b = find(h, b);
    if(a == b) return;
    if(a < b) h[b] = a;
    else h[a] = b;
    t->st.unions ++;
}

/* kd_enum_check's distance: dx = b - a, kd_realdiff, summed over d in order */
static inline double
dist2(const PT * t, const float * a, const float * b)
{
    double r2 = 0;
    int d;
    for(d = 0; d < 3; d ++) {
        double dx = (double) b[d] - (double) a[d];
        if(dx < 0) dx = -dx;
        if(t->periodic && dx > t->half[d]) dx = t->box[d] - dx;
        r2 += dx * dx;
    }
    return r2;
}

/* kd_realminmax */
static inline void
realminmax(const PT * t, double min, double max, double * realmin, double * realmax, int d)
{
    if(t->periodic) {
        double full = t->box[d];
        double half = full * 0.5;
        if(max <= 0 || min >= 0) {
            min = fabs(min);
            max = fabs(max);
            if(min > max) {
                double s = min;
                min = max;
                max = s;
            }
            if(max < half) {
                *realmin = min;
                *realmax = max;
            } else if(min > half) {
                *realmax = full - min;
                *realmin = full - max;
            } else {
                *realmax = half;
                *realmin = fmin(min, full - max);
            }
        } else {
            min = -min;
            if(min > max) max = min;
            if(max > half) max = half;
            *realmax = max;
            *realmin = 0;
        }
    } else {
        if(max <= 0 || min >= 0) {
            min = fabs(min);
            max = fabs(max);
            if(min < max) {
                *realmin = min;
                *realmax = max;
            } else {
                *realmin = max;
                *realmax = min;
            }
        } else {
            min = fabs(min);
            max = fabs(max);
            *realmax = fmax(max, min);
            *realmin = 0;
        }
    }
}

static inline void
box2(const PT * t, const PNode * n0, const PNode * n1, double * dmin, double * dmax)
{
    double distmin = 0, distmax = 0;
    int d;
    for(d = 0; d < 3; d ++) {
        double realmin, realmax;
        realminmax(t, (double) n0->min[d] - (double) n1->max[d], (double) n0->max[d] - (double) n1->min[d],
                   &realmin, &realmax, d);
        distmin += realmin * realmin;
        distmax += realmax * realmax;
    }
    *dmin = distmin;
    *dmax = distmax;
}

static inline const float *
pos(const PT * t, int32_t i)
{
    return t->x + 3 * (ptrdiff_t) i;
}

/* kd_fof's connect: a node whose box diagonal (not periodic) is within ll joins its particles */
static void
connect(PT * t, int32_t k, int parent_connected)
{
    PNode * n = &t->node[k];
    int c = parent_connected;
    if(!c) {
        double dd = 0;
        int d;
        for(d = 0; d < 3; d ++) {
            double dx = (double) n->max[d] - (double) n->min[d];
            dd += dx * dx;
        }
        if(dd <= t->ll2) {
            int32_t i;
            for(i = n->start + 1; i < n->start + n->size; i ++) t->h[i] = n->start;
            c = 1;
        }
    }
    n->flag = c ? (F_CONN | F_ONE) : 0;
    if(n->right >= 0) {
        connect(t, k + 1, c);
        connect(t, n->right, c);
    }
}

/* whether all of the node's particles are in one group: the flag, a leaf's particles, or an internal node's two
 * children flagged and in the same group; the flag is kept once true */
static int
one_node(PT * t, int32_t k)
{
    PNode * n = &t->node[k];
    if(n->flag & F_ONE) return 1;
    if(n->right < 0) {
        t->st.onechecks ++;
        int32_t r = find(t->h, n->start), j;
        for(j = n->start + 1; j < n->start + n->size; j ++)
            if(find(t->h, j) != r) return 0;
        n->flag |= F_ONE;
        return 1;
    }
    const PNode * a = &t->node[k + 1], * b = &t->node[n->right];
    if((a->flag & F_ONE) && (b->flag & F_ONE) && find(t->h, a->start) == find(t->h, b->start)) {
        n->flag |= F_ONE;
        return 1;
    }
    return 0;
}

/* all pairs between two disjoint nodes */
static void
pairs_cross(PT * t, const PNode * n0, const PNode * n1)
{
    t->st.all_pairs ++;
    t->st.dist += (ptrdiff_t) n0->size * n1->size;
    const float * p0 = pos(t, n0->start), * p1 = pos(t, n1->start);
    const double ll2 = t->ll2;
    int32_t a, b;
    for(a = 0; a < n0->size; a ++)
        for(b = 0; b < n1->size; b ++)
            if(dist2(t, p0 + 3 * a, p1 + 3 * b) <= ll2) unite(t, n0->start + a, n1->start + b);
}

/* the pairs within a leaf */
static void
pairs_self(PT * t, const PNode * n)
{
    t->st.all_pairs ++;
    t->st.dist += (ptrdiff_t) n->size * (n->size - 1) / 2;
    const float * p = pos(t, n->start);
    const double ll2 = t->ll2;
    int32_t a, b;
    for(a = 0; a < n->size; a ++)
        for(b = a + 1; b < n->size; b ++)
            if(dist2(t, p + 3 * a, p + 3 * b) <= ll2) unite(t, n->start + a, n->start + b);
}

/* an edge between two subtrees that are each in one group: the first found joins them; returns whether found */
static int
find_edge(PT * t, int32_t k0, int32_t k1)
{
    t->st.visits ++;
    const PNode * n0 = &t->node[k0], * n1 = &t->node[k1];
    double dmin, dmax;
    box2(t, n0, n1, &dmin, &dmax);
    if(dmin > t->ll2 * 1.00001) return 0;
    if(dmax < t->ll2) {
        /* every pair is closer than ll: try the first (rounding: search below if not) */
        t->st.dist ++;
        if(dist2(t, pos(t, n0->start), pos(t, n1->start)) <= t->ll2) {
            unite(t, n0->start, n1->start);
            return 1;
        }
    }
    int c0 = n0->right >= 0, c1 = n1->right >= 0;
    if(c0 || c1) {
        int open1 = c1 && (!c0 || n1->size > n0->size);
        if(open1) return find_edge(t, k0, k1 + 1) || find_edge(t, k0, n1->right);
        return find_edge(t, k0 + 1, k1) || find_edge(t, n0->right, k1);
    }
    const float * p0 = pos(t, n0->start), * p1 = pos(t, n1->start);
    int32_t a, b;
    for(a = 0; a < n0->size; a ++)
        for(b = 0; b < n1->size; b ++) {
            t->st.dist ++;
            if(dist2(t, p0 + 3 * a, p1 + 3 * b) <= t->ll2) {
                unite(t, n0->start + a, n1->start + b);
                return 1;
            }
        }
    return 0;
}

/* two disjoint nodes entirely within ll of each other: join every particle to one of the other node */
static void
inside_cross(PT * t, PNode * n0, PNode * n1)
{
    t->st.inside_pairs ++;
    const float * x0 = pos(t, n0->start), * y0 = pos(t, n1->start);
    int ok = 1;
    int32_t k;
    for(k = n1->start; k < n1->start + n1->size && ok; k ++) {
        t->st.dist ++;
        if(dist2(t, x0, pos(t, k)) <= t->ll2) unite(t, n0->start, k);
        else ok = 0;
    }
    for(k = n0->start; k < n0->start + n0->size && ok; k ++) {
        t->st.dist ++;
        if(dist2(t, pos(t, k), y0) <= t->ll2) unite(t, k, n1->start);
        else ok = 0;
    }
    if(ok) {
        n0->flag |= F_ONE;
        n1->flag |= F_ONE;
    } else {
        t->st.inside_fallback ++;
        pairs_cross(t, n0, n1);
    }
}

static inline int
can_open(const PNode * n)
{
    return n->right >= 0 && !(n->flag & F_CONN);
}

/* the pairs between two disjoint subtrees */
static void
cross(PT * t, int32_t k0, int32_t k1)
{
    t->st.visits ++;
    PNode * n0 = &t->node[k0], * n1 = &t->node[k1];
    double dmin, dmax;
    box2(t, n0, n1, &dmin, &dmax);
    if(dmin > t->ll2 * 1.00001) return;
    if(one_node(t, k0) && one_node(t, k1)) {
        t->st.one_pairs ++;
        if(n0->right >= 0 || n1->right >= 0) t->st.subtree_skips ++;
        if(find(t->h, n0->start) == find(t->h, n1->start)) {
            t->st.one_skipped ++;
            return;
        }
        find_edge(t, k0, k1);
        return;
    }
    if(dmax >= t->ll2) {
        int c0 = can_open(n0), c1 = can_open(n1);
        if(c0 || c1) {
            /* kdcount's rule: open the larger node if it can be opened, else the other */
            int open1 = n0->size < n1->size;
            if(open1 ? !c1 : !c0) open1 = !open1;
            if(open1) {
                cross(t, k0, k1 + 1);
                cross(t, k0, n1->right);
            } else {
                cross(t, k0 + 1, k1);
                cross(t, n0->right, k1);
            }
            return;
        }
    } else {
        inside_cross(t, n0, n1);
        return;
    }
    pairs_cross(t, n0, n1);
}

/* a subtree's own pairs: its children's own pairs, then the pairs between the children */
static void
self(PT * t, int32_t k)
{
    PNode * n = &t->node[k];
    if(n->flag & F_CONN) return;   /* joined by connect() */
    if(n->right < 0) {
        pairs_self(t, n);
        one_node(t, k);
        return;
    }
    self(t, k + 1);
    self(t, n->right);
    cross(t, k + 1, n->right);
    one_node(t, k);
}

static void *
map_bytes(size_t bytes, int noreserve)
{
    int fl = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
    if(noreserve) fl |= MAP_NORESERVE;
#endif
    void * m = mmap(NULL, bytes, PROT_READ | PROT_WRITE, fl, -1, 0);
    if(m == MAP_FAILED) {
        fprintf(stderr, "fof_kdslab: out of memory (%zu bytes)\n", bytes);
        abort();
    }
    return m;
}

int
fastpm_kd_fof_slab(KDTree * tree, double ll, ptrdiff_t * head, FastPMKDFofStats * stats)
{
    if(stats) memset(stats, 0, sizeof(stats[0]));
    ptrdiff_t n = tree->ind_size;
    KDArray * in = &tree->input;
    if(in->dims[1] != 3) return 0;
    int isfloat = in->elsize == (ptrdiff_t) sizeof(float) && in->cast != NULL;
    int isdouble = in->elsize == (ptrdiff_t) sizeof(double) && in->cast == NULL;
    if(!isfloat && !isdouble) return 0;
    if(n >= ((ptrdiff_t) 1 << 30)) return 0;   /* int32 node and particle indices */
    if(n == 0) return 1;
    const char * base = in->buffer;
    const ptrdiff_t s0 = in->strides[0], s1 = in->strides[1];
    ptrdiff_t * ind = tree->ind;
    ptrdiff_t i;
    int d;
    if(isfloat) {
        /* the cast must give the float's value (FastPM's _kd_cast_float) */
        for(i = 0; i < n && i < 64; i ++)
            for(d = 0; d < 3; d ++) {
                const char * p = base + ind[i] * s0 + d * s1;
                if(in->cast((void *) p) != (double) *(const float *) p) return 0;
            }
    }
    PT t;
    memset(&t, 0, sizeof(t));
    size_t bx = sizeof(float) * 3 * n, bh = sizeof(int32_t) * n, bn = sizeof(PNode) * (2 * n);
    t.x = map_bytes(bx, 0);
    if(isfloat) {
        for(i = 0; i < n; i ++)
            for(d = 0; d < 3; d ++) t.x[3 * i + d] = *(const float *) (base + ind[i] * s0 + d * s1);
    } else {
        for(i = 0; i < n; i ++)
            for(d = 0; d < 3; d ++) {
                double v = *(const double *) (base + ind[i] * s0 + d * s1);
                float f = (float) v;
                if((double) f != v) {
                    munmap(t.x, bx);
                    return 0;
                }
                t.x[3 * i + d] = f;
            }
    }
    t.h = map_bytes(bh, 0);
    t.node = map_bytes(bn, 1);
    t.ind = ind;
    t.thresh = tree->thresh;
    t.periodic = tree->boxsize != NULL;
    for(d = 0; d < 3; d ++) {
        t.box[d] = t.periodic ? tree->boxsize[d] : 0;
        t.half[d] = 0.5 * t.box[d];
    }
    t.ll2 = ll * ll;

    double min[3], max[3];
    tight(&t, 0, (int32_t) n, min, max);
    t.nnode = 1;
    build(&t, 0, 0, (int32_t) n, min, max);
    tree->size = t.nnode;

    for(i = 0; i < n; i ++) t.h[i] = (int32_t) i;
    connect(&t, 0, 0);
    self(&t, 0);
    for(i = 0; i < n; i ++) head[ind[i]] = ind[find(t.h, (int32_t) i)];

    munmap(t.node, bn);
    munmap(t.h, bh);
    munmap(t.x, bx);
    if(stats) *stats = t.st;
    return 1;
}
