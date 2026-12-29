/* The local friends-of-friends of fof_slabs.c, with less work in dense regions than kdcount's kd_fof.
 *
 * Same kd-tree, same dual-tree rules (kd_enum_full with kd_fof's: a node smaller than the linking length ll,
 * "connected", is never opened; the larger node of a pair is opened), same distances (double, from the same input
 * values, kdcount's periodic difference and order of terms). FOF groups are the connected components of the pairs
 * closer than ll, so any edges that join the same particles give the same groups; the changes below only skip work
 * whose outcome is already known:
 *
 *  1. ONESKIP: a node whose particles are all in one group (a connected node, joined by connect() as in kd_fof; or a
 *     node found so, see 3). For two such nodes kd_fof scans pairs up to the first edge (connected nodes) or all pairs;
 *     here nothing is done when the two are already in the same group, and otherwise the first edge found joins them.
 *     In a cluster core almost every pair of nodes is already in one group by the time the traversal reaches it.
 *  2. INSIDE: two nodes entirely within ll of each other (the boxes' largest distance < ll): every pair is an edge, and
 *     kd_fof visits all n0 n1 of them. Here each particle is checked against one particle of the other node (n0 + n1
 *     distances), which joins them all; if a check fails (rounding at the edge) all pairs are done as kd_fof.
 *  3. LEAFONE: a leaf is checked for being in one group (sticky: groups only grow), then treated as in 1.
 *  4. TREE: instead of kd_enum's traversal of ordered node pairs (each pair twice), each subtree's own pairs first,
 *     then each unordered pair of its two children once, opening the larger node as kdcount does. A subtree whose
 *     children are both in one group, the same one, is itself marked so (1), so that its pairs with other subtrees
 *     are cut off at the highest level instead of at the leaves.
 *
 * Also no allocation per node pair (scratch buffers per call), no sqrt, and float input read directly (kdcount's cast
 * returns the same double). Thread safety as kd_fof: head is written only at the indices of the tree's particles. */
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <kdcount/kdtree.h>

#include "fof_kdfast.h"

#define F_CONN 1    /* node smaller than ll: connect() joined its particles; never opened by the traversal */
#define F_ONE  2    /* all the node's particles are in one group (stays so: groups only grow) */

typedef struct {
    ptrdiff_t * head;
    const ptrdiff_t * ind;
    unsigned char * flag;
    KDTree * tree;
    double ll2;
    const char * base;
    ptrdiff_t s0, s1;
    int isfloat;
    kd_castfunc cast;
    const double * box;
    double half[3];
    double * b0, * b1;
    ptrdiff_t nb0, nb1;
    int opts;
    FastPMKDFofStats st;
} KDF;

static inline double
getp(const KDF * f, ptrdiff_t i, int d)
{
    const char * p = f->base + i * f->s0 + d * f->s1;
    if(f->isfloat) return (double) *(const float *) p;
    if(f->cast) return f->cast((void *) p);
    return *(const double *) p;
}

static inline void
get3(const KDF * f, ptrdiff_t i, double * x)
{
    x[0] = getp(f, i, 0);
    x[1] = getp(f, i, 1);
    x[2] = getp(f, i, 2);
}

/* kd_enum_check's distance: dx = b - a, kd_realdiff, summed over d in order */
static inline double
dist2(const KDF * f, const double * a, const double * b)
{
    double r2 = 0;
    int d;
    for(d = 0; d < 3; d ++) {
        double dx = b[d] - a[d];
        if(dx < 0) dx = -dx;
        if(f->box && dx > f->half[d]) dx = f->box[d] - dx;
        r2 += dx * dx;
    }
    return r2;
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
uf_unite(KDF * f, ptrdiff_t a, ptrdiff_t b)
{
    ptrdiff_t * head = f->head;
    if(head[a] == head[b]) return;
    a = uf_find(head, a);
    b = uf_find(head, b);
    if(a == b) return;
    if(a < b) head[b] = a;
    else head[a] = b;
    f->st.unions ++;
}

static void
connect(KDF * f, KDNode * node, int parent_connected)
{
    int c = parent_connected;
    if(!c) {
        /* kd_node_maxdist2: the box diagonal, not periodic */
        double * mx = kd_node_max(node);
        double * mn = kd_node_min(node);
        double d2 = 0;
        int d;
        for(d = 0; d < 3; d ++) {
            double dx = mx[d] - mn[d];
            d2 += dx * dx;
        }
        if(d2 <= f->ll2) {
            ptrdiff_t r = f->ind[node->start];
            ptrdiff_t i;
            for(i = node->start + 1; i < node->start + node->size; i ++) f->head[f->ind[i]] = r;
            c = 1;
        }
    }
    f->flag[node->index] = c ? (F_CONN | F_ONE) : 0;
    if(node->dim != -1) {
        connect(f, node->link[0], c);
        connect(f, node->link[1], c);
    }
}

static double *
collect(KDF * f, KDNode * node, double ** pb, ptrdiff_t * pnb)
{
    if(node->size > *pnb) {
        free(*pb);
        *pnb = node->size * 2;
        *pb = malloc(sizeof(double) * 3 * (*pnb));
    }
    double * b = *pb;
    ptrdiff_t j, k = 0;
    for(j = node->start; j < node->start + node->size; j ++, k += 3) get3(f, f->ind[j], b + k);
    return b;
}

/* all pairs with i < j (kd_fof's skip_symmetric: the traversal also visits the pair of nodes in the other order) */
static void
all_pairs(KDF * f, KDNode * n0, KDNode * n1)
{
    f->st.all_pairs ++;
    double * p0 = collect(f, n0, &f->b0, &f->nb0);
    double * p1 = collect(f, n1, &f->b1, &f->nb1);
    const ptrdiff_t * ind = f->ind;
    ptrdiff_t a, b;
    for(a = 0; a < n0->size; a ++) {
        ptrdiff_t i = ind[n0->start + a];
        for(b = 0; b < n1->size; b ++) {
            ptrdiff_t j = ind[n1->start + b];
            if(i >= j) continue;
            f->st.dist ++;
            if(dist2(f, p0 + 3 * a, p1 + 3 * b) <= f->ll2) uf_unite(f, i, j);
        }
    }
}

/* the first edge between two nodes that are each in one group joins the groups */
static void
first_edge(KDF * f, KDNode * n0, KDNode * n1)
{
    double * p0 = collect(f, n0, &f->b0, &f->nb0);
    double * p1 = collect(f, n1, &f->b1, &f->nb1);
    ptrdiff_t a, b;
    for(a = 0; a < n0->size; a ++) {
        for(b = 0; b < n1->size; b ++) {
            f->st.dist ++;
            if(dist2(f, p0 + 3 * a, p1 + 3 * b) <= f->ll2) {
                uf_unite(f, f->ind[n0->start + a], f->ind[n1->start + b]);
                return;
            }
        }
    }
}

/* whether all of the node's particles are in one group; the flag is kept once true */
static int
one_group(KDF * f, KDNode * node)
{
    if(f->flag[node->index] & F_ONE) return 1;
    if(!(f->opts & FASTPM_KDFOF_LEAFONE) || node->dim != -1) return 0;
    f->st.onechecks ++;
    ptrdiff_t r = uf_find(f->head, f->ind[node->start]);
    ptrdiff_t j;
    for(j = node->start + 1; j < node->start + node->size; j ++)
        if(uf_find(f->head, f->ind[j]) != r) return 0;
    f->flag[node->index] |= F_ONE;
    return 1;
}

/* two nodes entirely within ll of each other: join every particle to one particle of the other node */
static void
inside(KDF * f, KDNode * n0, KDNode * n1)
{
    f->st.inside_pairs ++;
    ptrdiff_t i0 = f->ind[n0->start], j0 = f->ind[n1->start];
    double x0[3], y0[3], x[3];
    get3(f, i0, x0);
    get3(f, j0, y0);
    int ok = 1;
    ptrdiff_t k;
    /* n1 against x0 (one union suffices if n1 is in one group) */
    if(f->flag[n1->index] & F_ONE) {
        f->st.dist ++;
        if(dist2(f, x0, y0) <= f->ll2) uf_unite(f, i0, j0);
        else ok = 0;
    } else {
        for(k = n1->start; k < n1->start + n1->size && ok; k ++) {
            ptrdiff_t j = f->ind[k];
            get3(f, j, x);
            f->st.dist ++;
            if(dist2(f, x0, x) <= f->ll2) uf_unite(f, i0, j);
            else ok = 0;
        }
    }
    /* n0 against y0 */
    if(ok) {
        if(f->flag[n0->index] & F_ONE) {
            /* joined to j0 through i0 above */
        } else {
            for(k = n0->start; k < n0->start + n0->size && ok; k ++) {
                ptrdiff_t i = f->ind[k];
                get3(f, i, x);
                f->st.dist ++;
                if(dist2(f, x, y0) <= f->ll2) uf_unite(f, i, j0);
                else ok = 0;
            }
        }
    }
    if(ok) {
        f->flag[n0->index] |= F_ONE;
        f->flag[n1->index] |= F_ONE;
    } else {
        f->st.inside_fallback ++;
        all_pairs(f, n0, n1);
    }
}

static void
pairstep(KDF * f, KDNode * n0, KDNode * n1, double distmax2)
{
    if(n0 == n1 && (f->flag[n0->index] & F_CONN)) return;   /* joined by connect() */
    if(f->opts & (FASTPM_KDFOF_ONESKIP | FASTPM_KDFOF_LEAFONE)) {
        if(one_group(f, n0) && one_group(f, n1)) {
            f->st.one_pairs ++;
            if(n0 == n1) {
                f->st.one_skipped ++;
                return;
            }
            if(uf_find(f->head, f->ind[n0->start]) == uf_find(f->head, f->ind[n1->start])) {
                f->st.one_skipped ++;
                return;
            }
            first_edge(f, n0, n1);
            return;
        }
    } else if((f->flag[n0->index] & F_CONN) && (f->flag[n1->index] & F_CONN)) {
        /* kd_fof: the first edge joins two connected nodes */
        f->st.one_pairs ++;
        first_edge(f, n0, n1);
        return;
    }
    if((f->opts & FASTPM_KDFOF_INSIDE) && n0 != n1 && distmax2 < f->ll2) {
        inside(f, n0, n1);
        return;
    }
    all_pairs(f, n0, n1);
}

/* kd_enum_internal with kd_fof's node test (a connected node is not opened) */
static void
traverse(KDF * f, KDNode * n0, KDNode * n1)
{
    f->st.visits ++;
    double distmin = 0, distmax = 0;
    double * min0 = kd_node_min(n0);
    double * min1 = kd_node_min(n1);
    double * max0 = kd_node_max(n0);
    double * max1 = kd_node_max(n1);
    int d;
    for(d = 0; d < 3; d ++) {
        double realmin, realmax;
        kd_realminmax(f->tree, min0[d] - max1[d], max0[d] - min1[d], &realmin, &realmax, d);
        distmin += realmin * realmin;
        distmax += realmax * realmax;
    }
    if(distmin > f->ll2 * 1.00001) return;
    if(distmax >= f->ll2) {
        KDNode * nodes[2] = {n0, n1};
        int open = n0->size < n1->size;
        if(nodes[open]->dim < 0 || (f->flag[nodes[open]->index] & F_CONN)) open = (open == 0);
        if(!(nodes[open]->dim < 0 || (f->flag[nodes[open]->index] & F_CONN))) {
            KDNode * save = nodes[open];
            nodes[open] = save->link[0];
            traverse(f, nodes[0], nodes[1]);
            nodes[open] = save->link[1];
            traverse(f, nodes[0], nodes[1]);
            return;
        }
    }
    pairstep(f, n0, n1, distmax);
}

/* ---- TREE: each unordered pair of disjoint subtrees once, a subtree's own pairs before its pairs with others ---- */

static inline int
can_open(const KDF * f, KDNode * node)
{
    return node->dim != -1 && !(f->flag[node->index] & F_CONN);
}

static inline void
box2(const KDF * f, KDNode * n0, KDNode * n1, double * dmin, double * dmax)
{
    double distmin = 0, distmax = 0;
    double * min0 = kd_node_min(n0);
    double * min1 = kd_node_min(n1);
    double * max0 = kd_node_max(n0);
    double * max1 = kd_node_max(n1);
    int d;
    for(d = 0; d < 3; d ++) {
        double realmin, realmax;
        kd_realminmax(f->tree, min0[d] - max1[d], max0[d] - min1[d], &realmin, &realmax, d);
        distmin += realmin * realmin;
        distmax += realmax * realmax;
    }
    *dmin = distmin;
    *dmax = distmax;
}

/* whether all of the node's particles are in one group: the flag, a leaf's particles (LEAFONE), or an internal
 * node's two children flagged and in the same group; the flag is kept once true */
static int
one_node(KDF * f, KDNode * node)
{
    if(f->flag[node->index] & F_ONE) return 1;
    if(node->dim == -1) return one_group(f, node);
    KDNode * a = node->link[0], * b = node->link[1];
    if((f->flag[a->index] & F_ONE) && (f->flag[b->index] & F_ONE)
    && uf_find(f->head, f->ind[a->start]) == uf_find(f->head, f->ind[b->start])) {
        f->flag[node->index] |= F_ONE;
        return 1;
    }
    return 0;
}

/* all pairs between two disjoint nodes (each unordered pair of nodes is visited once here) */
static void
all_pairs_cross(KDF * f, KDNode * n0, KDNode * n1)
{
    f->st.all_pairs ++;
    double * p0 = collect(f, n0, &f->b0, &f->nb0);
    double * p1 = collect(f, n1, &f->b1, &f->nb1);
    const ptrdiff_t * ind = f->ind;
    ptrdiff_t a, b;
    for(a = 0; a < n0->size; a ++) {
        ptrdiff_t i = ind[n0->start + a];
        for(b = 0; b < n1->size; b ++) {
            f->st.dist ++;
            if(dist2(f, p0 + 3 * a, p1 + 3 * b) <= f->ll2) uf_unite(f, i, ind[n1->start + b]);
        }
    }
}

/* the pairs within a leaf */
static void
all_pairs_self(KDF * f, KDNode * n)
{
    f->st.all_pairs ++;
    double * p = collect(f, n, &f->b0, &f->nb0);
    const ptrdiff_t * ind = f->ind;
    ptrdiff_t a, b;
    for(a = 0; a < n->size; a ++)
        for(b = a + 1; b < n->size; b ++) {
            f->st.dist ++;
            if(dist2(f, p + 3 * a, p + 3 * b) <= f->ll2) uf_unite(f, ind[n->start + a], ind[n->start + b]);
        }
}

/* an edge between two subtrees that are each in one group: the first found joins them; returns whether found */
static int
find_edge(KDF * f, KDNode * n0, KDNode * n1)
{
    f->st.visits ++;
    double dmin, dmax;
    box2(f, n0, n1, &dmin, &dmax);
    if(dmin > f->ll2 * 1.00001) return 0;
    if(dmax < f->ll2) {
        /* every pair is closer than ll: try the first (rounding: search below if not) */
        double x[3], y[3];
        get3(f, f->ind[n0->start], x);
        get3(f, f->ind[n1->start], y);
        f->st.dist ++;
        if(dist2(f, x, y) <= f->ll2) {
            uf_unite(f, f->ind[n0->start], f->ind[n1->start]);
            return 1;
        }
    }
    int c0 = n0->dim != -1, c1 = n1->dim != -1;
    if(c0 || c1) {
        int open1 = c1 && (!c0 || n1->size > n0->size);
        if(open1) return find_edge(f, n0, n1->link[0]) || find_edge(f, n0, n1->link[1]);
        return find_edge(f, n0->link[0], n1) || find_edge(f, n0->link[1], n1);
    }
    double * p0 = collect(f, n0, &f->b0, &f->nb0);
    double * p1 = collect(f, n1, &f->b1, &f->nb1);
    ptrdiff_t a, b;
    for(a = 0; a < n0->size; a ++)
        for(b = 0; b < n1->size; b ++) {
            f->st.dist ++;
            if(dist2(f, p0 + 3 * a, p1 + 3 * b) <= f->ll2) {
                uf_unite(f, f->ind[n0->start + a], f->ind[n1->start + b]);
                return 1;
            }
        }
    return 0;
}

/* two nodes entirely within ll of each other (n0 != n1, disjoint): join every particle to one of the other node */
static void
inside_cross(KDF * f, KDNode * n0, KDNode * n1)
{
    f->st.inside_pairs ++;
    ptrdiff_t i0 = f->ind[n0->start], j0 = f->ind[n1->start];
    double x0[3], y0[3], x[3];
    get3(f, i0, x0);
    get3(f, j0, y0);
    int ok = 1;
    ptrdiff_t k;
    for(k = n1->start; k < n1->start + n1->size && ok; k ++) {
        ptrdiff_t j = f->ind[k];
        get3(f, j, x);
        f->st.dist ++;
        if(dist2(f, x0, x) <= f->ll2) uf_unite(f, i0, j);
        else ok = 0;
    }
    for(k = n0->start; k < n0->start + n0->size && ok; k ++) {
        ptrdiff_t i = f->ind[k];
        get3(f, i, x);
        f->st.dist ++;
        if(dist2(f, x, y0) <= f->ll2) uf_unite(f, i, j0);
        else ok = 0;
    }
    if(ok) {
        f->flag[n0->index] |= F_ONE;
        f->flag[n1->index] |= F_ONE;
    } else {
        f->st.inside_fallback ++;
        all_pairs_cross(f, n0, n1);
    }
}

static void
cross(KDF * f, KDNode * n0, KDNode * n1)
{
    f->st.visits ++;
    double dmin, dmax;
    box2(f, n0, n1, &dmin, &dmax);
    if(dmin > f->ll2 * 1.00001) return;
    if(one_node(f, n0) && one_node(f, n1)) {
        f->st.one_pairs ++;
        if(n0->dim != -1 || n1->dim != -1) f->st.subtree_skips ++;
        if(uf_find(f->head, f->ind[n0->start]) == uf_find(f->head, f->ind[n1->start])) {
            f->st.one_skipped ++;
            return;
        }
        find_edge(f, n0, n1);
        return;
    }
    if(dmax >= f->ll2) {
        int c0 = can_open(f, n0), c1 = can_open(f, n1);
        if(c0 || c1) {
            /* kdcount's rule: open the larger node if it can be opened, else the other */
            int open1 = n0->size < n1->size;
            if(open1 ? !c1 : !c0) open1 = !open1;
            if(open1) {
                cross(f, n0, n1->link[0]);
                cross(f, n0, n1->link[1]);
            } else {
                cross(f, n0->link[0], n1);
                cross(f, n0->link[1], n1);
            }
            return;
        }
    } else if(f->opts & FASTPM_KDFOF_INSIDE) {
        inside_cross(f, n0, n1);
        return;
    }
    all_pairs_cross(f, n0, n1);
}

static void
self(KDF * f, KDNode * n)
{
    if(f->flag[n->index] & F_CONN) return;   /* joined by connect() */
    if(n->dim == -1) {
        all_pairs_self(f, n);
        one_node(f, n);
        return;
    }
    self(f, n->link[0]);
    self(f, n->link[1]);
    cross(f, n->link[0], n->link[1]);
    one_node(f, n);
}

void
fastpm_kd_fof(KDNode * root, double ll, ptrdiff_t * head, int opts, FastPMKDFofStats * stats)
{
    KDTree * tree = root->tree;
    KDF f = {0};
    if(stats) memset(stats, 0, sizeof(stats[0]));
    /* kd_build never makes an empty child (it refuses a split that leaves one side empty): only the root can be */
    if(root->size == 0) return;
    f.head = head;
    f.ind = tree->ind;
    f.tree = tree;
    f.ll2 = ll * ll;
    f.base = tree->input.buffer;
    f.s0 = tree->input.strides[0];
    f.s1 = tree->input.strides[1];
    f.cast = tree->input.cast;
    f.box = tree->boxsize;
    f.opts = opts;
    int d;
    if(f.box) for(d = 0; d < 3; d ++) f.half[d] = 0.5 * f.box[d];
    /* float input: read directly if the cast gives the float's value (FastPM's _kd_cast_float) */
    f.isfloat = 0;
    if(f.cast && tree->input.elsize == (ptrdiff_t) sizeof(float) && root->size > 0) {
        f.isfloat = 1;
        ptrdiff_t k;
        for(k = root->start; k < root->start + root->size && k < root->start + 64; k ++)
            for(d = 0; d < 3; d ++) {
                const char * p = f.base + f.ind[k] * f.s0 + d * f.s1;
                if(f.cast((void *) p) != (double) *(const float *) p) f.isfloat = 0;
            }
    }
    f.flag = calloc(tree->size, 1);
    ptrdiff_t i;
    for(i = root->start; i < root->start + root->size; i ++) head[f.ind[i]] = f.ind[i];

    connect(&f, root, 0);
    if(opts & FASTPM_KDFOF_TREE) self(&f, root);
    else traverse(&f, root, root);

    for(i = root->start; i < root->start + root->size; i ++) {
        ptrdiff_t j = f.ind[i];
        head[j] = uf_find(head, j);
    }
    free(f.flag);
    free(f.b0);
    free(f.b1);
    if(stats) *stats = f.st;
}
