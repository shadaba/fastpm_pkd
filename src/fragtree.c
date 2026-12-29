/* kd trees over the finer cores of a cut core, for split_ll2's nearest finer core; see fragtree.h */
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include "fragtree.h"

#define FT_LEAF 8   /* entries of a leaf; FASTPM_FRAGTREE_LEAF overrides it (a test) */

typedef struct {
    double lo[3], hi[3];   /* bounding box of the node's entries, unwrapped about the core's first entry */
    double wmin;           /* least weight of the node's entries */
    int32_t left, right;   /* children (node indices), -1 for a leaf */
    int32_t start, end;    /* the node's entries: perm[start .. end) */
} FTNode;

struct FragTree {
    const double (*cx)[3];
    const double * w;
    double L, eps;
    int64_t * root;        /* the root node of each core, -1 none */
    double (*ref)[3];      /* each core's first entry, the unwrapping centre */
    FTNode * node;
    int64_t nnode, cap;
    int64_t * perm;        /* entry indices of each tree, in leaf order (start[c] .. start[c + 1] for core c) */
    double (*u)[3];        /* unwrapped centres, indexed as perm */
    ptrdiff_t ncore;
    int64_t ntrees, nentries;
    int leaf;
};

static int64_t
ft_new_node(FragTree * ft)
{
    if(ft->nnode == ft->cap) {
        ft->cap = ft->cap ? 2 * ft->cap : 1024;
        ft->node = realloc(ft->node, sizeof(FTNode) * ft->cap);
    }
    return ft->nnode ++;
}

/* reorder perm[lo .. hi) (and u alongside) so that position k holds the k-th smallest u[.][d] (Hoare quickselect) */
static void
ft_select(int64_t * perm, double (*u)[3], int64_t lo, int64_t hi, int64_t k, int d)
{
    hi --;
    while(lo < hi) {
        double pivot = u[(lo + hi) / 2][d];
        int64_t i = lo, j = hi;
        while(i <= j) {
            while(u[i][d] < pivot) i ++;
            while(u[j][d] > pivot) j --;
            if(i <= j) {
                int64_t tp = perm[i]; perm[i] = perm[j]; perm[j] = tp;
                double tu[3];
                memcpy(tu, u[i], sizeof tu); memcpy(u[i], u[j], sizeof tu); memcpy(u[j], tu, sizeof tu);
                i ++; j --;
            }
        }
        if(k <= j) hi = j;
        else if(k >= i) lo = i;
        else break;
    }
}

static int64_t
ft_build_node(FragTree * ft, int64_t lo, int64_t hi)
{
    int64_t n = ft_new_node(ft);
    FTNode * e = &ft->node[n];
    int d;
    int64_t k;
    for(d = 0; d < 3; d ++) { e->lo[d] = DBL_MAX; e->hi[d] = -DBL_MAX; }
    e->wmin = DBL_MAX;
    for(k = lo; k < hi; k ++) {
        for(d = 0; d < 3; d ++) {
            if(ft->u[k][d] < e->lo[d]) e->lo[d] = ft->u[k][d];
            if(ft->u[k][d] > e->hi[d]) e->hi[d] = ft->u[k][d];
        }
        if(ft->w[ft->perm[k]] < e->wmin) e->wmin = ft->w[ft->perm[k]];
    }
    e->start = (int32_t) lo; e->end = (int32_t) hi;
    e->left = e->right = -1;
    if(hi - lo <= ft->leaf) return n;
    int sd = 0;
    for(d = 1; d < 3; d ++) if(e->hi[d] - e->lo[d] > e->hi[sd] - e->lo[sd]) sd = d;
    int64_t mid = lo + (hi - lo) / 2;
    ft_select(ft->perm, ft->u, lo, hi, mid, sd);
    int64_t l = ft_build_node(ft, lo, mid);
    int64_t r = ft_build_node(ft, mid, hi);
    ft->node[n].left = (int32_t) l;   /* ft->node may have moved */
    ft->node[n].right = (int32_t) r;
    return n;
}

FragTree *
fragtree_build(const double (*cx)[3], const double * w, const int64_t * start, ptrdiff_t ncore, double L, int nmin)
{
    FragTree * ft = calloc(1, sizeof(FragTree));
    ft->cx = cx; ft->w = w; ft->L = L; ft->ncore = ncore;
    const char * lf = getenv("FASTPM_FRAGTREE_LEAF");
    ft->leaf = lf && atoi(lf) >= 1 ? atoi(lf) : FT_LEAF;
    /* the bounds' margin: far above the rounding of the coordinates (~L 1e-16), far below any separation of finer
     * cores */
    ft->eps = 1e-10 * L;
    ft->root = malloc(sizeof(int64_t) * (ncore + 1));
    ft->ref = malloc(sizeof(double) * 3 * (ncore + 1));
    int64_t nall = ncore > 0 ? start[ncore] : 0;
    ft->perm = malloc(sizeof(int64_t) * (nall + 1));
    ft->u = malloc(sizeof(double) * 3 * (nall + 1));
    ptrdiff_t c;
    for(c = 0; c < ncore; c ++) {
        ft->root[c] = -1;
        int64_t s = start[c], e = start[c + 1], t;
        if(e - s < nmin) continue;
        int d, ok = 1;
        for(d = 0; d < 3; d ++) ft->ref[c][d] = cx[s][d];
        for(t = s; t < e && ok; t ++) {
            ft->perm[t] = t;
            for(d = 0; d < 3; d ++) {
                double dd = fragtree_periodic(cx[t][d] - ft->ref[c][d], L);
                if(!(fabs(dd) < 0.25 * L)) ok = 0;
                ft->u[t][d] = ft->ref[c][d] + dd;
            }
        }
        if(!ok) continue;
        ft->root[c] = ft_build_node(ft, s, e);
        ft->ntrees ++;
        ft->nentries += e - s;
    }
    return ft;
}

/* a lower bound of the values of a node's entries for the unwrapped position ux: the box distance less the margin
 * per axis, times the node's least weight, less 1e-12 of it (the values' rounding is a few 1e-16) */
static inline double
ft_bound(const FragTree * ft, const FTNode * e, const double ux[3])
{
    double s = 0;
    int d;
    for(d = 0; d < 3; d ++) {
        double g = 0;
        if(ux[d] < e->lo[d]) g = e->lo[d] - ux[d];
        else if(ux[d] > e->hi[d]) g = ux[d] - e->hi[d];
        g -= ft->eps;
        if(g > 0) s += g * g;
    }
    return s * e->wmin * (1 - 1e-12);
}

int64_t
fragtree_nearest(const FragTree * ft, ptrdiff_t c, const double x[3])
{
    if(c < 0 || c >= ft->ncore || ft->root[c] < 0) return -1;
    double ux[3];
    int d;
    for(d = 0; d < 3; d ++) {
        double dd = fragtree_periodic(x[d] - ft->ref[c][d], ft->L);
        if(!(fabs(dd) < 0.25 * ft->L)) return -1;
        ux[d] = ft->ref[c][d] + dd;
    }
    double best = DBL_MAX;
    int64_t bt = -1;
    int32_t stack[128];
    int ns = 0;
    stack[ns ++] = (int32_t) ft->root[c];
    while(ns > 0) {
        const FTNode * e = &ft->node[stack[-- ns]];
        if(ft_bound(ft, e, ux) > best) continue;
        if(e->left < 0) {
            int32_t k;
            for(k = e->start; k < e->end; k ++) {
                int64_t t = ft->perm[k];
                double v = fragtree_d2w(x, ft->cx[t], ft->w[t], ft->L);
                if(v < best || (v == best && t < bt)) { best = v; bt = t; }
            }
            continue;
        }
        /* the nearer child last, so it is searched first */
        const FTNode * l = &ft->node[e->left], * r = &ft->node[e->right];
        double bl = ft_bound(ft, l, ux), br = ft_bound(ft, r, ux);
        if(ns + 2 > 128) return -1;   /* not with balanced trees of < 2^60 entries; the caller scans */
        if(bl <= br) { stack[ns ++] = e->right; stack[ns ++] = e->left; }
        else { stack[ns ++] = e->left; stack[ns ++] = e->right; }
    }
    return bt;
}

void
fragtree_stats(const FragTree * ft, int64_t * ntrees, int64_t * nentries)
{
    *ntrees = ft->ntrees;
    *nentries = ft->nentries;
}

void
fragtree_free(FragTree * ft)
{
    if(!ft) return;
    free(ft->root); free(ft->ref); free(ft->node); free(ft->perm); free(ft->u);
    free(ft);
}
