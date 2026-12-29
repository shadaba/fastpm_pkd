#ifndef FASTPM_FOF_KDFAST_H
#define FASTPM_FOF_KDFAST_H

#include <stddef.h>

/* kdcount/kdtree.h has no include guard: include it before this header */
struct KDNode;
struct KDTree;

/* counters of one fastpm_kd_fof call (node pairs that reach the pair step, by kind) */
typedef struct FastPMKDFofStats {
    ptrdiff_t one_pairs;        /* both nodes in one group each (smaller than ll, or found so) */
    ptrdiff_t one_skipped;      /* ... in the same group already: nothing to do */
    ptrdiff_t inside_pairs;     /* boxes entirely within ll: each particle checked against one of the other node */
    ptrdiff_t inside_fallback;  /* ... a checked pair was not within ll (rounding): all pairs instead */
    ptrdiff_t all_pairs;        /* the rest: all pairs, as kd_fof */
    ptrdiff_t onechecks;        /* leaves checked for being in one group */
    ptrdiff_t dist;             /* distances computed */
    ptrdiff_t unions;           /* unions that joined two groups */
    ptrdiff_t visits;           /* node pairs visited by the traversal */
    ptrdiff_t subtree_skips;    /* (TREE) pairs of internal nodes in one group each cut off */
} FastPMKDFofStats;

/* the shortcuts, for tests (FASTPM_KDFOF_ALL in production) */
enum {
    FASTPM_KDFOF_ONESKIP = 1,   /* pairs of nodes that are each in one group: skip if the same group, else one edge */
    FASTPM_KDFOF_INSIDE = 2,    /* pairs of nodes entirely within ll: n0 + n1 checks instead of n0 n1 */
    FASTPM_KDFOF_LEAFONE = 4,   /* find leaves in one group (then as ONESKIP) */
    FASTPM_KDFOF_TREE = 8,      /* traversal: each subtree's own pairs first, each unordered pair of subtrees once, and
                                   two subtrees that are each in one group cut off at the highest level */
    FASTPM_KDFOF_ALL = 15,
};

/* The groups of kdcount's kd_fof(root, ll, head): the connected components of the pairs of the tree's particles closer
 * than ll (distance in double, periodic in tree->boxsize, as kdcount computes it). Sets head[i] for every particle i
 * of the tree (and no other index) to the root of its group. stats may be NULL. */
void
fastpm_kd_fof(struct KDNode * root, double ll, ptrdiff_t * head, int opts, FastPMKDFofStats * stats);

/* The same groups from a compact copy of the particles (fof_kdslab.c): kd_build's tree, built there with kd_build's
 * rules over tree->ind (left in kd_build's order), tree->input, tree->thresh and tree->boxsize; no kd_build needed.
 * Sets head as fastpm_kd_fof. Returns 0, doing nothing, if the input is neither float nor double values that are all
 * floats. */
int
fastpm_kd_fof_slab(struct KDTree * tree, double ll, ptrdiff_t * head, FastPMKDFofStats * stats);

#endif
