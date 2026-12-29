#ifndef FASTPM_FRAGTREE_H
#define FASTPM_FRAGTREE_H
/* split_ll2 (halo_otf.c): a particle of a cut core that is in none of its finer cores goes to the finer core with
 * the least weighted squared distance d^2 / n^(2/3), scanning the core's entries t in increasing order and keeping
 * the first least value. In the largest clusters a core has thousands of entries and millions of such particles.
 * fragtree: one kd tree per core with many entries, giving the same entry as that scan (the same values, from
 * fragtree_d2w; ties to the least t), with branch and bound on lower bounds that are never above a value. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

/* periodic difference, as halo_otf.c's periodic() */
static inline double
fragtree_periodic(double d, double L)
{
    if(d > 0.5 * L) d -= L;
    if(d < -0.5 * L) d += L;
    return d;
}

/* the scan's value of an entry: the squared periodic distance summed with fused multiply-adds (as gcc 11 on x86 and
 * gcc 16 on arm64 compile the scan's loop, d2 = fma(dx, dx, d2) from d2 = 0), times the weight; explicit fma, so it
 * does not depend on where a compiler contracts */
static inline double
fragtree_d2w(const double x[3], const double c[3], double w, double L)
{
    double d2 = 0;
    int d;
    for(d = 0; d < 3; d ++) {
        double dx = fragtree_periodic(x[d] - c[d], L);
        d2 = fma(dx, dx, d2);
    }
    return d2 * w;
}

typedef struct FragTree FragTree;

/* trees over the entries start[c] .. start[c + 1] of each core c with at least nmin of them (centres cx, weights w,
 * box size L). The entries of a tree are unwrapped about the core's first entry; a core whose entries are not all
 * within L / 4 of it gets no tree. */
FragTree *
fragtree_build(const double (*cx)[3], const double * w, const int64_t * start, ptrdiff_t ncore, double L, int nmin);

/* the entry of core c that the scan finds for position x, or -1 if c has no tree or x is not within L / 4 of the
 * core's first entry (then the caller scans). Thread safe. */
int64_t
fragtree_nearest(const FragTree * ft, ptrdiff_t c, const double x[3]);

/* cores with a tree, and their entries (for the log) */
void
fragtree_stats(const FragTree * ft, int64_t * ntrees, int64_t * nentries);

void
fragtree_free(FragTree * ft);

#endif
