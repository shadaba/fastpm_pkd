#ifndef FASTPM_PMKROWS_H
#define FASTPM_PMKROWS_H
/* Rows of a k-space iterator's range: the modes of the range pm_kiter_init gives this thread, in the iterator's order,
 * cut into rows along the layout's fastest axis, so that a loop over a row keeps its indices in registers and reads
 * its per-axis tables in order. With gcc 11 on pawna a loop over PMKIter costs ~19 ns a mode however simple its body
 * (inline pm_kiter_next or not), and the same loop over rows 1.6 ns on one rank (pkdcompare/tools/fftplans/kloops.c,
 * job 2540217). A loop over rows computes every mode as the iterator's loop does, in the same order.
 *
 *     PMKIter kiter;
 *     pm_kiter_init(pm, &kiter);
 *     if(pm_kiter_fast_axis(pm) == 0) {
 *         PMKRow row;
 *         while(pm_kiter_next_row(&kiter, &row))   // mode r of the row: kiter index row.ind + 2 r, iabs[0] row.iabs[0] + r
 *             ...
 *     } else
 *         for(; !pm_kiter_stop(&kiter); pm_kiter_next(&kiter)) ...
 *
 * pm_kiter_next_row returns 0 at the end of the range and then frees the iterator's k factors, as pm_kiter_stop does
 * at the end: a loop must run until it returns 0.
 *
 * Include pmpfft.h first (it has no include guard, so this header does not include it). */

typedef struct {
    ptrdiff_t ind;      /* the row's first mode: index into the complex array in floats, as PMKIter.ind */
    ptrdiff_t iabs[3];  /* the row's first mode: absolute indices; along the fast axis the row runs iabs[fast] + r */
    ptrdiff_t n;        /* modes in the row */
} PMKRow;

/* the axis along which the iterator steps first (pm_inc_o_index's d2) */
static inline int
pm_kiter_fast_axis(PM * pm)
{
    if(pm->init.transposed) return pm->init.use_fftw ? 2 : 0;
    return 2;
}

static inline int
pm_kiter_next_row(PMKIter * iter, PMKRow * row)
{
    if(iter->ind >= iter->end) {
        pm_kiter_stop(iter);   /* frees the k factors */
        return 0;
    }
    PM * pm = iter->pm;
    ptrdiff_t * size = pm->ORegion.size;
    int d0, d1, d2;
    if(pm->init.transposed) {
        if(pm->init.use_fftw) { d0 = 1; d1 = 0; d2 = 2; }
        else { d0 = 1; d1 = 2; d2 = 0; }
    } else { d0 = 0; d1 = 1; d2 = 2; }
    ptrdiff_t n = size[d2] - iter->i[d2], left = (iter->end - iter->ind) / 2;
    if(n > left) n = left;
    int d;
    row->ind = iter->ind;
    row->n = n;
    for(d = 0; d < 3; d ++) row->iabs[d] = iter->iabs[d];
    /* the iterator after the row: n steps of pm_kiter_next */
    iter->ind += 2 * n;
    iter->i[d2] += n;
    if(iter->i[d2] == size[d2]) {
        iter->i[d2] = 0;
        iter->i[d1] ++;
        if(iter->i[d1] == size[d1]) {
            iter->i[d1] = 0;
            iter->i[d0] ++;
        }
    }
    for(d = 0; d < 3; d ++) iter->iabs[d] = iter->i[d] + pm->ORegion.start[d];
    return 1;
}
#endif
