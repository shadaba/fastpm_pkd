#include <string.h>
#include <math.h>
#include <mpi.h>

#include <fastpm/libfastpm.h>
#include <fastpm/logging.h>
#include "pmpfft.h"
#include "pmghosts.h"
#ifdef _OPENMP
#include <omp.h>
#endif

/* from cic.c */
void fastpm_painter_init_cic(FastPMPainter * painter);

static void
_generic_paint(FastPMPainter * painter, FastPMFloat * canvas, double pos[3], double weight, int diffdir);
static double
_generic_readout(FastPMPainter * painter, FastPMFloat * canvas, double pos[3], int diffdir);

static double
_linear_kernel(double x, double invh) {
    return 1.0 - fabs(x * invh);
}

static double
_linear_diff(double x, double invh) {
    if( x < 0) {
        return 1 * invh;
    } else {
        return - 1 * invh;
    }
}

static double
_quad_kernel(double x, double invh) {
    /*
     * Take from https://arxiv.org/abs/0804.0070
     * */
    x = fabs(x) * invh;
    if(x <= 0.5) {
        return 0.75 - x * x;
    } else {
        x = 1.5 - x;
        return (x * x) * 0.5;
    }
}

static double
_quad_diff(double x, double invh) {
    double factor;
    x *= invh;
    if ( x < 0) {
        x = -x;
        factor = -1 * invh;
    } else {
        factor = +1 * invh;
    }

    if(x < 0.5) {
        return factor * (- 2 * x);
    } else {
        return factor * (- (1.5 - x));
    }
}


static inline double __cached__(int *status, double * table, double x, double (*func)(double)){
    const double dx = 1e-3;
    const double tablemax = dx * 16384;
    const double tablemin = dx * 1;
    if(!*status) {
        int i;
        for(i = 0; i < 16384; i ++) {
            double x = dx * i;
            table[i] = func(x);
        }
        *status = 1;
    }
    if(x > tablemin && x < tablemax) {
        int i = fabs(x) / dx;
        return table[i];
    }
    return func(x);
}


static double __sinc__(double x) {
    x *= 3.1415927;
    if(x < 1e-5 && x > -1e-5) {
        double x2 = x * x;
        return 1.0 - x2 / 6. + x2  * x2 / 120.;
    } else {
        return sin(x) / x;
    }
}

static double __dsinc__(double x) {
    x *= 3.1415927;
    double r = 3.1415927;
    if(x < 1e-5 && x > -1e-5) {
        double xx = x * x;
        double xxxx = xx * xx;
        r *= - x / 3 + x*xx / 30 - xxxx*x/ 840 + xxxx * xx * x / 45360;
    } else {
        r *= 1 / x * cos(x) - 1 / (x *x) * sin(x);
    }
    return r;
}

static double
_lanczos_kernel(double x, double invh) {
    static int status = 0;
    static double table[16384];
    double s1 = __cached__(&status, table, x, __sinc__);
    double s2 = __cached__(&status, table, x * invh, __sinc__);
    return s1 * s2;
}

static double
_lanczos_diff(double x, double invh) {
    static int status = 0;
    static double table[16384];
    double u1 = __cached__(&status, table, x, __sinc__);
    double u2 = __cached__(&status, table, x, __dsinc__);
    double v1 = __cached__(&status, table, x * invh, __sinc__);
    double v2 = __cached__(&status, table, x * invh, __dsinc__) * invh;
    return u1 * v2 + u2 * v1;
}

void
fastpm_painter_init(FastPMPainter * painter, PM * pm,
    FastPMPainterType type, int support)
{
    painter->pm = pm;
    painter->paint = _generic_paint;
    painter->readout = _generic_readout;

    switch(type) {
        case FASTPM_PAINTER_CIC:
            fastpm_painter_init_cic(painter);
            painter->kernel = NULL;
            painter->diff = NULL;
            support = 2;
        break;
        case FASTPM_PAINTER_LINEAR:
            painter->kernel = _linear_kernel;
            painter->diff = _linear_diff;
            support = 2;
        break;
        case FASTPM_PAINTER_QUAD:
            painter->kernel = _quad_kernel;
            painter->diff = _quad_diff;
            support = 3;
        break;
        case FASTPM_PAINTER_LANCZOS:
            painter->kernel = _lanczos_kernel;
            painter->diff = _lanczos_diff;
        break;
    }

    painter->support = support;
    painter->hsupport = 0.5 * support;
    painter->invh= 1 / (0.5 * support);
    painter->left = (support  - 1) / 2;
    painter->diffdir = -1;
    int nmax = 1;
    int d;
    for(d = 0; d < 3; d++) {
        nmax *= (support);
    }
    painter->Npoints = nmax;

    if (painter->support % 2 == 0){
        painter->shift = 0;
    } else {
        painter->shift = 0.5;
    }
}

void
fastpm_painter_init_diff(FastPMPainter * painter, FastPMPainter * base, int diffdir)
{
    *painter = *base;
    painter->diffdir = diffdir;
}

static void
_fill_k(FastPMPainter * painter, double pos[3], int ipos[3], double k[3][64], int diffdir)
{
    PM * pm = painter->pm;
    double gpos[3];
    int d;
    for(d = 0; d < 3; d++) {
        gpos[d] = pos[d] * pm->InvCellSize[d];
        ipos[d] = floor(gpos[d] + painter->shift) - painter->left;
        double dx = gpos[d] - ipos[d];
        int i;
        double sum = 0;
        for(i = 0; i < painter->support; i ++) {
            k[d][i] = painter->kernel(dx - i, painter->invh);
            sum += k[d][i];

            /*
             * norm is still from the true kernel,
             * but we replace the value with the derivative
             * */
            if(d == diffdir) {
                k[d][i] = painter->diff(dx - i, painter->invh) * pm->InvCellSize[d];
            }
        }
        /* normalize the kernel to conserve mass */
        for(i = 0; i < painter->support; i ++) {
                k[d][i] /= sum;
        }
        ipos[d] -= pm->IRegion.start[d];
    }
}

static void
_generic_paint(FastPMPainter * painter, FastPMFloat * canvas, double pos[3], double weight, int diffdir)
{
    PM * pm = painter->pm;
    int ipos[3];
    /* the max support is 32 */
    double k[3][64];

    _fill_k(painter, pos, ipos, k, diffdir);

    int rel[3] = {0, 0, 0};
    int s2 = painter->support;
    while(rel[0] != s2) {
        double kernel = 1.0;
        ptrdiff_t ind = 0;
        int d;
        for(d = 0; d < 3; d++) {
            int r = rel[d];
            int targetpos = ipos[d] + r;
            kernel *= k[d][r];
            while(targetpos >= pm->Nmesh[d]) {
                targetpos -= pm->Nmesh[d];
            }
            while(targetpos < 0) {
                targetpos += pm->Nmesh[d];
            }
            if(UNLIKELY(targetpos >= pm->IRegion.size[d]))
                goto outside;
            if(UNLIKELY(targetpos < 0))
                goto outside;
            ind += pm->IRegion.strides[d] * targetpos;
        }
#pragma omp atomic
        canvas[ind] += weight * kernel;

    outside:
        rel[2] ++;
        if(UNLIKELY(rel[2] == s2)) {
            rel[1] ++;
            rel[2] = 0;
        }
        if(UNLIKELY(rel[1] == s2)) {
            rel[1] = 0;
            rel[0] ++;
        }
        continue;
    }
    return;
}

static double
_generic_readout(FastPMPainter * painter, FastPMFloat * canvas, double pos[3], int diffdir)
{
    PM * pm = painter->pm;
    double value = 0;
    int ipos[3];
    double k[3][64];

    _fill_k(painter, pos, ipos, k, diffdir);

    int rel[3] = {0, 0, 0};

    int s2 = painter->support;
    while(rel[0] != s2) {
        double kernel = 1.0;
        ptrdiff_t ind = 0;
        int d;
        for(d = 0; d < 3; d++) {
            int r = rel[d];

            kernel *= k[d][r];

            int targetpos = ipos[d] + r;

            while(targetpos >= pm->Nmesh[d]) {
                targetpos -= pm->Nmesh[d];
            }
            while(targetpos < 0) {
                targetpos += pm->Nmesh[d];
            }
            if(UNLIKELY(targetpos >= pm->IRegion.size[d])) {
                goto outside;
            }
            if(UNLIKELY(targetpos < 0))
                goto outside;
            ind += pm->IRegion.strides[d] * targetpos;
        }
        value += kernel * canvas[ind];
outside:
        rel[2] ++;
        if(UNLIKELY(rel[2] == s2)) {
            rel[1] ++;
            rel[2] = 0;
        }
        if(UNLIKELY(rel[1] == s2)) {
            rel[1] = 0;
            rel[0] ++;
        }
        continue;
    }
    return value;
}

void
fastpm_paint_local(FastPMPainter * painter, FastPMFloat * canvas,
    FastPMStore * p, size_t size,
    FastPMFieldDescr field)
{
    ptrdiff_t i;
    int ci = fastpm_store_find_column_id(p, field.attribute);

#pragma omp parallel for
    for (i = 0; i < size; i ++) {
        double pos[3];
        double weight;
        if (!field.attribute) {
            weight = fastpm_store_get_mass(p, i);
        } else {
            weight = fastpm_store_get_mass(p, i) * p->_column_info[ci].to_double(p, i, ci, field.memb);
        }
        fastpm_store_get_position(p, i, pos);
        painter->paint(painter, canvas, pos, weight, painter->diffdir);
    }
}

void
fastpm_paint(FastPMPainter * painter, FastPMFloat * canvas,
    FastPMStore * p, FastPMFieldDescr field)
{
    PMGhostData * pgd = pm_ghosts_create(painter->pm, p, p->attributes, painter->support);

    pm_ghosts_send(pgd, p->attributes);

    pm_clear(painter->pm, canvas);

    fastpm_paint_local(painter, canvas, p, p->np, field);
    fastpm_paint_local(painter, canvas, pgd->p, pgd->p->np, field);

    pm_ghosts_free(pgd);
}

/*
 * Readout of the 4-point finite difference gradient of a real-space mesh field.
 *
 * value = sum_i w(i) g(i0 + i), with the mesh gradient
 *   g(j) = [8 (f(j+1) - f(j-1)) - (f(j+2) - f(j-2))] / (12 h)
 * along dir, and w the painter's interpolation weights. This equals the
 * Fourier-space gradient i k_finite with k_finite = (8 sin w - sin 2w) / (6 h)
 * (pmapi.c, gradorder 1) up to rounding, but needs only the potential mesh.
 * Cells outside the local region are skipped: ghosts with support + 4 supply
 * the rest and are reduced back to their owners.
 */
int
fastpm_painter_grad4_support(FastPMPainter * painter)
{
    return painter->support + 4;
}

static double
_grad4_readout(FastPMPainter * painter, FastPMFloat * canvas, double pos[3], int dir)
{
    PM * pm = painter->pm;
    int ipos[3];
    double k[3][64];
    int s = painter->support;
    int d;

    if(painter->kernel == NULL) {
        /* CIC: linear weights, support 2 */
        for(d = 0; d < 3; d ++) {
            double gpos = pos[d] * pm->InvCellSize[d];
            double fl = floor(gpos);
            double dx = gpos - fl;
            ipos[d] = (int) fl - pm->IRegion.start[d];
            k[d][0] = 1 - dx;
            k[d][1] = dx;
        }
    } else {
        _fill_k(painter, pos, ipos, k, -1);
    }

    /* fold the difference stencil into the weights along dir */
    double c[5] = {1. / 12, -8. / 12, 0, 8. / 12, -1. / 12}; /* offsets -2 .. 2 */
    double kd[64 + 4];
    int sd = s + 4;
    int i, m;
    for(i = 0; i < sd; i ++) kd[i] = 0;
    for(i = 0; i < s; i ++) {
        for(m = -2; m <= 2; m ++) {
            kd[i + m + 2] += k[dir][i] * c[m + 2];
        }
    }
    for(i = 0; i < sd; i ++) kd[i] *= pm->InvCellSize[dir];

    int size[3] = {s, s, s};
    int start[3] = {ipos[0], ipos[1], ipos[2]};
    size[dir] = sd;
    start[dir] -= 2;

    double value = 0;
    int r[3];
    for(r[0] = 0; r[0] < size[0]; r[0] ++) {
        double w0 = (dir == 0) ? kd[r[0]] : k[0][r[0]];
        int t0 = start[0] + r[0];
        while(t0 >= pm->Nmesh[0]) t0 -= pm->Nmesh[0];
        while(t0 < 0) t0 += pm->Nmesh[0];
        if(t0 >= pm->IRegion.size[0]) continue;
        for(r[1] = 0; r[1] < size[1]; r[1] ++) {
            double w1 = (dir == 1) ? kd[r[1]] : k[1][r[1]];
            int t1 = start[1] + r[1];
            while(t1 >= pm->Nmesh[1]) t1 -= pm->Nmesh[1];
            while(t1 < 0) t1 += pm->Nmesh[1];
            if(t1 >= pm->IRegion.size[1]) continue;
            ptrdiff_t ind01 = pm->IRegion.strides[0] * t0 + pm->IRegion.strides[1] * t1;
            for(r[2] = 0; r[2] < size[2]; r[2] ++) {
                double w2 = (dir == 2) ? kd[r[2]] : k[2][r[2]];
                int t2 = start[2] + r[2];
                while(t2 >= pm->Nmesh[2]) t2 -= pm->Nmesh[2];
                while(t2 < 0) t2 += pm->Nmesh[2];
                if(t2 >= pm->IRegion.size[2]) continue;
                value += w0 * w1 * w2 * canvas[ind01 + pm->IRegion.strides[2] * t2];
            }
        }
    }
    return value;
}

void
fastpm_readout_local_grad4(FastPMPainter * painter, FastPMFloat * canvas,
    FastPMStore * p, size_t size, FastPMFieldDescr field, int dir)
{
    ptrdiff_t i;
    int ci = fastpm_store_find_column_id(p, field.attribute);

#pragma omp parallel for
    for (i = 0; i < size; i ++) {
        double pos[3];
        fastpm_store_get_position(p, i, pos);
        double weight = _grad4_readout(painter, canvas, pos, dir);
        p->_column_info[ci].from_double(p, i, ci, field.memb, weight);
    }
}

/*
 * The force's readout in one pass (CIC painter only): the three components of the 4-point difference gradient
 * (fastpm_readout_local_grad4) into acc and, if the store has one, the CIC value (fastpm_readout_local) into
 * potential. A particle whose whole stencil (cells -2 .. +3 of its own along every axis) lies in the local region
 * uses the copies below, which do the same floating-point operations in the same order, without the periodic wrap
 * and region tests per cell; any other particle calls the functions above. So the values are the same bits as
 * the four separate passes, and each particle's cells are loaded once instead of four times.
 *
 * The copies are compiled without the tree vectorizers (optimize attribute, GCC): vectorizing the products of a
 * stencil row would keep them from being contracted into the multiply-adds of the scalar loops above, and change
 * the last bits.
 */
static inline double
_cic_red(FastPMFloat const * const d, const int i, const int j, const int k, const double w, PM * pm)
{
    /* REd of painter-cic.c */
    return d[k * pm->IRegion.strides[2] + j * pm->IRegion.strides[1] + i * pm->IRegion.strides[0]] * w;
}

__attribute__((optimize("no-tree-vectorize")))
static inline double
_grad4_inside(PM * pm, FastPMFloat * canvas, const int ipos[3], double k[3][2], int dir)
{
    /* _grad4_readout with CIC weights (support 2) */
    double c[5] = {1. / 12, -8. / 12, 0, 8. / 12, -1. / 12}; /* offsets -2 .. 2 */
    double kd[6];
    int i, m;
    for(i = 0; i < 6; i ++) kd[i] = 0;
    for(i = 0; i < 2; i ++) {
        for(m = -2; m <= 2; m ++) {
            kd[i + m + 2] += k[dir][i] * c[m + 2];
        }
    }
    for(i = 0; i < 6; i ++) kd[i] *= pm->InvCellSize[dir];
    const double * w[3] = {k[0], k[1], k[2]};
    int size[3] = {2, 2, 2};
    int start[3] = {ipos[0], ipos[1], ipos[2]};
    w[dir] = kd;
    size[dir] = 6;
    start[dir] -= 2;
    double value = 0;
    int r0, r1, r2;
    for(r0 = 0; r0 < size[0]; r0 ++) {
        double w0 = w[0][r0];
        int t0 = start[0] + r0;
        for(r1 = 0; r1 < size[1]; r1 ++) {
            double w1 = w[1][r1];
            int t1 = start[1] + r1;
            ptrdiff_t ind01 = pm->IRegion.strides[0] * t0 + pm->IRegion.strides[1] * t1;
            for(r2 = 0; r2 < size[2]; r2 ++) {
                double w2 = w[2][r2];
                int t2 = start[2] + r2;
                value += w0 * w1 * w2 * canvas[ind01 + pm->IRegion.strides[2] * t2];
            }
        }
    }
    return value;
}

__attribute__((optimize("no-tree-vectorize")))
static inline double
_cic_inside(PM * pm, FastPMFloat * canvas, const int ipos[3], double k[3][2])
{
    /* cic_readout_tuned (painter-cic.c) with all eight cells in the region; T = k[.][0], D = k[.][1] */
    double T[3] = {k[0][0], k[1][0], k[2][0]};
    double D[3] = {k[0][1], k[1][1], k[2][1]};
    int IJK[3] = {ipos[0], ipos[1], ipos[2]};
    int IJK1[3] = {ipos[0] + 1, ipos[1] + 1, ipos[2] + 1};
    double value = 0;
    value += _cic_red(canvas, IJK[0], IJK[1],  IJK[2],  T[2]*T[0]*T[1], pm);
    value += _cic_red(canvas, IJK[0], IJK[1],  IJK1[2], D[2]*T[0]*T[1], pm);
    value += _cic_red(canvas, IJK[0], IJK1[1], IJK[2],  T[2]*T[0]*D[1], pm);
    value += _cic_red(canvas, IJK[0], IJK1[1], IJK1[2], D[2]*T[0]*D[1], pm);
    value += _cic_red(canvas, IJK1[0], IJK[1],  IJK[2],  T[2]*D[0]*T[1], pm);
    value += _cic_red(canvas, IJK1[0], IJK[1],  IJK1[2], D[2]*D[0]*T[1], pm);
    value += _cic_red(canvas, IJK1[0], IJK1[1], IJK[2],  T[2]*D[0]*D[1], pm);
    value += _cic_red(canvas, IJK1[0], IJK1[1], IJK1[2], D[2]*D[0]*D[1], pm);
    return value;
}

int
fastpm_painter_has_grad4_all(FastPMPainter * painter)
{
    return painter->kernel == NULL && painter->diffdir < 0 && painter->support == 2;
}

__attribute__((optimize("no-tree-vectorize")))
void
fastpm_readout_local_grad4_all(FastPMPainter * painter, FastPMFloat * canvas, FastPMStore * p, size_t size, int nthreads)
{
    PM * pm = painter->pm;
    if(!fastpm_painter_has_grad4_all(painter))
        fastpm_raise(-1, "fastpm_readout_local_grad4_all needs the CIC painter\n");
    int ca = fastpm_store_find_column_id(p, COLUMN_ACC);
    int cp = p->potential ? fastpm_store_find_column_id(p, COLUMN_POTENTIAL) : -1;
    int fast = pm->IRegion.start[2] == 0;   /* cic_readout_tuned takes the region to start at 0 along z */
    ptrdiff_t i;
    int nth = 1;
#ifdef _OPENMP
    nth = nthreads > 0 ? nthreads : omp_get_max_threads();
#endif

#pragma omp parallel for num_threads(nth)
    for (i = 0; i < size; i ++) {
        double pos[3];
        fastpm_store_get_position(p, i, pos);
        int ipos[3], d, inside = fast;
        double k[3][2];
        for(d = 0; d < 3; d ++) {
            /* the CIC weights of _grad4_readout; cic_readout_tuned's D and T are the same values */
            double gpos = pos[d] * pm->InvCellSize[d];
            double fl = floor(gpos);
            double dx = gpos - fl;
            ipos[d] = (int) fl - pm->IRegion.start[d];
            k[d][0] = 1 - dx;
            k[d][1] = dx;
            if(ipos[d] < 2 || ipos[d] + 3 >= pm->IRegion.size[d]) inside = 0;
        }
        if(inside) {
            for(d = 0; d < 3; d ++)
                p->_column_info[ca].from_double(p, i, ca, d, _grad4_inside(pm, canvas, ipos, k, d));
            if(cp >= 0)
                p->_column_info[cp].from_double(p, i, cp, 0, _cic_inside(pm, canvas, ipos, k));
        } else {
            for(d = 0; d < 3; d ++)
                p->_column_info[ca].from_double(p, i, ca, d, _grad4_readout(painter, canvas, pos, d));
            if(cp >= 0)
                p->_column_info[cp].from_double(p, i, cp, 0, painter->readout(painter, canvas, pos, painter->diffdir));
        }
    }
}

void
fastpm_readout_local(FastPMPainter * painter, FastPMFloat * canvas,
    FastPMStore * p, size_t size,
    FastPMFieldDescr field)
{

    ptrdiff_t i;
    int ci = fastpm_store_find_column_id(p, field.attribute);

#pragma omp parallel for
    for (i = 0; i < size; i ++) {
        double pos[3];
        fastpm_store_get_position(p, i, pos);
        double weight = painter->readout(painter, canvas, pos, painter->diffdir);
        // printf("ci = %d, weight = %g pos = %g %g %g\n", ci, weight, pos[0], pos[1], pos[2]);
        p->_column_info[ci].from_double(p, i, ci, field.memb, weight);
    }
}
