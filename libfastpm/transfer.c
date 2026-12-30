#include <math.h>
#include <stdlib.h>
#include <fastpm/libfastpm.h>
#include <fastpm/logging.h>
#include "pmpfft.h"
#include "pmkrows.h"

void
fastpm_apply_smoothing_transfer(PM * pm, FastPMFloat * from, FastPMFloat * to, double sml)
{

#pragma omp parallel
    {
        PMKIter kiter;
        pm_kiter_init(pm, &kiter);
        int d;
        int i;
        double *kernel[3];
        for(d = 0; d < 3; d ++) {
            kernel[d] = malloc(sizeof(double) * pm->Nmesh[d]);
            for(i = 0; i < pm->Nmesh[d]; i ++) {
                double kk = kiter.kk[d][i];
                kernel[d][i] = exp(- 0.5 * kk * sml * sml);
            }
        }
        for(;
            !pm_kiter_stop(&kiter);
            pm_kiter_next(&kiter)) {
            int dir;
            double smth = 1.0;
            for(dir = 0; dir < 3; dir++)
                smth *= kernel[dir][kiter.iabs[dir]];

            to[kiter.ind + 0] = from[kiter.ind + 0] * smth;
            to[kiter.ind + 1] = from[kiter.ind + 1] * smth;
        }
        for(d = 0; d < 3; d ++) {
            free(kernel[d]);
        }
    }
}

void
fastpm_apply_lowpass_transfer(PM * pm, FastPMFloat * from, FastPMFloat * to, double kth)
{
    double kth2 = kth * kth;
#pragma omp parallel 
    {
        PMKIter kiter;
        pm_kiter_init(pm, &kiter);
        for(;
            !pm_kiter_stop(&kiter);
            pm_kiter_next(&kiter)) {
            int dir;
            double smth = 1.0;
            double kk = 0;
            for(dir = 0; dir < 3; dir++) {
                kk += kiter.kk[dir][kiter.iabs[dir]];
            }
            if(kk < kth2) smth = 1;
            else smth = 0;
            to[kiter.ind + 0] = from[kiter.ind + 0] * smth;
            to[kiter.ind + 1] = from[kiter.ind + 1] * smth;
        }
    }
}

static double sinc_unnormed(double x) {
    if(x < 1e-5 && x > -1e-5) {
        double x2 = x * x;
        return 1.0 - x2 / 6. + x2  * x2 / 120.;
    } else {
        return sin(x) / x;
    }
}


void 
fastpm_apply_decic_transfer(PM * pm, FastPMFloat * from, FastPMFloat * to) 
{

#pragma omp parallel 
    {
        PMKIter kiter;
        pm_kiter_init(pm, &kiter);
        int d;
        int i;
        double *kernel[3];
        for(d = 0; d < 3; d ++) {
            kernel[d] = malloc(sizeof(double) * pm->Nmesh[d]);
            for(i = 0; i < pm->Nmesh[d]; i ++) {
                double w = kiter.k[d][i] * pm->BoxSize[d] / pm->Nmesh[d];
                double cic = sinc_unnormed(0.5 * w);
                /* Watchout: this does divide by sinc, not sinc 2, */
                kernel[d][i] = 1.0 / pow(cic, 2);
            }
        }
        if(pm_kiter_fast_axis(pm) == 0) {
            /* rows along x (pmkrows.h): the loop below, mode by mode (products only, in its order) */
            PMKRow row;
            while(pm_kiter_next_row(&kiter, &row)) {
                const double * k0 = kernel[0] + row.iabs[0];
                const double k1 = kernel[1][row.iabs[1]], k2 = kernel[2][row.iabs[2]];
                FastPMFloat * f = from + row.ind, * t = to + row.ind;
                ptrdiff_t r;
                for(r = 0; r < row.n; r ++) {
                    double smth = 1.0;
                    smth *= k0[r];
                    smth *= k1;
                    smth *= k2;
                    t[2 * r + 0] = f[2 * r + 0] * smth;
                    t[2 * r + 1] = f[2 * r + 1] * smth;
                }
            }
        } else
        for(;
            !pm_kiter_stop(&kiter);
            pm_kiter_next(&kiter)) {
            int dir;
            double smth = 1.0;
            for(dir = 0; dir < 3; dir++) 
                smth *= kernel[dir][kiter.iabs[dir]];

            /* - i k[d] */
            to[kiter.ind + 0] = from[kiter.ind + 0] * smth;
            to[kiter.ind + 1] = from[kiter.ind + 1] * smth;
        }
        for(d = 0; d < 3; d ++) {
            free(kernel[d]);
        }
    }
}

void 
fastpm_apply_cic_transfer(PM * pm, FastPMFloat * from, FastPMFloat * to) 
{

#pragma omp parallel 
    {
        PMKIter kiter;
        pm_kiter_init(pm, &kiter);
        int d;
        int i;
        double *kernel[3];
        for(d = 0; d < 3; d ++) {
            kernel[d] = malloc(sizeof(double) * pm->Nmesh[d]);
            for(i = 0; i < pm->Nmesh[d]; i ++) {
                double w = kiter.k[d][i] * pm->BoxSize[d] / pm->Nmesh[d];
                double cic = sinc_unnormed(0.5 * w);
                /* Watchout: this does divide by sinc, not sinc 2, */
                kernel[d][i] = pow(cic, 2);
            }
        }
        if(pm_kiter_fast_axis(pm) == 0) {
            /* rows along x (pmkrows.h): the loop below, mode by mode (products only, in its order) */
            PMKRow row;
            while(pm_kiter_next_row(&kiter, &row)) {
                const double * k0 = kernel[0] + row.iabs[0];
                const double k1 = kernel[1][row.iabs[1]], k2 = kernel[2][row.iabs[2]];
                FastPMFloat * f = from + row.ind, * t = to + row.ind;
                ptrdiff_t r;
                for(r = 0; r < row.n; r ++) {
                    double smth = 1.0;
                    smth *= k0[r];
                    smth *= k1;
                    smth *= k2;
                    t[2 * r + 0] = f[2 * r + 0] * smth;
                    t[2 * r + 1] = f[2 * r + 1] * smth;
                }
            }
        } else
        for(;
            !pm_kiter_stop(&kiter);
            pm_kiter_next(&kiter)) {
            int dir;
            double smth = 1.0;
            for(dir = 0; dir < 3; dir++) 
                smth *= kernel[dir][kiter.iabs[dir]];

            /* - i k[d] */
            to[kiter.ind + 0] = from[kiter.ind + 0] * smth;
            to[kiter.ind + 1] = from[kiter.ind + 1] * smth;
        }
        for(d = 0; d < 3; d ++) {
            free(kernel[d]);
        }
    }
}

/* fastpm_apply_cic_transfer(fastpm_apply_decic_transfer(from)) in one pass over the modes, with the same bits: the
 * same kernels, and the decic result stored as FastPMFloat before the cic factor, as the two passes store it
 * (multiplications only, so nothing can be contracted). For a force whose event handlers do not read delta_k. */
void
fastpm_apply_decic_cic_transfer(PM * pm, FastPMFloat * from, FastPMFloat * to)
{

#pragma omp parallel
    {
        PMKIter kiter;
        pm_kiter_init(pm, &kiter);
        int d;
        int i;
        double *kdecic[3], *kcic[3];
        for(d = 0; d < 3; d ++) {
            kdecic[d] = malloc(sizeof(double) * pm->Nmesh[d]);
            kcic[d] = malloc(sizeof(double) * pm->Nmesh[d]);
            for(i = 0; i < pm->Nmesh[d]; i ++) {
                double w = kiter.k[d][i] * pm->BoxSize[d] / pm->Nmesh[d];
                double cic = sinc_unnormed(0.5 * w);
                kdecic[d][i] = 1.0 / pow(cic, 2);
                kcic[d][i] = pow(cic, 2);
            }
        }
        if(pm_kiter_fast_axis(pm) == 0) {
            /* rows along x (pmkrows.h): the loop below, mode by mode */
            PMKRow row;
            while(pm_kiter_next_row(&kiter, &row)) {
                const double * d0 = kdecic[0] + row.iabs[0], * c0 = kcic[0] + row.iabs[0];
                const double d1 = kdecic[1][row.iabs[1]], d2 = kdecic[2][row.iabs[2]];
                const double c1 = kcic[1][row.iabs[1]], c2 = kcic[2][row.iabs[2]];
                FastPMFloat * f = from + row.ind, * t = to + row.ind;
                ptrdiff_t r;
                for(r = 0; r < row.n; r ++) {
                    double sdecic = 1.0, scic = 1.0;
                    sdecic *= d0[r];
                    sdecic *= d1;
                    sdecic *= d2;
                    scic *= c0[r];
                    scic *= c1;
                    scic *= c2;
                    t[2 * r + 0] = f[2 * r + 0] * sdecic;
                    t[2 * r + 1] = f[2 * r + 1] * sdecic;
                    __asm__ __volatile__("" ::: "memory");
                    t[2 * r + 0] = t[2 * r + 0] * scic;
                    t[2 * r + 1] = t[2 * r + 1] * scic;
                }
            }
        } else
        for(;
            !pm_kiter_stop(&kiter);
            pm_kiter_next(&kiter)) {
            int dir;
            double sdecic = 1.0, scic = 1.0;
            for(dir = 0; dir < 3; dir++)
                sdecic *= kdecic[dir][kiter.iabs[dir]];
            for(dir = 0; dir < 3; dir++)
                scic *= kcic[dir][kiter.iabs[dir]];

            /* the decic result stored as FastPMFloat and read back: gcc 11.4 (-O3 -march=native) dropped the rounding
             * of a FastPMFloat temporary between the two factors when it vectorized the pair, so a barrier makes
             * the second factor read the rounded value from memory, as the separate cic pass does */
            to[kiter.ind + 0] = from[kiter.ind + 0] * sdecic;
            to[kiter.ind + 1] = from[kiter.ind + 1] * sdecic;
            __asm__ __volatile__("" ::: "memory");
            to[kiter.ind + 0] = to[kiter.ind + 0] * scic;
            to[kiter.ind + 1] = to[kiter.ind + 1] * scic;
        }
        for(d = 0; d < 3; d ++) {
            free(kdecic[d]);
            free(kcic[d]);
        }
    }
}

void
fastpm_apply_diff_transfer(PM * pm, FastPMFloat * from, FastPMFloat * to, int dir, int order)
{
    /* order = 0: ~ k gives an IC that agrees with linear theory better
     * than
     * order = 1: ~ diff_kernel(k) 
     * */
    ptrdiff_t * Nmesh = pm_nmesh(pm);
#pragma omp parallel
    {
        PMKIter kiter;
        pm_kiter_init(pm, &kiter);
        float ** klist [2] = {kiter.k, kiter.k_finite};
        for(;
            !pm_kiter_stop(&kiter);
            pm_kiter_next(&kiter)) {
            double k_finite = klist[order][dir][kiter.iabs[dir]];
            /* i k[d] */
            if(
                kiter.iabs[0] == (Nmesh[0] - kiter.iabs[0]) % Nmesh[0] &&
                kiter.iabs[1] == (Nmesh[1] - kiter.iabs[1]) % Nmesh[1] &&
                kiter.iabs[2] == (Nmesh[2] - kiter.iabs[2]) % Nmesh[2]
            ) {
                /* We are at the nyquist and the diff operator shall be zero;
                 * otherwise the force is not real! */
                to[kiter.ind + 0] = 0;
                to[kiter.ind + 1] = 0;
            } {
                FastPMFloat tmp[2];
                tmp[0] = - from[kiter.ind + 1] * (k_finite);
                tmp[1] =   from[kiter.ind + 0] * (k_finite);
                to[kiter.ind + 0] = tmp[0];
                to[kiter.ind + 1] = tmp[1];
            }
        }
    }
}

void
fastpm_apply_laplace_transfer(PM * pm, FastPMFloat * from, FastPMFloat * to, int order)
{
    /* order = 0: 1 / kk gives an IC that agrees with linear theory better
     * at intermidiate scales (desi-cosmosim email archives).
     * than
     * order = 1: 1 / sinc(kk) used in original FastPM;
     * */

#pragma omp parallel
    {
        PMKIter kiter;
        pm_kiter_init(pm, &kiter);
        float ** kklist [3] = {kiter.kk, kiter.kk_finite, kiter.kk_finite2};
        if(pm_kiter_fast_axis(pm) == 0) {
            /* rows along x (pmkrows.h): the loop below, mode by mode */
            PMKRow row;
            while(pm_kiter_next_row(&kiter, &row)) {
                const float * t0 = kklist[order][0] + row.iabs[0];
                const double k1 = kklist[order][1][row.iabs[1]], k2 = kklist[order][2][row.iabs[2]];
                FastPMFloat * f = from + row.ind, * t = to + row.ind;
                ptrdiff_t r;
                for(r = 0; r < row.n; r ++) {
                    double kk_finite = 0;
                    kk_finite += t0[r];
                    kk_finite += k1;
                    kk_finite += k2;
                    if(LIKELY(kk_finite != 0)) {
                        t[2 * r + 0] = f[2 * r + 0] * (1 / kk_finite);
                        t[2 * r + 1] = f[2 * r + 1] * (1 / kk_finite);
                    } else {
                        t[2 * r + 0] = 0;
                        t[2 * r + 1] = 0;
                    }
                }
            }
        } else
        for(;
            !pm_kiter_stop(&kiter);
            pm_kiter_next(&kiter)) {
            int d;
            double kk_finite = 0;
            for(d = 0; d < 3; d++) {
                kk_finite += kklist[order][d][kiter.iabs[d]];
            }
            ptrdiff_t ind = kiter.ind;
            /* 1 / k2 */
            if(LIKELY(kk_finite != 0)) {
                to[ind + 0] = from[ind + 0] * (1 / kk_finite);
                to[ind + 1] = from[ind + 1] * (1 / kk_finite);
            } else {
                to[ind + 0] = 0;
                to[ind + 1] = 0;
            }
        }
    }
}

void
fastpm_apply_any_transfer(PM * pm, FastPMFloat * from, FastPMFloat * to, fastpm_fkfunc func, void * data)
{
#pragma omp parallel
    {
        PMKIter kiter;
        pm_kiter_init(pm, &kiter);
        for(;
            !pm_kiter_stop(&kiter);
            pm_kiter_next(&kiter)) {
            int dir;
            double smth = 1.0;
            double kk = 0;
            for(dir = 0; dir < 3; dir++) {
                kk += kiter.kk[dir][kiter.iabs[dir]];
            }
            double k = sqrt(kk);
            smth = func(k, data);
            to[kiter.ind + 0] = from[kiter.ind + 0] * smth;
            to[kiter.ind + 1] = from[kiter.ind + 1] * smth;
        }
    }
}

void
fastpm_apply_multiply_transfer(PM * pm, FastPMFloat * from, FastPMFloat * to, double value)
{
    ptrdiff_t i;
#pragma omp parallel for
    for(i = 0; i < pm_allocsize(pm); i ++) {
        to[i] = from[i] * value;
    }
}

void
fastpm_apply_normalize_transfer(PM * pm, FastPMFloat * from, FastPMFloat * to)
{
    double Norm = 0;
#pragma omp parallel reduction(+: Norm)
    {
        PMKIter kiter;
        pm_kiter_init(pm, &kiter);
        for(;
            !pm_kiter_stop(&kiter);
            pm_kiter_next(&kiter)) {
            int dir;
            double kk = 0;
            for(dir = 0; dir < 3; dir++) {
                kk += kiter.kk[dir][kiter.iabs[dir]];
            }
            if(kk == 0) {
                Norm += from[kiter.ind + 0];
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &Norm, 1, MPI_DOUBLE, MPI_SUM, pm_comm(pm));
    if(Norm == 0) {
        fastpm_raise(-1, "It makes no sense to normalize a field with a mean of zero.");
    }
    fastpm_apply_multiply_transfer(pm, from, to, 1 / Norm);
}

void
fastpm_apply_c2r_weight_transfer(PM * pm, FastPMFloat * from, FastPMFloat * to)
{
    ptrdiff_t * Nmesh = pm_nmesh(pm);

#pragma omp parallel
    {
        PMKIter kiter;
        pm_kiter_init(pm, &kiter);
        for(;
            !pm_kiter_stop(&kiter);
            pm_kiter_next(&kiter)) {
            /* usually each mode in the complex array moves its dual mode too, */
            double weight = 2.0;
            /* but if my dual is myself, then I am used once */
            if(
                kiter.iabs[0] == (Nmesh[0] - kiter.iabs[0]) % Nmesh[0] &&
                kiter.iabs[1] == (Nmesh[1] - kiter.iabs[1]) % Nmesh[1] &&
                kiter.iabs[2] == (Nmesh[2] - kiter.iabs[2]) % Nmesh[2]
            ) {
                weight = 1.0;
/*                fastpm_ilog(0, "weight == 1 mode found at %td %td %td\n", kiter.iabs[0], kiter.iabs[1], kiter.iabs[2]); */
            }
            to[kiter.ind + 0] = weight * from[kiter.ind + 0];
            to[kiter.ind + 1] = weight * from[kiter.ind + 1];
        }
    }
}

void
fastpm_apply_modify_mode_transfer(PM * pm, FastPMFloat * from, FastPMFloat * to, ptrdiff_t * mode, double value)
{
    fastpm_apply_set_mode_transfer(pm, from, to, mode, value, 0);
}

/* method == 0 for override, method == 1 for add;
 * always use get_mode_transfer to check the result -- this doesn't guarentee setting the mode
 * to the value (because not all modes are free.
 * */
void
fastpm_apply_set_mode_transfer(PM * pm, FastPMFloat * from, FastPMFloat * to, ptrdiff_t * mode, double value, int method)
{
    ptrdiff_t * Nmesh = pm_nmesh(pm);
    if(
        mode[0] == (Nmesh[0] - mode[0]) % Nmesh[0] &&
        mode[1] == (Nmesh[1] - mode[1]) % Nmesh[1] &&
        mode[2] == (Nmesh[2] - mode[2]) % Nmesh[2]
    ) {
        if(mode[3] == 1) {
            /* These modes are purely real, thus we can not set the imag part to non-zero */
            method = 0;
            value = 0;
        }
    }
#pragma omp parallel
    {
        PMKIter kiter;
        pm_kiter_init(pm, &kiter);
        for(;
            !pm_kiter_stop(&kiter);
            pm_kiter_next(&kiter)) {
            to[kiter.ind + 0] = from[kiter.ind + 0];
            to[kiter.ind + 1] = from[kiter.ind + 1];

            if((
                kiter.iabs[0] == mode[0] &&
                kiter.iabs[1] == mode[1] &&
                kiter.iabs[2] == mode[2]
            )) {
                if(method == 0)
                    to[kiter.ind + mode[3]] = value;
                else
                    to[kiter.ind + mode[3]] += value;
            }
            if((
                kiter.iabs[0] == (Nmesh[0] - mode[0]) % Nmesh[0] &&
                kiter.iabs[1] == (Nmesh[1] - mode[1]) % Nmesh[1] &&
                kiter.iabs[2] == (Nmesh[2] - mode[2]) % Nmesh[2]
            )) {
                /* conjugate plane */
                if(method == 0)
                    to[kiter.ind + mode[3]] = value * ((mode[3] == 0)?1:-1);
                else
                    to[kiter.ind + mode[3]] += value * ((mode[3] == 0)?1:-1);
            }
        }
    }
}

double
fastpm_apply_get_mode_transfer(PM * pm, FastPMFloat * from, ptrdiff_t * mode)
{
    double result = 0.0;

#pragma omp parallel
    {
        PMKIter kiter;
        pm_kiter_init(pm, &kiter);
        for(;
            !pm_kiter_stop(&kiter);
            pm_kiter_next(&kiter)) {

            if((
                kiter.iabs[0] == mode[0] &&
                kiter.iabs[1] == mode[1] &&
                kiter.iabs[2] == mode[2]
            )) {
                result = from[kiter.ind + mode[3]];
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_DOUBLE, MPI_SUM, pm_comm(pm));
    return result;
}

