/*
 * Gaussian white noise in Fourier space, identical to the noise of
 * pkdgrav3's IC generator (pkdgrav3 ic/whitenoise.cxx, NoiseGenerator).
 *
 * pkdgrav3 stores the half-complex axis along x (its array dimension 0) and
 * generates one pencil of modes kx = 0 .. N/2 for every (ky, kz), from an
 * MRG32k3a stream (RngStream) that is reset and advanced by 2^40 jj + 2^20 kk
 * for each pencil. pkdgrav3 calls RngStream_IncreasedPrecis only without
 * USE_SINGLE, and mdl2/mdl_config.h.in always defines USE_SINGLE, so standard
 * builds (including the pawna production build) use plain precision.
 * Verified against the pawna production binary (128^3 ICs, seed 63048). FastPM's half-complex axis is z, so a FastPM mode (i, j, k) with
 * i <= N/2 is element i of pkdgrav3 pencil (j, k); a mode with i > N/2 is the
 * complex conjugate of element N - i of pencil (-j, -k).
 *
 * Normalisation and sign: both codes use <|n_k|^2> = 1 and
 * delta(x) = sum_k delta_k exp(+i k x). pkdgrav3 sets Phi1_k = n_k amp / (-k^2)
 * with nabla^2 Phi1 = -delta, i.e. delta_k = -n_k amp; FastPM uses
 * delta_k = w_k sqrt(P(k) / V), so we store w_k = -n_k.
 *
 * Positions: pkdgrav3 samples the displacement at grid point i and puts the
 * particle at (i + 0.5) L / N; FastPM (shift = false) puts it at i L / N.
 * The two particle sets differ by a uniform translation of half a cell.
 * Particle IDs: pkdgrav3 ix + N (iy + N iz); FastPM iz + N (iy + N ix).
 */
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <fastpm/libfastpm.h>
#include <fastpm/logging.h>
#include "pmpfft.h"
#include "pkd_rngstream.h"

typedef struct { float re; float im; } pkdcf;

/* pairc() of whitenoise.cxx; float arithmetic as there. */
static pkdcf
pkd_pairc(RngStream g, int bFixed, float fPhase)
{
    float x1, x2, w;
    do {
        x1 = 2.0 * RngStream_RandU01(g) - 1.0;
        x2 = 2.0 * RngStream_RandU01(g) - 1.0;
        w = x1 * x1 + x2 * x2;
    } while (w >= 1.0 || w == 0.0);
    pkdcf r;
    if(!bFixed) {
        w = sqrtf(-logf(w) / w);
        r.re = w * x1;
        r.im = w * x2;
    } else {
        float theta = atan2f(x2, x1) + fPhase;
        r.re = cosf(theta);
        r.im = sinf(theta);
    }
    return r;
}

static inline pkdcf pkd_conj(pkdcf a) { a.im = -a.im; return a; }

/* pencilNoise() of whitenoise.cxx: out[0 .. N/2] for pencil (j, k). */
static void
pkd_pencil_noise(RngStream g, int nGrid, int j, int k, int bFixed, float fPhase, pkdcf * out)
{
    const int iNyquist = nGrid / 2;
    int jj = j <= iNyquist ? j * 2 : (nGrid - j) * 2 % nGrid + 1;
    int kk = k <= iNyquist ? k * 2 : (nGrid - k) * 2 % nGrid + 1;
    pkdcf v_ny, v_wn;

    RngStream_ResetStartStream(g);
    if (k <= iNyquist && (k % iNyquist != 0 || j <= iNyquist)) { /* positive zone */
        RngStream_AdvanceState(g, 0, (1LL << 40) * jj + (1LL << 20) * kk);
        v_ny = pkd_pairc(g, bFixed, fPhase);
        v_wn = pkd_pairc(g, bFixed, fPhase);
        if ((j == 0 || j == iNyquist) && (k == 0 || k == iNyquist)) {
            v_ny.im = 0;
            v_wn.im = 0;
            if (k == 0 && j == 0) { v_wn.re = 0; }
        }
    } else { /* complex conjugates */
        int jjc = j <= iNyquist ? j * 2 + 1 : (nGrid - j) % nGrid * 2;
        int kkc = k <= iNyquist ? k * 2 + 1 : (nGrid - k) % nGrid * 2;
        if (k % iNyquist == 0) kkc = kk;
        if (j % iNyquist == 0) jjc = jj;
        RngStream_AdvanceState(g, 0, (1LL << 40) * jjc + (1LL << 20) * kkc);
        v_ny = pkd_conj(pkd_pairc(g, bFixed, fPhase));
        v_wn = pkd_conj(pkd_pairc(g, bFixed, fPhase));
        RngStream_ResetStartStream(g);
        RngStream_AdvanceState(g, 0, (1LL << 40) * jj + (1LL << 20) * kk);
        pkd_pairc(g, bFixed, fPhase);
        pkd_pairc(g, bFixed, fPhase); /* burn the two samples not used */
    }
    out[iNyquist] = v_ny;
    out[0] = v_wn;
    int i;
    for(i = 1; i < iNyquist; i ++) out[i] = pkd_pairc(g, bFixed, fPhase);
}

static RngStream
pkd_make_stream(unsigned long seed)
{
    unsigned long fullKey[6] = {seed, seed, seed, seed, seed, seed};
    RngStream g = RngStream_CreateStream("IC");
#ifdef PKDGRAV3_INCREASED_PRECISION
    RngStream_IncreasedPrecis(g, 1);
#endif
    RngStream_SetSeed(g, fullKey);
    return g;
}

void
fastpm_ic_fill_pkdgrav3(PM * pm, FastPMFloat * delta_k, unsigned long seed, int bFixed, double fPhase)
{
    const ptrdiff_t N = pm->Nmesh[0];
    if(pm->Nmesh[1] != N || pm->Nmesh[2] != N || N % 2 != 0) {
        fastpm_raise(-1, "pkdgrav3 white noise needs an even cubic mesh.\n");
    }
    const ptrdiff_t iNyquist = N / 2;

    memset(delta_k, 0, pm_allocsize(pm) * sizeof(delta_k[0]));

    const ptrdiff_t * start = pm->ORegion.start;
    const ptrdiff_t * size = pm->ORegion.size;
    const ptrdiff_t * strides = pm->ORegion.strides;

    /* does the local x range hold modes i <= N/2 and/or i > N/2 ? */
    const int need_direct = start[0] <= iNyquist && size[0] > 0;
    const int need_conj = start[0] + size[0] - 1 > iNyquist && size[0] > 0;

    int nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
#endif
    /* RngStream_CreateStream touches a global state: create the streams serially. */
    RngStream * streams = malloc(sizeof(RngStream) * nthreads);
    int t;
    for(t = 0; t < nthreads; t ++) streams[t] = pkd_make_stream(seed);

    const ptrdiff_t npencil = size[1] * size[2];

#pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        RngStream g = streams[tid];
        pkdcf * pen = malloc(sizeof(pkdcf) * (iNyquist + 1));
        ptrdiff_t p;
#pragma omp for schedule(dynamic, 16)
        for(p = 0; p < npencil; p ++) {
            ptrdiff_t j = start[1] + p / size[2];
            ptrdiff_t k = start[2] + p % size[2];
            ptrdiff_t i;
            if(need_direct) {
                pkd_pencil_noise(g, N, j, k, bFixed, fPhase, pen);
                for(i = start[0]; i < start[0] + size[0] && i <= iNyquist; i ++) {
                    ptrdiff_t ip = strides[0] * (i - start[0])
                                 + strides[1] * (j - start[1])
                                 + strides[2] * (k - start[2]);
                    delta_k[2 * ip + 0] = -pen[i].re;
                    delta_k[2 * ip + 1] = -pen[i].im;
                }
            }
            if(need_conj) {
                pkd_pencil_noise(g, N, (N - j) % N, (N - k) % N, bFixed, fPhase, pen);
                for(i = iNyquist + 1 > start[0] ? iNyquist + 1 : start[0];
                    i < start[0] + size[0]; i ++) {
                    ptrdiff_t ip = strides[0] * (i - start[0])
                                 + strides[1] * (j - start[1])
                                 + strides[2] * (k - start[2]);
                    delta_k[2 * ip + 0] = -pen[N - i].re;
                    delta_k[2 * ip + 1] = pen[N - i].im;
                }
            }
        }
        free(pen);
    }
    for(t = 0; t < nthreads; t ++) RngStream_DeleteStream(&streams[t]);
    free(streams);
}
