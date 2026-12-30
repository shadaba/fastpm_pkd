/* fastpm_store_summary's loop (store.c) for the force's diagnostics: the position range (min, max with fmin and fmax,
 * libm calls without -ffast-math) and the velocity dispersion (sums), against store.c's inline comparisons, which
 * compute what glibc's x86-64 fmin and fmax do (minsd / maxsd: the second operand on ties; the first if the second is a
 * NaN).
 * Float columns of np particles, one core; the results compared bit for bit, on data with -0.0, +0.0 and a NaN.
 *     bsum <np> */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t z = 88172645463325252ULL;
static double u01(void) { z ^= z << 13; z ^= z >> 7; z ^= z << 17; return (z >> 11) * (1.0 / 9007199254740992.0); }

/* store.c's loop for one float column of 3 members, as compiled there (need_* from fmt) */
__attribute__((noinline)) static void
summ_old(const float * col, long np, int need_min, int need_max, int need_sum, double * tmin, double * tmax,
         double * tsum1, double * tsum2)
{
    long i;
    for(i = 0; i < np; i ++) {
        int d;
        for(d = 0; d < 3; d ++) {
            double value = (double) col[3 * i + d];
            if(need_sum) { tsum1[d] += value; tsum2[d] += value * value; }
            if(need_min) tmin[d] = fmin(tmin[d], value);
            if(need_max) tmax[d] = fmax(tmax[d], value);
        }
    }
}

/* store.c's summary_min and summary_max (v43) */
static inline double min_x86(double x, double y) { return (x < y || y != y) ? x : y; }
static inline double max_x86(double x, double y) { return (x > y || y != y) ? x : y; }

__attribute__((noinline)) static void
summ_new(const float * col, long np, int need_min, int need_max, int need_sum, double * tmin, double * tmax,
         double * tsum1, double * tsum2)
{
    long i;
    for(i = 0; i < np; i ++) {
        int d;
        for(d = 0; d < 3; d ++) {
            double value = (double) col[3 * i + d];
            if(need_sum) { tsum1[d] += value; tsum2[d] += value * value; }
            if(need_min) tmin[d] = min_x86(tmin[d], value);
            if(need_max) tmax[d] = max_x86(tmax[d], value);
        }
    }
}

static int same(const double * a, const double * b, int n) { return memcmp(a, b, sizeof(double) * n) == 0; }

static void edge(void) {
    double v[] = {-0.0, 0.0, 1.0, -1.0, NAN, INFINITY, -INFINITY, 1e-310, -1e-310};
    int n = sizeof(v) / sizeof(v[0]), a, b, bad = 0;
    for(a = 0; a < n; a ++) for(b = 0; b < n; b ++) {
        double f = fmin(v[a], v[b]), g = min_x86(v[a], v[b]);
        double F = fmax(v[a], v[b]), G = max_x86(v[a], v[b]);
        if(memcmp(&f, &g, 8) || memcmp(&F, &G, 8)) {
            bad ++;
            printf("  edge differs: x %g y %g: fmin %g min %g; fmax %g max %g\n", v[a], v[b], f, g, F, G);
        }
    }
    printf("edge cases: %d of %d pairs differ\n", bad, n * n);
}

int main(int argc, char ** argv) {
    long np = argc > 1 ? atol(argv[1]) : 16500000;
    float * x = malloc(sizeof(float) * 3 * np), * v = malloc(sizeof(float) * 3 * np);
    long i;
    for(i = 0; i < 3 * np; i ++) { x[i] = (float) (u01() * 50.0); v[i] = (float) ((u01() - 0.5) * 3.0); }
    x[3 * 1000] = -0.0f; x[3 * 2000] = 0.0f; x[3 * 3000 + 1] = -0.0f;
    double r[4][4][3];
    int k, d;
    double t[4];
    for(k = 0; k < 2; k ++) {
        void (*f)(const float *, long, int, int, int, double *, double *, double *, double *) = k ? summ_new : summ_old;
        double mn[3], mx[3], s1[3], s2[3];
        for(d = 0; d < 3; d ++) { mn[d] = 1e20; mx[d] = -1e20; s1[d] = s2[d] = 0; }
        double t0 = now();
        f(x, np, 1, 1, 0, mn, mx, s1, s2);          /* "<>": the position range */
        double t1 = now();
        double un[3], ux[3], v1[3], v2[3];
        for(d = 0; d < 3; d ++) { un[d] = 1e20; ux[d] = -1e20; v1[d] = v2[d] = 0; }
        f(v, np, 0, 0, 1, un, ux, v1, v2);          /* "s": the velocity dispersion */
        double t2 = now();
        memcpy(r[k][0], mn, sizeof mn); memcpy(r[k][1], mx, sizeof mx); memcpy(r[k][2], v1, sizeof v1); memcpy(r[k][3], v2, sizeof v2);
        t[2 * k] = t1 - t0; t[2 * k + 1] = t2 - t1;
    }
    printf("np %ld: position range: fmin/fmax %.3f s (%.1f ns/particle), comparisons %.3f s (%.1f); "
           "velocity sums %.3f / %.3f s; same bits: min %d max %d sums %d %d\n",
           np, t[0], t[0] / np * 1e9, t[2], t[2] / np * 1e9, t[1], t[3],
           same(r[0][0], r[1][0], 3), same(r[0][1], r[1][1], 3), same(r[0][2], r[1][2], 3), same(r[0][3], r[1][3], 3));
    edge();
    return 0;
}
