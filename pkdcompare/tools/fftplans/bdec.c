/* the decomposition's per-particle passes: the periodic wrap of store.c (verbatim) against one that leaves
 * coordinates already in [0, L) alone; the move-down of staying particles per particle and column (store.c) against
 * one memmove per run and column. Positions: uniform in [0, L), a fraction just outside (as after a drift). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <stddef.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t z = 88172645463325252ULL;
static double u01(void) { z ^= z << 13; z ^= z >> 7; z ^= z << 17; return (z >> 11) * (1.0 / 9007199254740992.0); }
static void wrap_old(double (*x)[3], size_t np, const double * BoxSize) {
    int i, d;
    for(i = 0; i < np; i ++) {
        for(d = 0; d < 3; d ++) {
            double n = abs(x[i][d] / BoxSize[d]);
            double x1 = remainder(x[i][d], BoxSize[d]);
            while(x1 < 0) x1 += BoxSize[d];
            while(x1 > BoxSize[d]) x1 -= BoxSize[d];
            x[i][d] = x1;
            if(n > 10000) { fprintf(stderr, "far\n"); exit(1); }
        }
    }
}
static void wrap_new(double (*x)[3], size_t np, const double * BoxSize) {
    ptrdiff_t i; int d;
    for(i = 0; i < np; i ++) {
        for(d = 0; d < 3; d ++) {
            if(x[i][d] >= 0 && x[i][d] < BoxSize[d]) continue;
            double n = abs(x[i][d] / BoxSize[d]);
            double x1 = remainder(x[i][d], BoxSize[d]);
            while(x1 < 0) x1 += BoxSize[d];
            while(x1 > BoxSize[d]) x1 -= BoxSize[d];
            x[i][d] = x1;
            if(n > 10000) { fprintf(stderr, "far\n"); exit(1); }
        }
    }
}
int main(int argc, char ** argv) {
    size_t n = argc > 1 ? atol(argv[1]) : 8000000; double out = argc > 2 ? atof(argv[2]) : 0.01;
    double L[3] = {50.0, 50.0, 50.0};
    double (*x)[3] = malloc(sizeof(double) * 3 * n), (*y)[3] = malloc(sizeof(double) * 3 * n);
    size_t i; int d;
    for(i = 0; i < n; i ++) for(d = 0; d < 3; d ++) {
        double v = u01() * L[d];
        double r = u01();
        if(r < out / 2) v = -u01() * 0.1; else if(r < out) v = L[d] + u01() * 0.1;
        if(i % 1000003 == 0) v = (d == 0) ? -0.0 : (d == 1 ? L[d] : L[d] * 0.5);
        x[i][d] = y[i][d] = v;
    }
    double t0 = now(); wrap_old(x, n, L); double t1 = now(); wrap_new(y, n, L); double t2 = now();
    int same = memcmp(x, y, sizeof(double) * 3 * n) == 0;
    printf("wrap: %zu particles, %.1f%% of coordinates outside: verbatim %.3f s (%.1f ns/particle), in-range skip %.3f s (%.1f ns), same bits %d\n",
           n, 100 * out, t1 - t0, (t1 - t0) / n * 1e9, t2 - t1, (t2 - t1) / n * 1e9, same);
    /* the move-down */
    size_t els[7] = {24, 12, 12, 8, 4, 8, 4}; int nc = 7, c;
    char * col[7], * col2[7];
    for(c = 0; c < nc; c ++) { col[c] = malloc(els[c] * n); col2[c] = malloc(els[c] * n); for(size_t j = 0; j < els[c] * n; j ++) col[c][j] = (char) (j * 31 + c); memcpy(col2[c], col[c], els[c] * n); }
    unsigned char * leave = malloc(n); size_t nl = 0;
    for(i = 0; i < n; i ++) { leave[i] = u01() < 0.01; nl += leave[i]; }
    t0 = now(); size_t k = 0;
    for(i = 0; i < n; i ++) { if(leave[i]) continue; if(k != i) for(c = 0; c < nc; c ++) { size_t el = els[c]; memcpy(col[c] + k * el, col[c] + i * el, el); } k ++; }
    t1 = now();
    size_t k2 = 0, r0 = 0;
    for(i = 0; i <= n; i ++) { if(i < n && !leave[i]) continue; size_t m = i - r0; if(m && k2 != r0) for(c = 0; c < nc; c ++) memmove(col2[c] + k2 * els[c], col2[c] + r0 * els[c], m * els[c]); k2 += m; r0 = i + 1; }
    t2 = now();
    same = k == k2; for(c = 0; c < nc; c ++) same &= memcmp(col[c], col2[c], els[c] * k) == 0;
    printf("move-down: %zu leave (%.1f%%), 7 columns of 72 bytes: per particle and column %.3f s (%.1f ns/particle), runs %.3f s (%.1f ns), same %d\n",
           nl, 100.0 * nl / n, t1 - t0, (t1 - t0) / n * 1e9, t2 - t1, (t2 - t1) / n * 1e9, same);
    return 0;
}
