/* fastpm_store_permute (store.c) on the production store's columns: x 12, v 12, id 8, acc 12, potential 4 bytes.
 * old: store.c's permute verbatim, a fresh malloc per column (above glibc's mmap threshold: faulted and zeroed by the
 * kernel at every call), gather, copy back, free. reuse: one buffer of the largest column for all columns, the same
 * gathers and copies (the same peak memory). prefetch: reuse with the gather's source prefetched 16 elements ahead.
 * Permutations: the cell order of the SO step (halo_otf.c cell_list_build: cells of 0.4 Mpc/h) of particles that
 * were in the cell order of slightly different positions (as after the previous output), and a random one.
 *     bperm <np> <jitter in cells>        e.g. bperm 16500000 0.5 */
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

static void permute_old(void * data, int np, size_t elsize, int * ind) {
    void * tmp = malloc(elsize * np);
    if(!tmp) { fprintf(stderr, "no memory\n"); exit(1); }
    int i;
    char * t = tmp;
    const char * d = data;
#define PERMUTE_COPY(N) for(i = 0; i < np; i ++) memcpy(t + (size_t) i * N, d + (size_t) ind[i] * N, N); break
    switch(elsize) {
        case 1: PERMUTE_COPY(1);
        case 4: PERMUTE_COPY(4);
        case 8: PERMUTE_COPY(8);
        case 12: PERMUTE_COPY(12);
        case 24: PERMUTE_COPY(24);
        case 36: PERMUTE_COPY(36);
        default:
            for(i = 0; i < np; i ++) memcpy(t + (size_t) i * elsize, d + (size_t) ind[i] * elsize, elsize);
    }
#undef PERMUTE_COPY
    memcpy(data, tmp, np * elsize);
    free(tmp);
}

static void permute_buf(void * data, int np, size_t elsize, int * ind, void * tmp, int pf) {
    int i;
    char * t = tmp;
    const char * d = data;
#define PERMUTE_COPY(N) \
    if(pf) { for(i = 0; i < np; i ++) { if(i + 16 < np) __builtin_prefetch(d + (size_t) ind[i + 16] * N); \
                                        memcpy(t + (size_t) i * N, d + (size_t) ind[i] * N, N); } } \
    else for(i = 0; i < np; i ++) memcpy(t + (size_t) i * N, d + (size_t) ind[i] * N, N); \
    break
    switch(elsize) {
        case 1: PERMUTE_COPY(1);
        case 4: PERMUTE_COPY(4);
        case 8: PERMUTE_COPY(8);
        case 12: PERMUTE_COPY(12);
        case 24: PERMUTE_COPY(24);
        case 36: PERMUTE_COPY(36);
        default:
            for(i = 0; i < np; i ++) memcpy(t + (size_t) i * elsize, d + (size_t) ind[i] * elsize, elsize);
    }
#undef PERMUTE_COPY
    memcpy(data, tmp, np * elsize);
}

#define NC 5
static const size_t els[NC] = {12, 12, 8, 12, 4};

/* the cell order of positions x (cells of size cs in a box of side L, as cell_list_build: counting sort, ascending
 * index within a cell) */
static void cell_perm(const float (*x)[3], int np, double L, double cs, int * perm) {
    int M = (int) (L / cs);
    int64_t ncell = (int64_t) M * M * M;
    int64_t * start = calloc(ncell + 1, sizeof(int64_t));
    int * key = malloc(sizeof(int) * np);
    int i;
    for(i = 0; i < np; i ++) {
        int a[3], d;
        for(d = 0; d < 3; d ++) { a[d] = (int) floor(x[i][d] / cs); if(a[d] < 0) a[d] = 0; if(a[d] >= M) a[d] = M - 1; }
        key[i] = (int) (((int64_t) a[0] * M + a[1]) * M + a[2]);
        start[key[i] + 1] ++;
    }
    int64_t c;
    for(c = 0; c < ncell; c ++) start[c + 1] += start[c];
    for(i = 0; i < np; i ++) perm[start[key[i]] ++] = i;
    free(start); free(key);
}

static void run(const char * name, int np, int * perm, char ** col0) {
    char * col[NC];
    int c;
    for(c = 0; c < NC; c ++) { col[c] = malloc(els[c] * np); memcpy(col[c], col0[c], els[c] * np); }
    char * ref[NC];
    double t0 = now();
    for(c = 0; c < NC; c ++) permute_old(col[c], np, els[c], perm);
    double t1 = now();
    for(c = 0; c < NC; c ++) { ref[c] = col[c]; col[c] = malloc(els[c] * np); memcpy(col[c], col0[c], els[c] * np); }
    double t2 = now();
    void * tmp = malloc(12 * (size_t) np);   /* the largest column */
    for(c = 0; c < NC; c ++) permute_buf(col[c], np, els[c], perm, tmp, 0);
    free(tmp);
    double t3 = now();
    int same = 1;
    for(c = 0; c < NC; c ++) { same &= memcmp(col[c], ref[c], els[c] * np) == 0; memcpy(col[c], col0[c], els[c] * np); }
    double t4 = now();
    tmp = malloc(12 * (size_t) np);
    for(c = 0; c < NC; c ++) permute_buf(col[c], np, els[c], perm, tmp, 1);
    free(tmp);
    double t5 = now();
    int same2 = 1;
    for(c = 0; c < NC; c ++) { same2 &= memcmp(col[c], ref[c], els[c] * np) == 0; free(col[c]); free(ref[c]); }
    printf("%-28s np %d: old %.3f s (%.1f ns/particle), reuse %.3f s (%.1f), reuse+prefetch %.3f s (%.1f); same bits %d %d\n",
           name, np, t1 - t0, (t1 - t0) / np * 1e9, t3 - t2, (t3 - t2) / np * 1e9, t5 - t4, (t5 - t4) / np * 1e9, same, same2);
}

int main(int argc, char ** argv) {
    int np = argc > 1 ? atoi(argv[1]) : 16500000;
    double jit = argc > 2 ? atof(argv[2]) : 0.5;
    double L = 12.5, cs = 0.4;   /* a pencil-sized region: the 512^3 fullest rank's particles in 12.5^3 (Mpc/h)^3 */
    float (*x)[3] = malloc(sizeof(float) * 3 * np);
    int * perm = malloc(sizeof(int) * np);
    int i, d, c;
    /* clustered positions: half uniform, half in 20000 clumps of Gaussian width 0.3 */
    for(i = 0; i < np; i ++) {
        if(u01() < 0.5) { for(d = 0; d < 3; d ++) x[i][d] = (float) (u01() * L); }
        else {
            uint64_t s = (uint64_t) (u01() * 20000);
            double cen[3] = {fmod(s * 0.6180339887 * L, L), fmod(s * 0.7548776662 * L, L), fmod(s * 0.5698402910 * L, L)};
            for(d = 0; d < 3; d ++) {
                double g = sqrt(-2 * log(u01() + 1e-300)) * cos(2 * M_PI * u01());
                double v = fmod(cen[d] + 0.3 * g + 2 * L, L);
                x[i][d] = (float) v;
            }
        }
    }
    /* the store in the cell order of positions displaced by up to jit cells (the previous output) */
    float (*y)[3] = malloc(sizeof(float) * 3 * np);
    for(i = 0; i < np; i ++) for(d = 0; d < 3; d ++) {
        double v = x[i][d] + (u01() - 0.5) * 2 * jit * cs;
        y[i][d] = (float) fmod(v + L, L);
    }
    cell_perm(y, np, L, cs, perm);
    float (*xs)[3] = malloc(sizeof(float) * 3 * np);
    for(i = 0; i < np; i ++) for(d = 0; d < 3; d ++) xs[i][d] = x[perm[i]][d];
    free(y);
    char * col0[NC];
    for(c = 0; c < NC; c ++) { col0[c] = malloc(els[c] * np); size_t j; for(j = 0; j < els[c] * np; j ++) col0[c][j] = (char) (j * 131 + c); }
    /* this output's cell order of the stored positions */
    cell_perm(xs, np, L, cs, perm);
    int64_t moved = 0;
    for(i = 0; i < np; i ++) moved += perm[i] != i;
    char name[64];
    sprintf(name, "cell order, jitter %.2f", jit);
    printf("%s: %.1f%% of particles change place\n", name, 100.0 * moved / np);
    run(name, np, perm, col0);
    /* a random permutation */
    for(i = 0; i < np; i ++) perm[i] = i;
    for(i = np - 1; i > 0; i --) { int j = (int) (u01() * (i + 1)); int t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
    run("random", np, perm, col0);
    return 0;
}
