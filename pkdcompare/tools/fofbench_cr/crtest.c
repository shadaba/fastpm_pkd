/* fastpm_fof_canonical_roots_threads against fastpm_fof_canonical_roots (fof_slabs.c) on random union-find forests:
 * random unions in random order (uf_unite's rule), path halving as in fof_slabs.c, then both and compare.
 *   crtest <n> <unions> <seeds> */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <omp.h>
void fastpm_fof_canonical_roots(ptrdiff_t * head, ptrdiff_t n);
void fastpm_fof_canonical_roots_threads(ptrdiff_t * head, ptrdiff_t n, int nth);
static uint64_t z;
static uint64_t rnd(void) { z ^= z << 13; z ^= z >> 7; z ^= z << 17; return z; }
static ptrdiff_t find(ptrdiff_t * h, ptrdiff_t i) { while(h[i] != i) { h[i] = h[h[i]]; i = h[i]; } return i; }
static void unite(ptrdiff_t * h, ptrdiff_t a, ptrdiff_t b) {
    a = find(h, a); b = find(h, b); if(a == b) return;
    /* random direction, so roots are not canonical (as after the slab kernels) */
    if(rnd() & 1) h[b] = a; else h[a] = b;
}
int main(int argc, char ** argv) {
    ptrdiff_t n = atol(argv[1]), nu = atol(argv[2]);
    int seeds = atoi(argv[3]), s, bad = 0;
    ptrdiff_t * h = malloc(sizeof(ptrdiff_t) * n), * a = malloc(sizeof(ptrdiff_t) * n), * b = malloc(sizeof(ptrdiff_t) * n);
    for(s = 0; s < seeds; s ++) {
        z = 88172645463325252ULL + 7919 * s;
        ptrdiff_t i, u;
        for(i = 0; i < n; i ++) h[i] = i;
        /* clustered unions: mostly near neighbours (long chains), some far */
        for(u = 0; u < nu; u ++) {
            ptrdiff_t x = rnd() % n, y = (rnd() & 7) ? (x + 1 + rnd() % 64) % n : rnd() % n;
            unite(h, x, y);
        }
        memcpy(a, h, sizeof(ptrdiff_t) * n);
        double t0 = omp_get_wtime();
        fastpm_fof_canonical_roots(a, n);
        double t1 = omp_get_wtime();
        int th;
        for(th = 2; th <= 16; th *= 2) {
            memcpy(b, h, sizeof(ptrdiff_t) * n);
            double t2 = omp_get_wtime();
            fastpm_fof_canonical_roots_threads(b, n, th);
            double t3 = omp_get_wtime();
            int same = memcmp(a, b, sizeof(ptrdiff_t) * n) == 0;
            bad += !same;
            if(s == 0 || !same) printf("seed %d n %td unions %td: serial %.3f s, %d threads %.3f s, same %d\n", s, n, nu, t1 - t0, th, t3 - t2, same);
        }
    }
    printf("%d seeds x 4 thread counts: %d differ\n", seeds, bad);
    return bad != 0;
}
