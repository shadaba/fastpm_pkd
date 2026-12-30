/* The merger links' key sort (halo_otf.c, step 2): qsort with a comparison callback against an LSD radix sort, on
 * keys shaped like the links' ((previous halo key << 32) | new halo index, one per particle in a halo, in store
 * order): new halos of power-law sizes, most of a halo's particles from one progenitor. The sorted arrays are compared
 * byte for byte (a sort of plain integers has one result).
 *     bsort <n keys> [<new halos>] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t z = 88172645463325252ULL;
static uint64_t rnd(void) { z ^= z << 13; z ^= z >> 7; z ^= z << 17; return z; }
static double u01(void) { return (rnd() >> 11) * (1.0 / 9007199254740992.0); }

static int cmp_u64(const void * a, const void * b) {
    uint64_t x = *(const uint64_t *) a, y = *(const uint64_t *) b;
    return (x > y) - (x < y);
}

/* LSD radix sort on 16-bit digits; a digit equal in every key is skipped; tmp holds n keys */
static void radix_u64(uint64_t * a, size_t n, uint64_t * tmp)
{
    static size_t cnt[4][65536];
    memset(cnt, 0, sizeof(cnt));
    size_t i;
    for(i = 0; i < n; i ++) {
        uint64_t k = a[i];
        cnt[0][k & 0xffff] ++; cnt[1][(k >> 16) & 0xffff] ++; cnt[2][(k >> 32) & 0xffff] ++; cnt[3][k >> 48] ++;
    }
    uint64_t * src = a, * dst = tmp;
    int d;
    for(d = 0; d < 4; d ++) {
        size_t * c = cnt[d];
        if(n > 0 && c[(src[0] >> (16 * d)) & 0xffff] == n) continue;   /* every key has this digit */
        size_t s = 0, j;
        for(j = 0; j < 65536; j ++) { size_t t = c[j]; c[j] = s; s += t; }
        for(i = 0; i < n; i ++) { uint64_t k = src[i]; dst[c[(k >> (16 * d)) & 0xffff] ++] = k; }
        uint64_t * t = src; src = dst; dst = t;
    }
    if(src != a) memcpy(a, src, sizeof(uint64_t) * n);
}

int main(int argc, char ** argv) {
    size_t n = argc > 1 ? (size_t) atol(argv[1]) : 10000000;
    size_t nh = argc > 2 ? (size_t) atol(argv[2]) : n / 60;
    /* halo sizes ~ s^-2 from 20 particles, scaled to n */
    double * w = malloc(sizeof(double) * nh), sw = 0;
    size_t h;
    for(h = 0; h < nh; h ++) { w[h] = 20.0 / pow(1 - u01(), 1.0); sw += w[h]; }
    uint64_t * key = malloc(sizeof(uint64_t) * n), * k2 = malloc(sizeof(uint64_t) * n), * tmp = malloc(sizeof(uint64_t) * n);
    size_t i = 0;
    uint32_t g0 = (uint32_t) (rnd() & 0xfffff);   /* this rank's first global halo index */
    for(h = 0; h < nh && i < n; h ++) {
        size_t m = (size_t) (w[h] / sw * n) + 1, j;
        uint32_t main = (uint32_t) ((1u << 30) | (1 + (rnd() & 0x3fffff)));   /* slot 1, an old halo */
        for(j = 0; j < m && i < n; j ++) {
            uint32_t prev = u01() < 0.85 ? main : (uint32_t) ((1u << 30) | (1 + (rnd() & 0x3fffff)));
            key[i ++] = ((uint64_t) prev << 32) | (uint64_t) (g0 + h);
        }
    }
    n = i;
    for(i = n - 1; i > 0; i --) { size_t j = rnd() % (i + 1); uint64_t t = key[i]; key[i] = key[j]; key[j] = t; }   /* store order */
    memcpy(k2, key, sizeof(uint64_t) * n);
    double t0 = now();
    qsort(key, n, sizeof(uint64_t), cmp_u64);
    double t1 = now();
    radix_u64(k2, n, tmp);
    double t2 = now();
    printf("n %zu keys, %zu new halos: qsort %.3f s (%.1f ns a key), radix %.3f s (%.1f ns a key); same: %d\n",
           n, nh, t1 - t0, (t1 - t0) / n * 1e9, t2 - t1, (t2 - t1) / n * 1e9, memcmp(key, k2, sizeof(uint64_t) * n) == 0);
    return 0;
}
