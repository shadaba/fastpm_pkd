/* LSD radix sort of 64-bit keys, for the merger links' pair keys (halo_otf.c, step 2): the result of qsort with an
 * integer comparison, since a sort of plain integers has one result. 16-bit digits, a digit that every key shares
 * skipped. On pawna (one core, tools/fftplans/bsort.c, keys shaped like the links'): 14 against 112-118 ns a key for
 * 10^7 and 3.3 x 10^7 keys. Memory: a buffer of n keys, as glibc's qsort (a merge sort) allocates. */
#ifndef OTF_RADIX_H
#define OTF_RADIX_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void
otf_radix_u64(uint64_t * a, size_t n)
{
    if(n < 2) return;
    uint64_t * tmp = malloc(sizeof(uint64_t) * n);
    size_t (*cnt)[65536] = calloc(4, sizeof(*cnt));
    if(tmp == NULL || cnt == NULL) {
        fprintf(stderr, "otf_radix_u64: no memory for %zu keys\n", n);
        abort();
    }
    size_t i;
    for(i = 0; i < n; i ++) {
        const uint64_t k = a[i];
        cnt[0][k & 0xffff] ++;
        cnt[1][(k >> 16) & 0xffff] ++;
        cnt[2][(k >> 32) & 0xffff] ++;
        cnt[3][k >> 48] ++;
    }
    uint64_t * src = a, * dst = tmp;
    int d;
    for(d = 0; d < 4; d ++) {
        size_t * c = cnt[d];
        const int sh = 16 * d;
        if(c[(src[0] >> sh) & 0xffff] == n) continue;   /* every key has this digit */
        size_t s = 0, j;
        for(j = 0; j < 65536; j ++) { const size_t t = c[j]; c[j] = s; s += t; }
        for(i = 0; i < n; i ++) { const uint64_t k = src[i]; dst[c[(k >> sh) & 0xffff] ++] = k; }
        uint64_t * t = src; src = dst; dst = t;
    }
    if(src != a) memcpy(a, src, sizeof(uint64_t) * n);
    free(cnt);
    free(tmp);
}
#endif
