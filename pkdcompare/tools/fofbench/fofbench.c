/* FOF kernel benchmark: kdcount kd_fof against fastpm_kd_fof on a float32 particle file (x,y,z in Mpc/h, 200 Mpc/h box).
 * usage: fofbench file.f32 [orig=1] opts... ; prints time, counters, and whether the groups equal kd_fof's. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <kdcount/kdtree.h>
#include "fof_kdfast.h"

int kd_fof(KDNode * node, double linking_length, ptrdiff_t * head);

static double castf(void * p) { return *(float *) p; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static ptrdiff_t find(ptrdiff_t * h, ptrdiff_t i) { while(h[i] != i) { h[i] = h[h[i]]; i = h[i]; } return i; }
static void canon(ptrdiff_t * head, ptrdiff_t n)
{
    ptrdiff_t i;
    for(i = 0; i < n; i ++) {
        ptrdiff_t r = find(head, i);
        if(r > i) { head[r] = i; head[i] = i; } else head[i] = r;
    }
}
static void groupstats(ptrdiff_t * head, ptrdiff_t n)
{
    ptrdiff_t * cnt = calloc(n, sizeof(ptrdiff_t)), i, ng = 0, n20 = 0, big = 0, in20 = 0;
    for(i = 0; i < n; i ++) cnt[head[i]] ++;
    for(i = 0; i < n; i ++) if(cnt[i]) { ng ++; if(cnt[i] >= 20) { n20 ++; in20 += cnt[i]; } if(cnt[i] > big) big = cnt[i]; }
    printf("  groups %td, >= 20 particles %td (holding %.1f%% of particles), largest %td\n", ng, n20, 100.0 * in20 / n, big);
    free(cnt);
}
int main(int argc, char ** argv)
{
    FILE * fp = fopen(argv[1], "rb");
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    ptrdiff_t n = sz / 12;
    float * x = malloc(sz);
    if(fread(x, 1, sz, fp) != (size_t) sz) return 1;
    fclose(fp);
    int orig = argc > 2 ? atoi(argv[2]) : 1;
    /* FB_BOX (periodic box, 0: none), FB_LL, FB_DOUBLE (double input, no cast), FB_THRESH */
    double B = getenv("FB_BOX") ? atof(getenv("FB_BOX")) : 200;
    double box[3] = {B, B, B};
    double ll = getenv("FB_LL") ? atof(getenv("FB_LL")) : 0.2 * 200.0 / 2048;
    int dbl = getenv("FB_DOUBLE") ? atoi(getenv("FB_DOUBLE")) : 0;
    KDTree t = {0};
    t.input.dims[0] = n; t.input.dims[1] = 3;
    if(dbl) {
        double * xd = malloc(sizeof(double) * 3 * n);
        ptrdiff_t q;
        for(q = 0; q < 3 * n; q ++) xd[q] = x[q];
        t.input.buffer = (char *) xd; t.input.strides[0] = 24; t.input.strides[1] = 8; t.input.elsize = 8; t.input.cast = NULL;
    } else {
        t.input.buffer = (char *) x; t.input.strides[0] = 12; t.input.strides[1] = 4; t.input.elsize = 4; t.input.cast = castf;
    }
    t.ind = malloc(n * sizeof(ptrdiff_t));
    ptrdiff_t i;
    for(i = 0; i < n; i ++) t.ind[i] = i;
    t.ind_size = n; t.thresh = getenv("FB_THRESH") ? atoi(getenv("FB_THRESH")) : 8; t.boxsize = B > 0 ? box : NULL;
    double t0 = now();
    KDNode * root = kd_build(&t);
    printf("%s: %td particles, ll %.6f, kd_build %.2f s (%zu nodes)\n", argv[1], n, ll, now() - t0, t.size);
    ptrdiff_t * h1 = malloc(n * sizeof(ptrdiff_t)), * h2 = malloc(n * sizeof(ptrdiff_t));
    double torig = 0;
    if(orig) {
        t0 = now();
        kd_fof(root, ll, h1);
        torig = now() - t0;
        canon(h1, n);
        printf("kd_fof          : %8.2f s = %.3f us/particle\n", torig, 1e6 * torig / n);
        groupstats(h1, n);
    }
    int a;
    for(a = 3; a < argc; a ++) {
        int opts = atoi(argv[a]);
        FastPMKDFofStats st;
        t0 = now();
        fastpm_kd_fof(root, ll, h2, opts, &st);
        double dt = now() - t0;
        canon(h2, n);
        int same = orig ? memcmp(h1, h2, n * sizeof(ptrdiff_t)) == 0 : -1;
        printf("kd_fof_fast opt %d: %8.2f s = %.3f us/particle%s%s  | one %td (skipped %td) inside %td (fallback %td) all %td onechecks %td dist %.3g unions %td visits %td subtree_skips %td\n",
               opts, dt, 1e6 * dt / n, orig ? (same ? "  SAME groups" : "  DIFFERENT groups") : "",
               orig ? "" : "", st.one_pairs, st.one_skipped, st.inside_pairs, st.inside_fallback, st.all_pairs,
               st.onechecks, (double) st.dist, st.unions, st.visits, st.subtree_skips);
        if(orig && torig > 0) printf("    speed-up %.2f\n", torig / dt);
    }
    /* FB_SLAB=1: fastpm_kd_fof_slab on a fresh tree (identity ind): its time, groups, ind order and node count
     * against kd_build + kd_fof above */
    if(getenv("FB_SLAB") && atoi(getenv("FB_SLAB"))) {
        KDTree t2 = t;
        t2.ind = malloc(n * sizeof(ptrdiff_t));
        for(i = 0; i < n; i ++) t2.ind[i] = i;
        t2.size = 0;
        FastPMKDFofStats st;
        t0 = now();
        int ok = fastpm_kd_fof_slab(&t2, ll, h2, &st);
        double dt = now() - t0;
        if(!ok) {
            printf("kd_fof_slab: input not taken\n");
            return 0;
        }
        canon(h2, n);
        int same = orig ? memcmp(h1, h2, n * sizeof(ptrdiff_t)) == 0 : -1;
        int sameind = memcmp(t.ind, t2.ind, n * sizeof(ptrdiff_t)) == 0;
        printf("kd_fof_slab (build + FOF): %8.2f s = %.3f us/particle%s, ind %s kd_build's, %zu nodes (kd_build %zu)  | one %td (skipped %td) inside %td (fallback %td) all %td onechecks %td dist %.3g unions %td visits %td subtree_skips %td\n",
               dt, 1e6 * dt / n, orig ? (same ? "  SAME groups" : "  DIFFERENT groups") : "",
               sameind ? "SAME as" : "DIFFERENT from", t2.size, t.size, st.one_pairs, st.one_skipped, st.inside_pairs,
               st.inside_fallback, st.all_pairs, st.onechecks, (double) st.dist, st.unions, st.visits, st.subtree_skips);
        if(orig && torig > 0) printf("    speed-up over kd_fof (FOF only) %.2f\n", torig / dt);
    }
    return 0;
}
