/*
 * On-the-fly halo catalogues: see halo_otf.h.
 *
 * Steps at each output (all ranks; particles are the interpolated snapshot store, positions Mpc/h in the
 * FastPM frame, velocities km/s, potential Phi / c^2 from the last force step):
 *   1. FOF (libfastpm/fof.c). Each primary halo gets a global index g (ranks own contiguous ranges).
 *   2. Merger links: every particle carries in column hprev the key of the last halo it was in (output slot and
 *      index, kept for up to OTF_NGAP outputs); (old halo, new halo) pairs are counted and reduced at the owner of
 *      the old halo (descendant = the new halo receiving most of its particles; an old halo from before the
 *      previous output only if it has no descendant yet, which bridges gaps) and at the owner of the new halo
 *      (main progenitor = the old halo whose descendant it is and that gives it most particles). hprev is then
 *      updated.
 *   3. Centre: shrinking sphere over all particles from the FOF centre of mass (the PM potential is smooth on the
 *      mesh scale, so its minimum is a poor centre for small groups); the lowest potential is kept as phi_min.
 *   4. Particles are decomposed onto the pencils of the value-added grid; each halo is sent to the ranks its
 *      search sphere overlaps, which return radial counts (pass 1: SO radii, Vmax, rs) and, for the final
 *      radii, exact sphere counts, potential sums and the core velocity (pass 2). With halo_otf_so_excl the
 *      SO quantities count no particle of another halo of this output (hprev), as Rockstar's SO masses count
 *      only the halo's own FOF hierarchy; the .vpot sphere sums keep every particle.
 *   5. Value-added fields as vahc_fast.py: CIC density and potential-weighted grids (pkdgrav3 frame), CIC
 *      deconvolution, Gaussian kernels from sampled real-space Gaussians, tidal tensor s_i s_j / s^2 and
 *      Hessian -s_i s_j with s = sin(2 pi m / G), values at the halo's nearest grid point, b1 from the binned
 *      power spectrum; n x R200b scales interpolated over the RG table. halo_otf_field_grad = 1: on pp_grid each
 *      tensor from 3 inverse FFTs of the gradient (i s_j times the tidal or Hessian symbol over s_j) and central
 *      differences at the halo cell (neighbour planes exchanged), instead of 6 FFTs. halo_otf_field_threads:
 *      threads per rank for the loops of this step; halo_otf_field_fft_threads: for its FFT plans.
 */
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#include <mpi.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <fastpm/libfastpm.h>
#include <fastpm/logging.h>
#include <fastpm/fof.h>
#include "../libfastpm/pmpfft.h"
#include "../libfastpm/pmkrows.h"
#include "../libfastpm/pmghosts.h"
#include "halo_otf.h"
#include "fragtree.h"
#include "otf_radix.h"

/* temporary per-particle arrays of the split from anonymous maps, unmapped when done: glibc's malloc keeps freed
 * blocks below its (dynamic) mmap threshold in the heap, resident (bin/v24e at 512^3: 0.2-0.3 GB summed after
 * split_ll2) */
static void *
otf_map(size_t n)
{
    void * p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if(p == MAP_FAILED) fastpm_raise(-1, "halo_otf: mmap of %zu bytes failed\n", n);
    return p;
}

static void
otf_unmap(void * p, size_t n)
{
    munmap(p, n);
}

#define RHO_CRIT 2.77519737e11     /* (Msun/h) / (Mpc/h)^3, as Rockstar */
#define G_NEWTON 4.30091727e-9     /* Mpc (km/s)^2 / Msun */
#define C_KMS 299792.458
#define NB 50                      /* radial bins of pass 1 */
#define DEX 2.5                    /* bins span R_search * 10^-DEX .. R_search */
#define NSPH 5                     /* rs, R200b, 0.5 Rvir, Rvir, 1.5 Rvir */
#define NB2 64                     /* linear bins of the SO refinement */
#define NSO 5                      /* SO thresholds: 200b, vir, 200c, 500c, 2500c */
#define NHALF 64                   /* linear bins in r / Rvir for the half-mass radius */
#define SHRINK_NMIN 10             /* shrinking sphere stops below max(this, Nfof / 100) members */
#define NSTR 7                     /* scale strings */
#define NRSTR 4                    /* n x R200b scale strings */

static const char * SCALE_STR[NSTR] = {"R2R200b", "R4R200b", "R6R200b", "R8R200b", "R2Mpch", "R3Mpch", "R5Mpch"};
static const char * SPH_STR[NSPH] = {"rs", "R200b", "R0p5vir", "Rvir", "R1p5vir"};

typedef struct {
    int64_t g;
    int32_t length;
    double xcm[3];
    double vfof[3];
    double cen[3];
    double phimin;
    double rsearch;
    double m200b, r200b, mvir, rvir, m200c, r200c, m500c, r500c, vmax, rvmax, rs;
    double m2500c, r2500c;
    /* within Rvir (pass 2), as Rockstar's _calc_additional_halo_props without unbinding: velocity dispersion about
     * the mean velocity, offsets of the mean position / velocity from the centre / core velocity, angular momentum
     * about the centre and core velocity (Msun/h Mpc/h km/s, physical), radius holding half the particles */
    double vrms, xoff, voff, J[3], rhalf;
    int64_t flags;
    double vel[3];
    int64_t nsph[NSPH];
    double phisph[NSPH];
    int64_t prog, prog_n, nprog;
    int64_t pid, upid;      /* Rockstar's host rule: least / most massive halo whose Rvir holds the centre (g), or -1 */
} OTFHalo;

typedef struct { uint64_t minid; int64_t g; int32_t src; int32_t idx; } IdRec;
typedef struct { uint64_t key; int64_t n; } Pair;
static int cmp_idrec(const void * a, const void * b) {
    uint64_t x = ((const IdRec *) a)->minid, y = ((const IdRec *) b)->minid;
    return x < y ? -1 : x > y;
}
static int cmp_u64(const void * a, const void * b) {
    uint64_t x = *(const uint64_t *) a, y = *(const uint64_t *) b;
    return x < y ? -1 : x > y;
}
typedef struct { uint64_t minid; int64_t parent, n, prev, frag; double x[3], v[3], s2; } CoreRec;
/* split_vel: a core copy's partial sum of |v - v_core|^2, summed over the copies through the rank minid % NTask */
typedef struct { uint64_t minid; double s; int32_t src; int32_t idx; } DRec;
static int cmp_drec(const void * a, const void * b) {
    const DRec * x = a, * y = b;
    if(x->minid != y->minid) return x->minid < y->minid ? -1 : 1;
    return x->src < y->src ? -1 : x->src > y->src;   /* fixed order of the partial sums: reproducible rounding */
}
static int cmp_core(const void * a_, const void * b_) {
    const CoreRec * x = a_, * y = b_;
    if(x->parent != y->parent) return x->parent < y->parent ? -1 : 1;
    if(x->n != y->n) return x->n > y->n ? -1 : 1;
    return x->minid < y->minid ? -1 : x->minid > y->minid;
}
static int cmp_pair(const void * a, const void * b) {
    uint64_t u = ((const Pair *) a)->key, v = ((const Pair *) b)->key;
    return u < v ? -1 : u > v;
}
/* so_excl: (particle ID, tracked core index) of a tracked core's particle, or a query (ID, rank << 32 | local index) */
typedef struct { uint64_t id; int64_t v; } VKey;
static int cmp_vkey(const void * a, const void * b) {
    uint64_t x = ((const VKey *) a)->id, y = ((const VKey *) b)->id;
    return x < y ? -1 : x > y;
}
/* so_excl: a particle with hprev key k belongs to a halo of this output (slot cur) other than the one with key g1.
 * Bit 28 marks the particles of tracked cores, which keep their halo's key through the SO step. */
static inline int
other_halo(uint32_t k, uint32_t cur, uint32_t g1)
{
    return k != 0 && (k >> 30) == cur && (k & ~(1u << 28)) != g1;
}

/* ------------------------------------------------------------------ communication helpers */

/* Largest exchange of this output on this rank (bytes sent, received) and the source line of each:
 * reported per output, so a 2048^3 run shows how close any exchange comes to the memory budget. */
static double exch_max[2];
static int exch_line[2];

/* Send n records of el bytes to ranks dest[i]; returns the received records (malloc) and their count.
 * Counts are in records (a contiguous type of el bytes), as in libfastpm: a rank may send or receive more than 2 GB. */
#define exchange(send, dest, n, el, nrecv, comm) exchange_at(send, dest, n, el, nrecv, comm, __LINE__)
static void *
exchange_at(const void * send, const int * dest, size_t n, size_t el, size_t * nrecv, MPI_Comm comm, int line)
{
    int NTask, r;
    MPI_Comm_size(comm, &NTask);
    int * sc = calloc(NTask, sizeof(int));
    int * rc = calloc(NTask, sizeof(int));
    int * sd = calloc(NTask, sizeof(int));
    int * rd = calloc(NTask, sizeof(int));
    size_t * off = calloc(NTask, sizeof(size_t));
    size_t i;
    for(i = 0; i < n; i ++) sc[dest[i]] ++;
    for(r = 1; r < NTask; r ++) off[r] = off[r - 1] + sc[r - 1];
    char * buf = malloc(n * el + 1);
    for(i = 0; i < n; i ++) memcpy(buf + (off[dest[i]] ++) * el, (const char *) send + i * el, el);
    MPI_Alltoall(sc, 1, MPI_INT, rc, 1, MPI_INT, comm);
    size_t ntot = 0;
    for(r = 0; r < NTask; r ++) ntot += rc[r];
    if(n >= INT_MAX || ntot >= INT_MAX)   /* displacements are int counts of records */
        fastpm_raise(-1, "halo_otf exchange (line %d): %td records sent, %td received\n", line, n, ntot);
    if(n * el > exch_max[0]) { exch_max[0] = n * el; exch_line[0] = line; }
    if(ntot * el > exch_max[1]) { exch_max[1] = ntot * el; exch_line[1] = line; }
    for(r = 1; r < NTask; r ++) { sd[r] = sd[r - 1] + sc[r - 1]; rd[r] = rd[r - 1] + rc[r - 1]; }
    MPI_Datatype rec;
    MPI_Type_contiguous((int) el, MPI_BYTE, &rec);
    MPI_Type_commit(&rec);
    char * rbuf = malloc(ntot * el + 1);
    MPI_Alltoallv(buf, sc, sd, rec, rbuf, rc, rd, rec, comm);
    MPI_Type_free(&rec);
    free(buf); free(sc); free(rc); free(sd); free(rd); free(off);
    *nrecv = ntot;
    return rbuf;
}

static int
owner_of(int64_t g, const int64_t * offs, int NTask)
{
    int lo = 0, hi = NTask - 1;
    while(lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if(offs[mid] <= g) lo = mid; else hi = mid - 1;
    }
    return lo;
}

static double
periodic(double d, double L)
{
    if(d > 0.5 * L) d -= L;
    if(d < -0.5 * L) d += L;
    return d;
}

static double
wrap(double x, double L)
{
    x = fmod(x, L);
    if(x < 0) x += L;
    if(x >= L) x -= L;
    return x;
}

/* ------------------------------------------------------------------ table output (halo_table_io binary) */

typedef struct {
    char name[40];
    char type; /* 'q' int64, 'f' float32 */
} Col;

static double otf_tio = 0;   /* time in write_table since the write step began (its timer line) */

static void
write_table(const char * path, const char * header, Col * cols, int ncol, const char * rows, int64_t nrows, MPI_Comm comm)
{
    double tw0 = MPI_Wtime();
    int ThisTask;
    MPI_Comm_rank(comm, &ThisTask);
    size_t rowsize = 0;
    int c;
    for(c = 0; c < ncol; c ++) rowsize += cols[c].type == 'q' ? 8 : 4;
    int64_t off = 0, tot = 0;
    MPI_Exscan(&nrows, &off, 1, MPI_INT64_T, MPI_SUM, comm);
    if(ThisTask == 0) off = 0;
    MPI_Allreduce(&nrows, &tot, 1, MPI_INT64_T, MPI_SUM, comm);

    size_t hcap = strlen(header) + 64 * ncol + 256;
    char * h = malloc(hcap);
    size_t hl = snprintf(h, hcap, "%s#SAHYADRI-BINARY v1 rows=%ld dtype=[", header, (long) tot);
    for(c = 0; c < ncol; c ++)
        hl += snprintf(h + hl, hcap - hl, "%s[\"%s\", \"%s\"]", c ? ", " : "", cols[c].name, cols[c].type == 'q' ? "<i8" : "<f4");
    hl += snprintf(h + hl, hcap - hl, "]\n");

    char * part = malloc(strlen(path) + 8);
    sprintf(part, "%s.part", path);
    MPI_Offset where = hl + (MPI_Offset) off * rowsize;
    size_t bytes = nrows * rowsize, done = 0;
    if(getenv("FASTPM_OTF_MPIIO")) {   /* MPI-IO, as before (for comparisons) */
        MPI_File fh;
        if(MPI_SUCCESS != MPI_File_open(comm, part, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh))
            fastpm_raise(-1, "halo_otf: cannot open %s\n", part);
        MPI_File_set_size(fh, 0);
        if(ThisTask == 0)
            MPI_File_write_at(fh, 0, h, hl, MPI_BYTE, MPI_STATUS_IGNORE);
        while(done < bytes) {   /* chunks below 1 GB (int counts) */
            size_t chunk = bytes - done > (1L << 30) ? (1L << 30) : bytes - done;
            MPI_File_write_at(fh, where + done, (void *) (rows + done), (int) chunk, MPI_BYTE, MPI_STATUS_IGNORE);
            done += chunk;
        }
        MPI_File_close(&fh);
    } else {
        /* POSIX: rank 0 creates the file with the header, then every rank writes its rows at its offset. The same
         * bytes as MPI-IO; on pawna's node-local ext4 2.5-3 times faster (one file takes ~1 GB/s however it is
         * written; MPI-IO's independent writes 0.4 GB/s; notes sec:kdfast) and no buffer beyond the rows */
        int fd;
        if(ThisTask == 0) {
            fd = open(part, O_CREAT | O_WRONLY | O_TRUNC, 0644);
            if(fd < 0) fastpm_raise(-1, "halo_otf: cannot create %s: %s\n", part, strerror(errno));
            size_t hd = 0;
            while(hd < hl) {
                ssize_t w = pwrite(fd, h + hd, hl - hd, (off_t) hd);
                if(w <= 0) fastpm_raise(-1, "halo_otf: cannot write %s: %s\n", part, strerror(errno));
                hd += w;
            }
            if(close(fd) != 0) fastpm_raise(-1, "halo_otf: cannot close %s: %s\n", part, strerror(errno));
        }
        MPI_Barrier(comm);
        if(bytes > 0) {
            fd = open(part, O_WRONLY);
            if(fd < 0) fastpm_raise(-1, "halo_otf: cannot open %s: %s\n", part, strerror(errno));
            while(done < bytes) {
                ssize_t w = pwrite(fd, rows + done, bytes - done, (off_t) (where + done));
                if(w <= 0) fastpm_raise(-1, "halo_otf: cannot write %s: %s\n", part, strerror(errno));
                done += w;
            }
            if(close(fd) != 0) fastpm_raise(-1, "halo_otf: cannot close %s: %s\n", part, strerror(errno));
        }
    }
    MPI_Barrier(comm);
    if(ThisTask == 0) rename(part, path);
    MPI_Barrier(comm);
    free(part);
    free(h);
    otf_tio += MPI_Wtime() - tw0;
}

static char *
put_q(char * b, int64_t v) { memcpy(b, &v, 8); return b + 8; }
static char *
put_f(char * b, double v) { float f = v; memcpy(b, &f, 4); return b + 4; }

/* ------------------------------------------------------------------ small numerics */

/* eigenvalues of a symmetric 3x3 matrix (c = 11, 22, 33, 12, 13, 23), ascending; Jacobi rotations */
static void
eig3(const double c[6], double out[3])
{
    double a[3][3] = {{c[0], c[3], c[4]}, {c[3], c[1], c[5]}, {c[4], c[5], c[2]}};
    int it, p, q, k;
    for(it = 0; it < 50; it ++) {
        double off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        double scale = a[0][0] * a[0][0] + a[1][1] * a[1][1] + a[2][2] * a[2][2] + off;
        if(off <= 1e-30 * scale || off == 0) break;
        for(p = 0; p < 2; p ++) for(q = p + 1; q < 3; q ++) {
            if(a[p][q] == 0) continue;
            double theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
            double t = (theta >= 0 ? 1 : -1) / (fabs(theta) + sqrt(theta * theta + 1));
            double cs = 1 / sqrt(t * t + 1), sn = t * cs;
            for(k = 0; k < 3; k ++) {   /* A <- J^T A J */
                double akp = a[k][p], akq = a[k][q];
                a[k][p] = cs * akp - sn * akq;
                a[k][q] = sn * akp + cs * akq;
            }
            for(k = 0; k < 3; k ++) {
                double apk = a[p][k], aqk = a[q][k];
                a[p][k] = cs * apk - sn * aqk;
                a[q][k] = sn * apk + cs * aqk;
            }
        }
    }
    double e[3] = {a[0][0], a[1][1], a[2][2]};
    int i, j;
    for(i = 0; i < 3; i ++) for(j = i + 1; j < 3; j ++) if(e[j] < e[i]) { double t = e[i]; e[i] = e[j]; e[j] = t; }
    out[0] = e[0]; out[1] = e[1]; out[2] = e[2];
}

/* np.interp formula of vahc_fast._interp_rows for one row */
/* ------------------------------------------------------------------ Rockstar's host rule */

/* A halo whose centre lies inside Rvir of a more massive halo (Mvir; equal mass: lower g) is a subhalo: pid = the
 * least massive such halo, upid = the most massive (Rockstar's pid / upid), else -1; flags bit 12 for subhalos.
 * Parallel over x slabs: each halo goes to the slab of its centre as a child, and as a parent candidate to every
 * slab within its Rvir; children are looked up in cells of side cs by sorted cell key. */
typedef struct { int64_t g, key; double x[3], m, r; int32_t home; int32_t pad; } HRRec;
typedef struct { int64_t g, pid, upid; } HRAns;

static int cmp_hrkey(const void * a_, const void * b_) {
    const HRRec * a = a_, * b = b_;
    return (a->key > b->key) - (a->key < b->key);
}

static void
host_rule(OTFHalo * H, size_t nown, int64_t myoff, const int64_t * offs, double L, int64_t * nsub_out,
          int64_t * nsubsplit_out, MPI_Comm comm)
{
    int NTask, ThisTask;
    MPI_Comm_size(comm, &NTask);
    MPI_Comm_rank(comm, &ThisTask);
    size_t k;
    double rmax = 0;
    for(k = 0; k < nown; k ++) { H[k].pid = H[k].upid = -1; if(H[k].rvir > rmax) rmax = H[k].rvir; }
    MPI_Allreduce(MPI_IN_PLACE, &rmax, 1, MPI_DOUBLE, MPI_MAX, comm);
    double w = L / NTask;
    double cs = fmax(L / 2048, 0.25);
    int64_t nc = (int64_t) (L / cs); if(nc < 1) nc = 1;
    cs = L / nc;
    /* sends: children to their home slab (home = 1), parent candidates to slabs overlapping [x - r, x + r] */
    size_t cap = 2 * nown + 16, ns = 0;
    HRRec * snd = malloc(sizeof(HRRec) * cap);
    int * dest = malloc(sizeof(int) * cap);
    for(k = 0; k < nown; k ++) {
        HRRec q; int d;
        q.g = myoff + k; q.m = H[k].mvir; q.r = H[k].rvir; q.pad = 0;
        for(d = 0; d < 3; d ++) q.x[d] = wrap(H[k].cen[d], L);
        int hs = (int) (q.x[0] / w); if(hs >= NTask) hs = NTask - 1;
        int64_t ix = (int64_t) (q.x[0] / cs), iy = (int64_t) (q.x[1] / cs), iz = (int64_t) (q.x[2] / cs);
        if(ix >= nc) ix = nc - 1; if(iy >= nc) iy = nc - 1; if(iz >= nc) iz = nc - 1;
        q.key = (ix * nc + iy) * nc + iz;
        int nslab = 0, s0 = 0;
        if(q.r > 0 && q.m > 0) {
            s0 = (int) floor((q.x[0] - q.r) / w);
            int s1 = (int) floor((q.x[0] + q.r) / w);
            nslab = s1 - s0 + 1; if(nslab > NTask) nslab = NTask;
        }
        if(ns + nslab + 1 > cap) {
            cap = 2 * cap + nslab + 1;
            snd = realloc(snd, sizeof(HRRec) * cap); dest = realloc(dest, sizeof(int) * cap);
        }
        q.home = 1; snd[ns] = q; dest[ns ++] = hs;
        int j;
        for(j = 0; j < nslab; j ++) {
            q.home = 0; snd[ns] = q; dest[ns ++] = ((s0 + j) % NTask + NTask) % NTask;
        }
    }
    size_t nr;
    HRRec * rr = exchange(snd, dest, ns, sizeof(HRRec), &nr, comm);
    free(snd); free(dest);
    /* children sorted by cell key; parents loop over the cells within their Rvir */
    size_t nch = 0, a;
    for(a = 0; a < nr; a ++) if(rr[a].home) nch ++;
    HRRec * ch = malloc(sizeof(HRRec) * (nch + 1));
    nch = 0;
    for(a = 0; a < nr; a ++) if(rr[a].home) ch[nch ++] = rr[a];
    qsort(ch, nch, sizeof(HRRec), cmp_hrkey);
    double * pm = malloc(sizeof(double) * (nch + 1)), * um = malloc(sizeof(double) * (nch + 1));
    int64_t * pg = malloc(sizeof(int64_t) * (nch + 1)), * ug = malloc(sizeof(int64_t) * (nch + 1));
    for(a = 0; a < nch; a ++) { pm[a] = DBL_MAX; um[a] = -1; pg[a] = ug[a] = -1; }
    for(a = 0; a < nr; a ++) {
        const HRRec * P = &rr[a];
        if(P->home || !(P->r > 0)) continue;
        int64_t lo[3], hi[3];
        int d;
        for(d = 0; d < 3; d ++) {
            lo[d] = (int64_t) floor((P->x[d] - P->r) / cs);
            hi[d] = (int64_t) floor((P->x[d] + P->r) / cs);
            if(hi[d] - lo[d] >= nc) { lo[d] = 0; hi[d] = nc - 1; }
        }
        int64_t i, j, l;
        for(i = lo[0]; i <= hi[0]; i ++)
        for(j = lo[1]; j <= hi[1]; j ++)
        for(l = lo[2]; l <= hi[2]; l ++) {
            int64_t key = (((i % nc + nc) % nc) * nc + ((j % nc + nc) % nc)) * nc + ((l % nc + nc) % nc);
            size_t b0 = 0, b1 = nch;     /* first child with key >= key */
            while(b0 < b1) { size_t mid = (b0 + b1) / 2; if(ch[mid].key < key) b0 = mid + 1; else b1 = mid; }
            size_t b;
            for(b = b0; b < nch && ch[b].key == key; b ++) {
                const HRRec * C = &ch[b];
                if(C->g == P->g) continue;
                if(!(P->m > C->m || (P->m == C->m && P->g < C->g))) continue;
                double r2 = 0;
                for(d = 0; d < 3; d ++) { double dx = periodic(C->x[d] - P->x[d], L); r2 += dx * dx; }
                if(r2 >= P->r * P->r) continue;
                if(P->m < pm[b] || (P->m == pm[b] && P->g > pg[b])) { pm[b] = P->m; pg[b] = P->g; }
                if(P->m > um[b] || (P->m == um[b] && P->g < ug[b])) { um[b] = P->m; ug[b] = P->g; }
            }
        }
    }
    free(rr);
    size_t na = 0;
    for(a = 0; a < nch; a ++) if(pg[a] >= 0) na ++;
    HRAns * ans = malloc(sizeof(HRAns) * (na + 1));
    dest = malloc(sizeof(int) * (na + 1));
    na = 0;
    for(a = 0; a < nch; a ++) {
        if(pg[a] < 0) continue;
        ans[na].g = ch[a].g; ans[na].pid = pg[a]; ans[na].upid = ug[a];
        dest[na ++] = owner_of(ch[a].g, offs, NTask);
    }
    free(ch); free(pm); free(um); free(pg); free(ug);
    HRAns * got = exchange(ans, dest, na, sizeof(HRAns), &nr, comm);
    free(ans); free(dest);
    int64_t nsub = 0, nss = 0;
    for(a = 0; a < nr; a ++) {
        OTFHalo * h = &H[got[a].g - myoff];
        h->pid = got[a].pid; h->upid = got[a].upid; h->flags |= 1 << 12;
        nsub ++;
        if(h->flags & (1 << 9)) nss ++;
    }
    free(got);
    MPI_Allreduce(MPI_IN_PLACE, &nsub, 1, MPI_INT64_T, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, &nss, 1, MPI_INT64_T, MPI_SUM, comm);
    *nsub_out = nsub; *nsubsplit_out = nss;
}

static double
interp_row(double x, const double * xp, const double * fp, int n)
{
    if(x < xp[0]) return fp[0];
    if(x >= xp[n - 1]) return fp[n - 1];
    int j = 0;
    while(j < n - 2 && xp[j + 1] <= x) j ++;
    double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    return slope * (x - xp[j]) + fp[j];
}

static double
klypin_c(double ratio2)
{
    /* solve 0.216 c / f(c) = (Vmax / Vvir)^2 for c >= 2.163 (Rockstar rs_klypin) */
    double lo = 2.163, hi = 1e4;
#define GK(c) (0.216 * (c) / (log(1 + (c)) - (c) / (1 + (c))))
    if(ratio2 <= GK(lo)) return lo;
    if(ratio2 >= GK(hi)) return hi;
    int i;
    for(i = 0; i < 100; i ++) {
        double mid = sqrt(lo * hi);
        if(GK(mid) < ratio2) lo = mid; else hi = mid;
    }
#undef GK
    return sqrt(lo * hi);
}

/* ------------------------------------------------------------------ cell list of local particles */

typedef struct {
    int M;            /* cells per box side */
    double cs;        /* cell size */
    int cx0, cy0, ncx, ncy;
    int64_t * start;  /* ncx * ncy * M + 1 */
} CellList;

/* fastpm_store_permute (store.c) on nth threads: the same gathers into one buffer of the largest column, then the
 * copies back; pure data movement, so the same bytes for any number of threads */
static void
store_permute_threads(FastPMStore * p, const int * perm, int nth)
{
    int c;
    size_t elmax = 0;
    for(c = 0; c < 32; c ++)
        if(p->columns[c] && p->_column_info[c].elsize > elmax) elmax = p->_column_info[c].elsize;
    if(elmax == 0) return;
    char * tmp = malloc(elmax * p->np + 1);
    if(!tmp) fastpm_raise(-1, "halo_otf: no memory for permuting\n");
    const ptrdiff_t np = p->np;
    for(c = 0; c < 32; c ++) {
        if(!p->columns[c]) continue;
        const size_t es = p->_column_info[c].elsize;
        char * d = p->columns[c];
        ptrdiff_t i;
        /* copies of a constant size for the column sizes in use, as store.c's permute */
#define PERM_GATHER(N) _Pragma("omp parallel for schedule(static) num_threads(nth) if(nth > 1)") \
        for(i = 0; i < np; i ++) memcpy(tmp + (size_t) i * N, d + (size_t) perm[i] * N, N); break
        switch(es) {
            case 1: PERM_GATHER(1);
            case 4: PERM_GATHER(4);
            case 8: PERM_GATHER(8);
            case 12: PERM_GATHER(12);
            case 24: PERM_GATHER(24);
            case 36: PERM_GATHER(36);
            default: PERM_GATHER(es);
        }
#undef PERM_GATHER
        /* the copy back in nth contiguous pieces */
        int t;
#pragma omp parallel for schedule(static, 1) num_threads(nth) if(nth > 1)
        for(t = 0; t < nth; t ++) {
            size_t a = (size_t) (np * (int64_t) t / nth) * es, b = (size_t) (np * (int64_t) (t + 1) / nth) * es;
            memcpy(d + a, tmp + a, b - a);
        }
    }
    free(tmp);
}

/* The cell list: the particles of each cell together, the cells in order, ascending index within a cell (a stable
 * counting sort), and the store permuted to that order. On nth threads: each thread takes a contiguous piece of the
 * particles, counts its keys per cell, and writes its particles after those of the lower pieces in every cell, which
 * is the order of the one-thread sort; the counts cost 4 bytes a cell a thread. */
static void
cell_list_build(CellList * cl, FastPMStore * p, PM * pp, double L, int nth)
{
    int M = (int) (L / 0.4);
    if(M > 1024) M = 1024;
    if(M < 8) M = 8;
    cl->M = M;
    cl->cs = L / M;
    double x0 = pp->IRegion.start[0] * pp->CellSize[0];
    double x1 = (pp->IRegion.start[0] + pp->IRegion.size[0]) * pp->CellSize[0];
    double y0 = pp->IRegion.start[1] * pp->CellSize[1];
    double y1 = (pp->IRegion.start[1] + pp->IRegion.size[1]) * pp->CellSize[1];
    cl->cx0 = (int) floor(x0 / cl->cs) - 1;
    cl->cy0 = (int) floor(y0 / cl->cs) - 1;
    cl->ncx = (int) floor(x1 / cl->cs) + 2 - cl->cx0;
    cl->ncy = (int) floor(y1 / cl->cs) + 2 - cl->cy0;
    int64_t ncell = (int64_t) cl->ncx * cl->ncy * M;
    cl->start = calloc(ncell + 1, sizeof(int64_t));
    int * key = malloc(sizeof(int) * (p->np + 1));
    if(nth < 1) nth = 1;
    const ptrdiff_t np = p->np;
    int32_t * cnt = calloc((size_t) nth * ncell + 1, sizeof(int32_t));   /* thread t's counts at cnt[t * ncell] */
    int t;
#pragma omp parallel for schedule(static, 1) num_threads(nth) if(nth > 1)
    for(t = 0; t < nth; t ++) {
        int32_t * ct = cnt + (size_t) t * ncell;
        ptrdiff_t i;
        for(i = np * (int64_t) t / nth; i < np * (int64_t) (t + 1) / nth; i ++) {
            int ix = (int) floor(p->x[i][0] / cl->cs) - cl->cx0;
            int iy = (int) floor(p->x[i][1] / cl->cs) - cl->cy0;
            int iz = (int) floor(p->x[i][2] / cl->cs);
            if(ix < 0) ix = 0; if(ix >= cl->ncx) ix = cl->ncx - 1;
            if(iy < 0) iy = 0; if(iy >= cl->ncy) iy = cl->ncy - 1;
            if(iz < 0) iz = 0; if(iz >= M) iz = M - 1;
            key[i] = (int) (((int64_t) ix * cl->ncy + iy) * M + iz);
            ct[key[i]] ++;
        }
    }
    /* cell starts, and each thread's first slot in each cell (its counts become its offsets) */
    int64_t c;
    for(c = 0; c < ncell; c ++) {
        int64_t base = cl->start[c];
        for(t = 0; t < nth; t ++) {
            int32_t x = cnt[(size_t) t * ncell + c];
            cnt[(size_t) t * ncell + c] = (int32_t) base;
            base += x;
        }
        cl->start[c + 1] = base;
    }
    int * perm = malloc(sizeof(int) * (p->np + 1));
#pragma omp parallel for schedule(static, 1) num_threads(nth) if(nth > 1)
    for(t = 0; t < nth; t ++) {
        int32_t * ot = cnt + (size_t) t * ncell;
        ptrdiff_t i;
        for(i = np * (int64_t) t / nth; i < np * (int64_t) (t + 1) / nth; i ++) perm[ot[key[i]] ++] = (int) i;
    }
    free(cnt);
    free(key);
    store_permute_threads(p, perm, nth);
    free(perm);
}

/* calls body for every local particle i within distance R of c (periodic); dx[3], r2 available */
#define FOR_SPHERE(cl, p, L, c, R, BODY) do { \
    int _ix0 = (int) floor(((c)[0] - (R)) / (cl)->cs), _ix1 = (int) floor(((c)[0] + (R)) / (cl)->cs); \
    int _iy0 = (int) floor(((c)[1] - (R)) / (cl)->cs), _iy1 = (int) floor(((c)[1] + (R)) / (cl)->cs); \
    int _iz0 = (int) floor(((c)[2] - (R)) / (cl)->cs), _iz1 = (int) floor(((c)[2] + (R)) / (cl)->cs); \
    if(_ix1 - _ix0 >= (cl)->M) { _ix0 = 0; _ix1 = (cl)->M - 1; } \
    if(_iy1 - _iy0 >= (cl)->M) { _iy0 = 0; _iy1 = (cl)->M - 1; } \
    if(_iz1 - _iz0 >= (cl)->M) { _iz0 = 0; _iz1 = (cl)->M - 1; } \
    double _R2 = (R) * (R); \
    int _a, _b, _cz; \
    for(_a = _ix0; _a <= _ix1; _a ++) { \
        int _ax = ((_a % (cl)->M) + (cl)->M) % (cl)->M - (cl)->cx0; \
        if(_ax < 0 || _ax >= (cl)->ncx) continue; \
        for(_b = _iy0; _b <= _iy1; _b ++) { \
            int _by = ((_b % (cl)->M) + (cl)->M) % (cl)->M - (cl)->cy0; \
            if(_by < 0 || _by >= (cl)->ncy) continue; \
            for(_cz = _iz0; _cz <= _iz1; _cz ++) { \
                int _zz = ((_cz % (cl)->M) + (cl)->M) % (cl)->M; \
                int64_t _cell = ((int64_t) _ax * (cl)->ncy + _by) * (cl)->M + _zz; \
                int64_t _j; \
                for(_j = (cl)->start[_cell]; _j < (cl)->start[_cell + 1]; _j ++) { \
                    ptrdiff_t i = _j; \
                    double dx[3]; \
                    dx[0] = periodic((p)->x[i][0] - (c)[0], L); \
                    dx[1] = periodic((p)->x[i][1] - (c)[1], L); \
                    dx[2] = periodic((p)->x[i][2] - (c)[2], L); \
                    double r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]; \
                    if(r2 >= _R2) continue; \
                    BODY \
                } \
            } \
        } \
    } \
} while(0)

/* ranks whose pencil (x, y) overlaps [c - R, c + R]; returns count, ranks in out (size NTask) */
static int
overlap_ranks(PM * pp, const double c[3], double R, int * out, int * stamp, int tag)
{
    int n = 0;
    int ix0 = (int) floor((c[0] - R) * pp->InvCellSize[0]), ix1 = (int) floor((c[0] + R) * pp->InvCellSize[0]);
    int iy0 = (int) floor((c[1] - R) * pp->InvCellSize[1]), iy1 = (int) floor((c[1] + R) * pp->InvCellSize[1]);
    if(ix1 - ix0 >= pp->Nmesh[0]) { ix0 = 0; ix1 = pp->Nmesh[0] - 1; }
    if(iy1 - iy0 >= pp->Nmesh[1]) { iy0 = 0; iy1 = pp->Nmesh[1] - 1; }
    int a, b;
    for(a = ix0; a <= ix1; a ++) for(b = iy0; b <= iy1; b ++) {
        int ipos[3] = {a, b, 0};
        int r = pm_ipos_to_rank(pp, ipos);
        if(stamp[r] != tag) { stamp[r] = tag; out[n ++] = r; }
    }
    return n;
}

/* ------------------------------------------------------------------ grid helpers */

static double
np_sinc(double x) { return x == 0 ? 1.0 : sin(M_PI * x) / (M_PI * x); }

static int
signed_index(ptrdiff_t i, ptrdiff_t N, int halved) { return (!halved && i >= N / 2) ? (int) (i - N) : (int) i; }

/* A row loop (pmkrows.h) holds the factors of its two slow axes in variables, so the compiler can move their products
 * out of the loop, and then contracts a sum such as s0 s0 + s1 s1 + s2 s2 into FMAs differently from the mode-by-mode
 * loop, which changes bits. ROW_OPAQUE(v) makes v a new value in every pass, so the sum is formed as in that loop. */
#if defined(__GNUC__) && defined(__x86_64__)
#define ROW_OPAQUE(v) __asm__("" : "+x"(v))
#elif defined(__GNUC__) && defined(__aarch64__)
#define ROW_OPAQUE(v) __asm__("" : "+w"(v))
#else
#define ROW_OPAQUE(v) __asm__ __volatile__("" : "+m"(v))
#endif

/* to = from K0[ix] K1[iy] K2[iz] over the k modes of the calling thread (called inside a parallel region) */
static void
kernel_product(PM * pm, const FastPMFloat * from, FastPMFloat * to, const double * K0, const double * K1, const double * K2)
{
    PMKIter kiter;
    pm_kiter_init(pm, &kiter);
    if(pm_kiter_fast_axis(pm) == 0) {
        /* rows along x (pmkrows.h): the loop below, mode by mode */
        PMKRow row;
        while(pm_kiter_next_row(&kiter, &row)) {
            const double * k0 = K0 + row.iabs[0];
            const double k1 = K1[row.iabs[1]], k2 = K2[row.iabs[2]];
            const FastPMFloat * f = from + row.ind;
            FastPMFloat * t = to + row.ind;
            ptrdiff_t r;
            for(r = 0; r < row.n; r ++) {
                double K = k0[r] * k1 * k2;
                t[2 * r] = f[2 * r] * K;
                t[2 * r + 1] = f[2 * r + 1] * K;
            }
        }
        return;
    }
    for(; !pm_kiter_stop(&kiter); pm_kiter_next(&kiter)) {
        double K = K0[kiter.iabs[0]] * K1[kiter.iabs[1]] * K2[kiter.iabs[2]];
        to[kiter.ind] = from[kiter.ind] * K;
        to[kiter.ind + 1] = from[kiter.ind + 1] * K;
    }
}

/* the same on a coarse grid gc: kernel K0c along x and y, K2c along z, and 0 on the Nyquist planes */
static void
coarse_kernel_product(PM * pc, int gc, const FastPMFloat * from, FastPMFloat * to, const double * K0c, const double * K2c)
{
    PMKIter kiter;
    pm_kiter_init(pc, &kiter);
    if(pm_kiter_fast_axis(pc) == 0) {
        PMKRow row;
        while(pm_kiter_next_row(&kiter, &row)) {
            int zero = row.iabs[1] == gc / 2 || row.iabs[2] == gc / 2;
            const double k1 = K0c[row.iabs[1]], k2 = K2c[row.iabs[2]];
            const FastPMFloat * f = from + row.ind;
            FastPMFloat * t = to + row.ind;
            ptrdiff_t r;
            for(r = 0; r < row.n; r ++) {
                ptrdiff_t i0 = row.iabs[0] + r;
                double K = (zero || i0 == gc / 2) ? 0 : K0c[i0] * k1 * k2;
                t[2 * r] = f[2 * r] * K;
                t[2 * r + 1] = f[2 * r + 1] * K;
            }
        }
        return;
    }
    for(; !pm_kiter_stop(&kiter); pm_kiter_next(&kiter)) {
        double K = (kiter.iabs[0] == gc / 2 || kiter.iabs[1] == gc / 2 || kiter.iabs[2] == gc / 2) ? 0 :
                   K0c[kiter.iabs[0]] * K0c[kiter.iabs[1]] * K2c[kiter.iabs[2]];
        to[kiter.ind] = from[kiter.ind] * K;
        to[kiter.ind + 1] = from[kiter.ind + 1] * K;
    }
}

/* CIC deposit with the cell and weight arithmetic of cic_update.c (grid point j at x = j L / G), positions
 * shifted by off; only cells in the local region are written (ghosts supply the rest). */
static void
deposit_range(PM * pp, FastPMFloat * canvas, FastPMStore * p, size_t i0, size_t i1, double off, double L, int use_pot)
{
    ptrdiff_t i;
    int G = pp->Nmesh[0];
    for(i = i0; i < i1; i ++) {
        double w = use_pot ? p->potential[i] * C_KMS * C_KMS : 1.0;
        int ic[3]; double d[3];
        int k;
        for(k = 0; k < 3; k ++) {
            double cx = wrap(p->x[i][k] + off, L) * pp->InvCellSize[k];
            ic[k] = (int) cx;
            d[k] = fabs(cx - ic[k]);
        }
        int a, b, c;
        for(a = 0; a < 2; a ++) {
            ptrdiff_t ix = (ic[0] + a) % G - pp->IRegion.start[0];
            if(ix < 0 || ix >= pp->IRegion.size[0]) continue;
            double wa = a ? d[0] : 1 - d[0];
            for(b = 0; b < 2; b ++) {
                ptrdiff_t iy = (ic[1] + b) % G - pp->IRegion.start[1];
                if(iy < 0 || iy >= pp->IRegion.size[1]) continue;
                double wb = b ? d[1] : 1 - d[1];
                for(c = 0; c < 2; c ++) {
                    ptrdiff_t iz = (ic[2] + c) % G - pp->IRegion.start[2];
                    if(iz < 0 || iz >= pp->IRegion.size[2]) continue;
                    double wc = c ? d[2] : 1 - d[2];
                    canvas[ix * pp->IRegion.strides[0] + iy * pp->IRegion.strides[1] + iz * pp->IRegion.strides[2]]
                        += w * wa * wb * wc;
                }
            }
        }
    }
}

static void
deposit(PM * pp, FastPMFloat * canvas, FastPMStore * p, size_t n, double off, double L, int use_pot)
{
    deposit_range(pp, canvas, p, 0, n, off, L, use_pot);
}

/* deposit on nth threads, each on its own copy of the local grid (thread 0 on canvas), the copies then added to
 * canvas in thread order */
static void
deposit_threads(PM * pp, FastPMFloat * canvas, FastPMStore * p, size_t n, double off, double L, int use_pot, int nth)
{
    if(nth <= 1) {
        deposit(pp, canvas, p, n, off, L, use_pot);
        return;
    }
    FastPMFloat ** cp = malloc(sizeof(FastPMFloat *) * nth);
    int t;
    cp[0] = canvas;
    for(t = 1; t < nth; t ++) {
        cp[t] = pm_alloc(pp);
        pm_clear(pp, cp[t]);
    }
#pragma omp parallel num_threads(nth)
    {
        int it = 0, nt = 1;
#ifdef _OPENMP
        it = omp_get_thread_num();
        nt = omp_get_num_threads();
#endif
        deposit_range(pp, cp[it], p, n * it / nt, n * (it + 1) / nt, off, L, use_pot);
    }
    ptrdiff_t i;
    for(t = 1; t < nth; t ++) {
        FastPMFloat * c = cp[t];
#pragma omp parallel for schedule(static) num_threads(nth)
        for(i = 0; i < pp->allocsize; i ++) canvas[i] += c[i];
    }
    for(t = nth - 1; t >= 1; t --) pm_free(pp, cp[t]);   /* the memory stack: last allocated first */
    free(cp);
}

/* ------------------------------------------------------------------ ghost faces of a real-space grid */

/* The neighbouring ranks' boundary planes of a real field on the IRegion of pp (decomposed in x and y, z whole on
 * every rank), periodic: xm[iy * G + iz] holds the plane x = start - 1 and xp x = start + size, ym[ix * G + iz] the
 * plane y = start - 1 and yp y = start + size. The rank of mesh cell (px, py) is px Nproc[1] + py, as
 * pm_ipos_to_rank. */
typedef struct {
    FastPMFloat * xm, * xp, * ym, * yp, * lo, * hi;
} GhostFaces;

static void
ghost_faces_alloc(PM * pp, GhostFaces * g)
{
    size_t nx = pp->IRegion.size[0], ny = pp->IRegion.size[1], nz = pp->Nmesh[2];
    if(nx == 0 || ny == 0) fastpm_raise(-1, "halo_otf: empty field region (%zu x %zu planes) on a rank\n", nx, ny);
    size_t m = (nx > ny ? nx : ny) * nz + 1;
    g->xm = malloc(sizeof(FastPMFloat) * (ny * nz + 1));
    g->xp = malloc(sizeof(FastPMFloat) * (ny * nz + 1));
    g->ym = malloc(sizeof(FastPMFloat) * (nx * nz + 1));
    g->yp = malloc(sizeof(FastPMFloat) * (nx * nz + 1));
    g->lo = malloc(sizeof(FastPMFloat) * m);
    g->hi = malloc(sizeof(FastPMFloat) * m);
}

static void
ghost_faces_free(GhostFaces * g)
{
    free(g->hi); free(g->lo); free(g->yp); free(g->ym); free(g->xp); free(g->xm);
}

/* exchange the x faces (needx) and the y faces (needy) of f, on the 2-D process mesh of pp (collective there) */
static void
ghost_faces_fill(PM * pp, const FastPMFloat * f, int needx, int needy, GhostFaces * g)
{
    ptrdiff_t nx = pp->IRegion.size[0], ny = pp->IRegion.size[1], nz = pp->Nmesh[2];
    ptrdiff_t s0 = pp->IRegion.strides[0], s1 = pp->IRegion.strides[1];
    int Nx = pp->Nproc[0], Ny = pp->Nproc[1];
    int px = pp->Grid.MeshtoCart[0][pp->IRegion.start[0]], py = pp->Grid.MeshtoCart[1][pp->IRegion.start[1]];
    ptrdiff_t i, k;
    if(needx) {
        for(i = 0; i < ny; i ++)
            for(k = 0; k < nz; k ++) {
                g->lo[i * nz + k] = f[i * s1 + k];
                g->hi[i * nz + k] = f[(nx - 1) * s0 + i * s1 + k];
            }
        int rm = ((px - 1 + Nx) % Nx) * Ny + py, rp = ((px + 1) % Nx) * Ny + py;
        int nb = (int) (sizeof(FastPMFloat) * ny * nz);
        /* my plane x = start goes to x - 1, where it is the plane after its end; mine comes from x + 1 */
        MPI_Sendrecv(g->lo, nb, MPI_BYTE, rm, 7101, g->xp, nb, MPI_BYTE, rp, 7101, pp->Comm2D, MPI_STATUS_IGNORE);
        MPI_Sendrecv(g->hi, nb, MPI_BYTE, rp, 7102, g->xm, nb, MPI_BYTE, rm, 7102, pp->Comm2D, MPI_STATUS_IGNORE);
    }
    if(needy) {
        for(i = 0; i < nx; i ++)
            for(k = 0; k < nz; k ++) {
                g->lo[i * nz + k] = f[i * s0 + k];
                g->hi[i * nz + k] = f[i * s0 + (ny - 1) * s1 + k];
            }
        int rm = px * Ny + (py - 1 + Ny) % Ny, rp = px * Ny + (py + 1) % Ny;
        int nb = (int) (sizeof(FastPMFloat) * nx * nz);
        MPI_Sendrecv(g->lo, nb, MPI_BYTE, rm, 7103, g->yp, nb, MPI_BYTE, rp, 7103, pp->Comm2D, MPI_STATUS_IGNORE);
        MPI_Sendrecv(g->hi, nb, MPI_BYTE, rp, 7104, g->ym, nb, MPI_BYTE, rm, 7104, pp->Comm2D, MPI_STATUS_IGNORE);
    }
}

/* f at local cell (ix, iy, iz), one cell outside the region in x or in y read from the faces */
static inline double
ghost_value(PM * pp, const FastPMFloat * f, const GhostFaces * g, ptrdiff_t ix, ptrdiff_t iy, ptrdiff_t iz)
{
    ptrdiff_t nz = pp->Nmesh[2];
    if(ix < 0) return g->xm[iy * nz + iz];
    if(ix >= pp->IRegion.size[0]) return g->xp[iy * nz + iz];
    if(iy < 0) return g->ym[ix * nz + iz];
    if(iy >= pp->IRegion.size[1]) return g->yp[ix * nz + iz];
    return f[ix * pp->IRegion.strides[0] + iy * pp->IRegion.strides[1] + iz];
}

/* (f(n + e_d) - f(n - e_d)) / 2 at local cell (ix, iy, iz): the symbol of this difference is i sin(2 pi m_d / G) */
static double
central_diff(PM * pp, const FastPMFloat * f, const GhostFaces * g, ptrdiff_t ix, ptrdiff_t iy, ptrdiff_t iz, int d)
{
    ptrdiff_t G = pp->Nmesh[2];
    double vp, vm;
    if(d == 0) {
        vp = ghost_value(pp, f, g, ix + 1, iy, iz);
        vm = ghost_value(pp, f, g, ix - 1, iy, iz);
    } else if(d == 1) {
        vp = ghost_value(pp, f, g, ix, iy + 1, iz);
        vm = ghost_value(pp, f, g, ix, iy - 1, iz);
    } else {
        vp = ghost_value(pp, f, g, ix, iy, (iz + 1) % G);
        vm = ghost_value(pp, f, g, ix, iy, (iz + G - 1) % G);
    }
    return 0.5 * (vp - vm);
}

/* 1-D kernel of vahc_fast._kernel: DFT of exp(-x^2 / 2 Rs^2) sampled at x = kf / G (box units), normalised */
static void
kernel1d(int G, double Rs, double * K, int nth)
{
    double * g = malloc(sizeof(double) * G);
    int j, m;
    double sum = 0;
    for(j = 0; j < G; j ++) {
        int jw = j >= G / 2 ? j - G : j;
        g[j] = exp(-0.5 * (double) jw * jw / ((double) G * Rs) / ((double) G * Rs));
        sum += g[j];
    }
#pragma omp parallel for private(j) schedule(static) num_threads(nth) if(nth > 1)
    for(m = 0; m < G; m ++) {
        double s = 0;
        for(j = 0; j < G; j ++) s += g[j] * cos(2 * M_PI * (double) j * m / G);
        K[m] = s / sum;
    }
    free(g);
}

/* request for a field value at a grid cell (NGP) or a weighted cell (CIC corner) */
typedef struct {
    int64_t hslot;   /* index in the requester's halo array */
    int64_t cell;    /* local offset at the owner, filled by the owner */
    int32_t ipos[3];
    int32_t src;
    float w;
    int32_t kind;    /* 0 NGP, 1 CIC (b1) */
} Req;

/* owner rank of a global k-space index of a PM (Cartesian decomposition of ORegion) */
typedef struct {
    int G[3];
    int * id[3];          /* index -> interval id per axis */
    int nint[3];
    int * rank;           /* (id0, id1, id2) -> rank */
} KOwner;

static void
kowner_init(KOwner * ko, PM * pm, MPI_Comm comm)
{
    int NTask, r, d;
    MPI_Comm_size(comm, &NTask);
    int64_t mine[6], * all = malloc(sizeof(int64_t) * 6 * NTask);
    for(d = 0; d < 3; d ++) { mine[d] = pm->ORegion.start[d]; mine[3 + d] = pm->ORegion.size[d]; }
    MPI_Allgather(mine, 6, MPI_INT64_T, all, 6, MPI_INT64_T, comm);
    for(d = 0; d < 3; d ++) {
        ko->G[d] = d == 2 ? pm->Nmesh[2] / 2 + 1 : pm->Nmesh[d];
        ko->id[d] = malloc(sizeof(int) * ko->G[d]);
        int j;
        for(j = 0; j < ko->G[d]; j ++) ko->id[d][j] = -1;
        /* interval ids: number the distinct starts in order */
        int n = 0;
        for(j = 0; j < ko->G[d]; j ++) {
            for(r = 0; r < NTask; r ++)
                if(all[6 * r + 3 + d] > 0 && all[6 * r + d] == j) break;
            if(r < NTask) n ++;
            ko->id[d][j] = n - 1;
        }
        ko->nint[d] = n;
    }
    ko->rank = malloc(sizeof(int) * ko->nint[0] * ko->nint[1] * ko->nint[2]);
    for(r = 0; r < ko->nint[0] * ko->nint[1] * ko->nint[2]; r ++) ko->rank[r] = -1;
    for(r = 0; r < NTask; r ++) {
        if(all[6 * r + 3] <= 0 || all[6 * r + 4] <= 0 || all[6 * r + 5] <= 0) continue;
        int i0 = ko->id[0][all[6 * r]], i1 = ko->id[1][all[6 * r + 1]], i2 = ko->id[2][all[6 * r + 2]];
        ko->rank[(i0 * ko->nint[1] + i1) * ko->nint[2] + i2] = r;
    }
    free(all);
}

static int
kowner_rank(KOwner * ko, const int i[3])
{
    int r = ko->rank[(ko->id[0][i[0]] * ko->nint[1] + ko->id[1][i[1]]) * ko->nint[2] + ko->id[2][i[2]]];
    if(r < 0) fastpm_raise(-1, "halo_otf: no owner for k index %d %d %d\n", i[0], i[1], i[2]);
    return r;
}

static void
kowner_free(KOwner * ko)
{
    int d;
    for(d = 0; d < 3; d ++) free(ko->id[d]);
    free(ko->rank);
}

/* 6-point Lagrange weights at nodes -2..3 for t in [0, 1) */
#define NLAG 6
static void
lagrange6(double t, double w[NLAG])
{
    int j, k;
    for(j = 0; j < NLAG; j ++) {
        double v = 1;
        for(k = 0; k < NLAG; k ++) if(k != j) v *= (t - (k - 2)) / (double) (j - k);
        w[j] = v;
    }
}

/* ------------------------------------------------------------------ main */

/* Peak resident memory of each stage, for the memory budget of large runs: the high-water mark of each process since
 * the previous call (VmHWM), summed over ranks, and the resident memory now (VmRSS). The mark is reset through
 * /proc/self/clear_refs (Linux >= 4.0). RSS counts shared pages (libraries, MPI shared memory) once per process.
 * Collective; silent where /proc is missing (macOS). */
static void
otf_mem(MPI_Comm comm, int snap, const char * stage)
{
    double loc[2] = {-1, -1};   /* VmHWM, VmRSS in kB */
    FILE * f = fopen("/proc/self/status", "r");
    if(f) {
        char line[256];
        while(fgets(line, sizeof line, f)) {
            if(!strncmp(line, "VmHWM:", 6)) loc[0] = atof(line + 6);
            else if(!strncmp(line, "VmRSS:", 6)) loc[1] = atof(line + 6);
        }
        fclose(f);
    }
    double sum[2], mx, mn;
    MPI_Allreduce(loc, sum, 2, MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(&loc[0], &mx, 1, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(&loc[0], &mn, 1, MPI_DOUBLE, MPI_MIN, comm);
    if(mn >= 0)
        fastpm_info("halo_otf memory snap %d %-8s: peak %.3f GB (VmHWM summed over ranks), now %.3f GB, "
                    "largest rank peak %.3f GB\n", snap, stage, sum[0] * 1024 / 1e9, sum[1] * 1024 / 1e9, mx * 1024 / 1e9);
    f = fopen("/proc/self/clear_refs", "w");
    if(f) { fputs("5", f); fclose(f); }
}

/* ------------------------------------------------------------------ split: cores, fragments, SO acceptance radius */

/* The split's cores, local copies: those of the split_ll FOF, or with split_ll2 the cores that were not cut and the
 * fragments of those that were. Global values (size, centre of mass, mean velocity) are the same on every copy. */
typedef struct {
    ptrdiff_t n;
    uint64_t * minid;     /* key: FOF minid of the core, or of the finer core a fragment is cut around */
    int64_t * length;
    double (*x)[3];       /* FastPM frame */
    double (*v)[3];
    uint8_t * mask;       /* primary copy */
    uint8_t * frag;       /* a fragment */
} CoreSet;

static void
coreset_alloc(CoreSet * cs, ptrdiff_t n)
{
    cs->n = n;
    cs->minid = malloc(sizeof(uint64_t) * (n + 1));
    cs->length = malloc(sizeof(int64_t) * (n + 1));
    cs->x = malloc(sizeof(double) * 3 * (n + 1));
    cs->v = malloc(sizeof(double) * 3 * (n + 1));
    cs->mask = calloc(n + 1, 1);
    cs->frag = calloc(n + 1, 1);
}

static void
coreset_free(CoreSet * cs)
{
    free(cs->minid); free(cs->length); free(cs->x); free(cs->v); free(cs->mask); free(cs->frag);
}

static void
coreset_copy(CoreSet * cs, ptrdiff_t j, FastPMStore * cores, ptrdiff_t c)
{
    int d;
    cs->minid[j] = cores->minid[c]; cs->length[j] = cores->length[c]; cs->mask[j] = cores->mask[c]; cs->frag[j] = 0;
    for(d = 0; d < 3; d ++) { cs->x[j][d] = cores->x[c][d]; cs->v[j][d] = cores->v[c][d]; }
}

/* split_ll2: a finer core (primary copy) at the rank of its core's key */
typedef struct { uint64_t pkey, key; int64_t n; double x[3]; } SubRec;
static int cmp_subrec(const void * a_, const void * b_) {
    const SubRec * x = a_, * y = b_;
    if(x->pkey != y->pkey) return x->pkey < y->pkey ? -1 : 1;
    if(x->n != y->n) return x->n > y->n ? -1 : 1;
    return x->key < y->key ? -1 : x->key > y->key;
}
/* split_ll2: partial sums of a fragment's local copy, about its finer core's centre x0 */
typedef struct { uint64_t key; int64_t n; double x0[3], sx[3], sv[3]; int32_t src, idx; int32_t prim; } FragSum;
static int cmp_fragsum(const void * a_, const void * b_) {
    const FragSum * x = a_, * y = b_;
    if(x->key != y->key) return x->key < y->key ? -1 : 1;
    if(x->src != y->src) return x->src < y->src ? -1 : 1;
    return x->idx < y->idx ? -1 : x->idx > y->idx;   /* fixed order of the partial sums: reproducible rounding */
}

/* split_ll2: (key, entry) of the finer cores of the local copies, sorted by key, to find a particle's finer core */
typedef struct { uint64_t key; int64_t t; } KeyIdx;
static int cmp_keyidx(const void * a_, const void * b_) {
    const KeyIdx * x = a_, * y = b_;
    if(x->key != y->key) return x->key < y->key ? -1 : 1;
    return x->t < y->t ? -1 : x->t > y->t;
}

/* split_ll2 (see the option's help). cores, head2: the split_ll FOF store and the core of each local particle (local
 * copy, -1 none). Builds cs; on return head2 indexes cs. Collective. */
static void
split_fragments(HaloOTFParams * P, FastPMFOFFinder * fof, FastPMStore * p, FastPMStore * cores, ptrdiff_t * head2,
                CoreSet * cs, MPI_Comm comm)
{
    int ThisTask, NTask;
    MPI_Comm_rank(comm, &ThisTask);
    MPI_Comm_size(comm, &NTask);
    double L = P->boxsize, tf = MPI_Wtime();
    int nmin2 = P->split_nmin2 > 0 ? P->split_nmin2 : P->nmin;
    ptrdiff_t nc = cores->np, i, c;
    size_t a;
    /* 1. the finer cores: a FOF at split_ll2 on the particles of the cores that can hold two (nested: each lies in
     * one core). They go into a store of their own (positions and IDs, in their order) with ghosts within the first
     * FOF's linking length: the same particles and ghosts, in the same order, as the mask on the full store gave, so
     * the same tree, groups and group order; but the FOF's arrays (26 B per particle and ghost: head, minid, the
     * halo offsets) scale with these particles, not with all (at 2048^3 split_ll2 held the run's memory peak) */
    size_t ncidx = sizeof(int32_t) * (p->np + 1);
    int32_t * cidx = otf_map(ncidx);   /* index in the store, -1 if not in it */
    ptrdiff_t nca = 0;
    for(i = 0; i < p->np; i ++)
        cidx[i] = head2[i] >= 0 && cores->length[head2[i]] >= 2 * nmin2 ? (int32_t) nca ++ : -1;
    /* the merge's tags of these particles in the whole store (fof.c: index + rank * the largest np) */
    uint64_t npmax = p->np;
    MPI_Allreduce(MPI_IN_PLACE, &npmax, 1, MPI_UINT64_T, MPI_MAX, comm);
    size_t nctag = sizeof(uint64_t) * (nca + 1);
    uint64_t * ctag = otf_map(nctag);
    FastPMStore cp[1];
    fastpm_store_init(cp, "OTFll2", nca + 1, COLUMN_POS | COLUMN_ID, FASTPM_MEMORY_STACK);
    for(i = 0; i < p->np; i ++) {
        if(cidx[i] < 0) continue;
        ptrdiff_t j = cidx[i];
        int d;
        for(d = 0; d < 3; d ++) cp->x[j][d] = p->x[i][d];
        cp->id[j] = p->id[i];
        ctag[j] = (uint64_t) i + (uint64_t) ThisTask * npmax;
    }
    cp->np = nca;
    cp->meta = p->meta;
    FastPMFOFFinder f2 = { .periodic = fof->periodic, .nmin = nmin2, .kdtree_thresh = fof->kdtree_thresh,
                           .nthreads = fof->nthreads, .tags = ctag };
    fastpm_fof_init(&f2, P->ll * L / P->nc, cp, fof->pm);   /* the first FOF's ghost margin, as its finder */
    if(MPIU_Any(comm, cp->np != nca))
        fastpm_raise(-1, "halo_otf split_ll2: the store of the finer cores' particles moved in the FOF decomposition\n");
    FastPMStore sub[1];
    fastpm_store_set_name(sub, "OTFsub");
    ptrdiff_t * hc = fastpm_fof_execute(&f2, P->split_ll2 * L / P->nc, sub, NULL);   /* top of the memory stack */
    otf_unmap(ctag, nctag);   /* read by the FOF's merge only */
    f2.tags = NULL;
#define HEAD3(i) (cidx[i] >= 0 ? hc[cidx[i]] : -1)
    ptrdiff_t ns = sub->np;
    /* 2. each finer core (primary copy) to the rank of its core's key, which keeps the cores holding two or more */
    uint64_t * pk = malloc(sizeof(uint64_t) * (ns + 1));
    uint8_t * seen = calloc(ns + 1, 1);
    for(i = 0; i < p->np; i ++) {
        ptrdiff_t j = HEAD3(i);
        if(j < 0 || seen[j]) continue;
        seen[j] = 1; pk[j] = cores->minid[head2[i]];
    }
    size_t nsr = 0;
    for(i = 0; i < ns; i ++) if(sub->mask[i] && seen[i]) nsr ++;
    SubRec * sr = malloc(sizeof(SubRec) * (nsr + 1));
    int * dest = malloc(sizeof(int) * (nsr + 1));
    nsr = 0;
    for(i = 0; i < ns; i ++) {
        if(!(sub->mask[i] && seen[i])) continue;
        SubRec * e = &sr[nsr];
        e->pkey = pk[i]; e->key = sub->minid[i]; e->n = sub->length[i];
        int d;
        for(d = 0; d < 3; d ++) e->x[d] = wrap(sub->x[i][d], L);
        dest[nsr ++] = (int) (pk[i] % (uint64_t) NTask);
    }
    free(seen); free(pk);
    size_t nt;
    SubRec * T = exchange(sr, dest, nsr, sizeof(SubRec), &nt, comm);
    free(sr); free(dest);
    qsort(T, nt, sizeof(SubRec), cmp_subrec);   /* by core, then size (descending) */
    {
        size_t m = 0;
        a = 0;
        while(a < nt) {
            size_t b = a;
            while(b < nt && T[b].pkey == T[a].pkey) b ++;
            if(b - a >= 2) { memmove(&T[m], &T[a], sizeof(SubRec) * (b - a)); m += b - a; }
            a = b;
        }
        nt = m;
    }
    /* 3. every local copy of a cut core gets its finer cores */
    typedef struct { uint64_t pkey; int32_t src, idx; } FQ;
    typedef struct { uint64_t key; int64_t n; double x[3]; int32_t idx; } FA;
    size_t nq = 0;
    for(c = 0; c < nc; c ++) if(cores->length[c] >= 2 * nmin2) nq ++;
    FQ * q = malloc(sizeof(FQ) * (nq + 1));
    dest = malloc(sizeof(int) * (nq + 1));
    nq = 0;
    for(c = 0; c < nc; c ++) {
        if(cores->length[c] < 2 * nmin2) continue;
        q[nq].pkey = cores->minid[c]; q[nq].src = ThisTask; q[nq].idx = (int32_t) c;
        dest[nq ++] = (int) (cores->minid[c] % (uint64_t) NTask);
    }
    size_t nqr;
    FQ * qr = exchange(q, dest, nq, sizeof(FQ), &nqr, comm);
    free(q); free(dest);
    size_t cap = 16, na = 0;
    FA * ans = malloc(sizeof(FA) * cap);
    int * dd = malloc(sizeof(int) * cap);
    for(a = 0; a < nqr; a ++) {
        size_t lo = 0, hi = nt;   /* first entry with pkey >= the query's */
        while(lo < hi) { size_t mid = (lo + hi) / 2; if(T[mid].pkey < qr[a].pkey) lo = mid + 1; else hi = mid; }
        for(; lo < nt && T[lo].pkey == qr[a].pkey; lo ++) {
            if(na == cap) { cap *= 2; ans = realloc(ans, sizeof(FA) * cap); dd = realloc(dd, sizeof(int) * cap); }
            ans[na].key = T[lo].key; ans[na].n = T[lo].n; memcpy(ans[na].x, T[lo].x, sizeof ans[na].x);
            ans[na].idx = qr[a].idx; dd[na ++] = qr[a].src;
        }
    }
    free(qr); free(T);
    size_t nfa;
    FA * fa = exchange(ans, dd, na, sizeof(FA), &nfa, comm);
    free(ans); free(dd);
    /* entries of local copy c: fstart[c] .. fstart[c + 1], in the owner's order (decreasing size) */
    int64_t * fstart = calloc(nc + 2, sizeof(int64_t));
    for(a = 0; a < nfa; a ++) fstart[fa[a].idx + 1] ++;
    for(c = 0; c < nc; c ++) fstart[c + 1] += fstart[c];
    {
        FA * tmp = malloc(sizeof(FA) * (nfa + 1));
        int64_t * fill = malloc(sizeof(int64_t) * (nc + 1));
        memcpy(fill, fstart, sizeof(int64_t) * nc);
        for(a = 0; a < nfa; a ++) tmp[fill[fa[a].idx] ++] = fa[a];
        free(fill); free(fa); fa = tmp;
    }
    /* 4. each particle of a cut core to its fragment: the finer core it is in, else the nearest in units of the
     * finer cores' sizes, d^2 / n^(2/3); partial sums of each entry (a fragment's local copy) */
    int64_t * fcnt = calloc(nfa + 1, sizeof(int64_t));
    double (*fsx)[3] = calloc(nfa + 1, sizeof(double) * 3);
    double (*fsv)[3] = calloc(nfa + 1, sizeof(double) * 3);
    if(nfa >= INT32_MAX) fastpm_raise(-1, "halo_otf split_ll2: %zu fragment entries on a rank\n", nfa);
    size_t npf = sizeof(int32_t) * (p->np + 1);
    int32_t * pf = otf_map(npf);   /* the fragment entry of each particle, -1 none */
    double * w = malloc(sizeof(double) * (nfa + 1));
    for(a = 0; a < nfa; a ++) w[a] = pow((double) fa[a].n, -2.0 / 3);
    /* a particle's finer core among its core's entries: binary search in (key, entry) (the first entry of that key
     * in the core's range, as a scan of the range would find) */
    KeyIdx * ki = malloc(sizeof(KeyIdx) * (nfa + 1));
    for(a = 0; a < nfa; a ++) { ki[a].key = fa[a].key; ki[a].t = (int64_t) a; }
    qsort(ki, nfa, sizeof(KeyIdx), cmp_keyidx);
    /* a particle in none of its core's finer cores goes to the nearest: kd trees over the entries of the cores with
     * many (fragtree.c; the entry of the scan, the same values); FASTPM_FRAGTREE_CHECK set: the scan as well, and the
     * entries that differ are counted (a check) */
    double (*fx)[3] = malloc(sizeof(double) * 3 * (nfa + 1));
    for(a = 0; a < nfa; a ++) memcpy(fx[a], fa[a].x, sizeof fx[a]);
    double tt = MPI_Wtime();
    const char * ftn = getenv("FASTPM_FRAGTREE_NMIN");   /* least entries of a core with a tree (32; lower: a test) */
    FragTree * ftree = fragtree_build((const double (*)[3]) fx, w, fstart, nc, L, ftn ? atoi(ftn) : 32);
    const int ftcheck = getenv("FASTPM_FRAGTREE_CHECK") != NULL;
    int64_t ftq = 0, ftbad = 0;
    /* with FOF threads: the assignment on threads (the rank's share of the node by its work); the sums below stay in
     * particle order, so the result does not depend on the threads */
    int nth = 1;
    if(fof->nthreads != 0) {
        double wl = 0;
        for(i = 0; i < p->np; i ++) if(head2[i] >= 0) wl += (double) (fstart[head2[i] + 1] - fstart[head2[i]]);
        nth = fastpm_fof_thread_count(fof->nthreads, wl, comm);
        if(nth < 1) nth = 1;
    }
#pragma omp parallel for schedule(dynamic, 256) num_threads(nth) if(nth > 1) reduction(+: ftq, ftbad)
    for(i = 0; i < p->np; i ++) {
        pf[i] = -1;
        ptrdiff_t ci = head2[i];
        if(ci < 0 || fstart[ci + 1] == fstart[ci]) continue;
        int64_t t, bt = -1;
        ptrdiff_t h3 = HEAD3(i);
        if(h3 >= 0) {
            uint64_t k3 = sub->minid[h3];
            size_t lo = 0, hi = nfa;
            while(lo < hi) { size_t mid = (lo + hi) / 2; if(ki[mid].key < k3) lo = mid + 1; else hi = mid; }
            for(; lo < nfa && ki[lo].key == k3; lo ++)
                if(ki[lo].t >= fstart[ci] && ki[lo].t < fstart[ci + 1]) { bt = ki[lo].t; break; }
        }
        int d;
        if(bt < 0) {
            double xi[3];
            for(d = 0; d < 3; d ++) xi[d] = (double) p->x[i][d];
            int64_t tb = fragtree_nearest(ftree, ci, xi);
            if(tb < 0 || ftcheck) {
                double best = DBL_MAX;
                for(t = fstart[ci]; t < fstart[ci + 1]; t ++) {
                    double v = fragtree_d2w(xi, fx[t], w[t], L);
                    if(v < best) { best = v; bt = t; }
                }
                if(tb >= 0) { ftq ++; ftbad += tb != bt; }
            } else bt = tb;
        }
        pf[i] = (int32_t) bt;
    }
    {
        int64_t st[4];
        fragtree_stats(ftree, &st[0], &st[1]);
        st[2] = ftq; st[3] = ftbad;
        MPI_Allreduce(MPI_IN_PLACE, st, 4, MPI_INT64_T, MPI_SUM, comm);
        fastpm_info("halo_otf split_ll2: nearest finer cores on kd trees for %ld cores (%ld entries); %.2f s (rank 0)\n",
                    (long) st[0], (long) st[1], MPI_Wtime() - tt);
        if(ftcheck) fastpm_info("halo_otf split_ll2: fragtree check: %ld of %ld particles found another entry than the scan\n",
                                (long) st[3], (long) st[2]);
    }
    fragtree_free(ftree);
    free(fx);
    free(ki);
    for(i = 0; i < p->np; i ++) {
        int64_t bt = pf[i];
        if(bt < 0) continue;
        int d;
        fcnt[bt] ++;
        for(d = 0; d < 3; d ++) { fsx[bt][d] += periodic((double) p->x[i][d] - fa[bt].x[d], L); fsv[bt][d] += p->v[i][d]; }
    }
    free(w);
#undef HEAD3
    fastpm_memory_free(cp->mem, hc);
    fastpm_fof_destroy(&f2);
    fastpm_store_destroy(cp);
    otf_unmap(cidx, ncidx);
    fastpm_store_destroy(sub);
    /* 5. reduce each fragment at the rank key % NTask: size, centre of mass, mean velocity; the first copy in
     * (rank, index) order is primary */
    size_t nfs = 0;
    for(a = 0; a < nfa; a ++) if(fcnt[a] > 0) nfs ++;
    FragSum * fs = malloc(sizeof(FragSum) * (nfs + 1));
    dest = malloc(sizeof(int) * (nfs + 1));
    nfs = 0;
    for(a = 0; a < nfa; a ++) {
        if(fcnt[a] == 0) continue;
        FragSum * e = &fs[nfs];
        e->key = fa[a].key; e->n = fcnt[a]; memcpy(e->x0, fa[a].x, sizeof e->x0);
        memcpy(e->sx, fsx[a], sizeof e->sx); memcpy(e->sv, fsv[a], sizeof e->sv);
        e->src = ThisTask; e->idx = (int32_t) a; e->prim = 0;
        dest[nfs ++] = (int) (fa[a].key % (uint64_t) NTask);
    }
    free(fcnt); free(fsx); free(fsv);
    size_t nfr;
    FragSum * fr = exchange(fs, dest, nfs, sizeof(FragSum), &nfr, comm);
    free(fs); free(dest);
    qsort(fr, nfr, sizeof(FragSum), cmp_fragsum);
    a = 0;
    while(a < nfr) {
        size_t b = a, e;
        int64_t n = 0;
        double sx[3] = {0, 0, 0}, sv[3] = {0, 0, 0};
        int d;
        for(; b < nfr && fr[b].key == fr[a].key; b ++) {
            n += fr[b].n;
            for(d = 0; d < 3; d ++) { sx[d] += fr[b].sx[d]; sv[d] += fr[b].sv[d]; }
        }
        for(e = a; e < b; e ++) {
            fr[e].n = n;
            for(d = 0; d < 3; d ++) { fr[e].sx[d] = wrap(fr[a].x0[d] + sx[d] / n, L); fr[e].sv[d] = sv[d] / n; }
            fr[e].prim = e == a;
        }
        a = b;
    }
    dest = malloc(sizeof(int) * (nfr + 1));
    for(a = 0; a < nfr; a ++) dest[a] = fr[a].src;
    size_t nback;
    FragSum * back = exchange(fr, dest, nfr, sizeof(FragSum), &nback, comm);
    free(fr); free(dest);
    /* 6. the new set: the cores that were not cut (in order), then the fragments' local copies */
    int64_t * newc = malloc(sizeof(int64_t) * (nc + 1));
    ptrdiff_t n0 = 0;
    int64_t ncut = 0, nfrag = 0;
    for(c = 0; c < nc; c ++) {
        newc[c] = fstart[c + 1] == fstart[c] ? n0 ++ : -1;
        if(newc[c] < 0 && cores->mask[c]) ncut ++;
    }
    int64_t * newf = malloc(sizeof(int64_t) * (nfa + 1));
    for(a = 0; a < nfa; a ++) newf[a] = -1;
    coreset_alloc(cs, n0 + (ptrdiff_t) nback);
    for(c = 0; c < nc; c ++) if(newc[c] >= 0) coreset_copy(cs, newc[c], cores, c);
    for(a = 0; a < nback; a ++) {
        ptrdiff_t j = n0 + (ptrdiff_t) a;
        int d;
        newf[back[a].idx] = j;
        cs->minid[j] = back[a].key; cs->length[j] = back[a].n; cs->mask[j] = (uint8_t) back[a].prim; cs->frag[j] = 1;
        for(d = 0; d < 3; d ++) { cs->x[j][d] = back[a].sx[d]; cs->v[j][d] = back[a].sv[d]; }
        nfrag += back[a].prim;
    }
    free(back);
    for(i = 0; i < p->np; i ++) {
        if(head2[i] < 0) continue;
        head2[i] = pf[i] >= 0 ? newf[pf[i]] : newc[head2[i]];
        if(head2[i] < 0) fastpm_raise(-1, "halo_otf split_ll2: particle %td lost its fragment\n", i);
    }
    otf_unmap(pf, npf); free(newc); free(newf); free(fstart); free(fa);
    int64_t tot[2] = {ncut, nfrag};
    MPI_Allreduce(MPI_IN_PLACE, tot, 2, MPI_INT64_T, MPI_SUM, comm);
    fastpm_info("halo_otf split_ll2: %ld cores cut into %ld fragments around finer cores (b = %g, >= %d particles); %.2f s\n",
                (long) tot[0], (long) tot[1], P->split_ll2, nmin2, MPI_Wtime() - tf);
}

/* split_so: the SO radius (thr_vir, outermost crossing, as the SO step) about the centre of mass of each group's
 * main core, from radial counts of all the group's particles in steps of SOA_STEP rref, rref the Rvir of the group's
 * particles outside the other cores (the usual radius); within the crossing step the enclosed count is taken linear
 * in r^3. rc: the cores at the owner of their group, sorted by parent; rso[a] is set for the main core a of each
 * group with another core of >= nmin (0 elsewhere). Collective. */
#define NSOA 200
#define SOA_STEP 0.01
static void
split_so_radii(HaloOTFParams * P, const CoreRec * rc, size_t nrc, const OTFHalo * H, int64_t myoff,
               const int64_t * offs, FastPMStore * p, const int32_t * head, const int64_t * hg,
               const int32_t * glen, ptrdiff_t nh, double rref1, double * rso, MPI_Comm comm)
{
    int ThisTask, NTask;
    MPI_Comm_rank(comm, &ThisTask);
    MPI_Comm_size(comm, &NTask);
    double L = P->boxsize;
    ptrdiff_t i;
    size_t a = 0, nm = 0, j;
    size_t * ma = malloc(sizeof(size_t) * (nrc + 1));       /* the mains that need it (rc index), by parent */
    double * mref = malloc(sizeof(double) * (nrc + 1));
    double * mnm = malloc(sizeof(double) * (nrc + 1));
    while(a < nrc) {
        size_t b = a;
        int64_t nother = 0;
        int any = 0;
        for(; b < nrc && rc[b].parent == rc[a].parent; b ++) if(b > a && rc[b].n >= P->nmin) { any = 1; nother += rc[b].n; }
        if(any) {
            int64_t nmain = H[rc[a].parent - myoff].length - nother;
            if(nmain < rc[a].n) nmain = rc[a].n;
            ma[nm] = a; mnm[nm] = nmain; mref[nm] = rref1 * cbrt((double) nmain); nm ++;
        }
        a = b;
    }
    /* every local copy of a group of >= 2 nmin asks its owner for the main's centre */
    typedef struct { int64_t g; int32_t src, idx; } SQ;
    typedef struct { int64_t g; double x[3], rref; int32_t idx; } SA;
    typedef struct { int64_t g; int32_t cnt[NSOA]; } SH;
    size_t nq = 0;
    for(i = 0; i < nh; i ++) if(hg[i] >= 0 && glen[i] >= 2 * P->nmin) nq ++;
    SQ * q = malloc(sizeof(SQ) * (nq + 1));
    int * dest = malloc(sizeof(int) * (nq + 1));
    nq = 0;
    for(i = 0; i < nh; i ++) {
        if(!(hg[i] >= 0 && glen[i] >= 2 * P->nmin)) continue;
        q[nq].g = hg[i]; q[nq].src = ThisTask; q[nq].idx = (int32_t) i;
        dest[nq ++] = owner_of(hg[i], offs, NTask);
    }
    size_t nqr;
    SQ * qr = exchange(q, dest, nq, sizeof(SQ), &nqr, comm);
    free(q); free(dest);
    SA * ans = malloc(sizeof(SA) * (nqr + 1));
    dest = malloc(sizeof(int) * (nqr + 1));
    size_t na = 0;
    for(a = 0; a < nqr; a ++) {
        size_t lo = 0, hi = nm;
        while(lo < hi) { size_t mid = (lo + hi) / 2; if(rc[ma[mid]].parent < qr[a].g) lo = mid + 1; else hi = mid; }
        if(lo == nm || rc[ma[lo]].parent != qr[a].g) continue;
        ans[na].g = qr[a].g; memcpy(ans[na].x, rc[ma[lo]].x, sizeof ans[na].x); ans[na].rref = mref[lo];
        ans[na].idx = qr[a].idx; dest[na ++] = qr[a].src;
    }
    free(qr);
    size_t nsa;
    SA * sa = exchange(ans, dest, na, sizeof(SA), &nsa, comm);
    free(ans); free(dest);
    /* radial counts of each answered copy's local particles */
    int64_t * slot = malloc(sizeof(int64_t) * (nh + 1));
    for(i = 0; i < nh; i ++) slot[i] = -1;
    for(a = 0; a < nsa; a ++) slot[sa[a].idx] = (int64_t) a;
    SH * sh = calloc(nsa + 1, sizeof(SH));
    for(a = 0; a < nsa; a ++) sh[a].g = sa[a].g;
    for(i = 0; i < p->np; i ++) {
        if(head[i] < 0 || slot[head[i]] < 0) continue;
        int64_t s = slot[head[i]];
        double d2 = 0;
        int d;
        for(d = 0; d < 3; d ++) { double dx = periodic((double) p->x[i][d] - sa[s].x[d], L); d2 += dx * dx; }
        double u = sqrt(d2) / (SOA_STEP * sa[s].rref);
        if(u < NSOA) sh[s].cnt[(int) u] ++;
    }
    free(slot); free(sa);
    dest = malloc(sizeof(int) * (nsa + 1));
    for(a = 0; a < nsa; a ++) dest[a] = owner_of(sh[a].g, offs, NTask);
    size_t nsr;
    SH * shr = exchange(sh, dest, nsa, sizeof(SH), &nsr, comm);
    free(sh); free(dest);
    double (*cnt)[NSOA] = calloc(nm + 1, sizeof(double) * NSOA);
    for(a = 0; a < nsr; a ++) {
        size_t lo = 0, hi = nm;
        while(lo < hi) { size_t mid = (lo + hi) / 2; if(rc[ma[mid]].parent < shr[a].g) lo = mid + 1; else hi = mid; }
        if(lo == nm || rc[ma[lo]].parent != shr[a].g) fastpm_raise(-1, "halo_otf split_so: counts for an unknown group\n");
        int e;
        for(e = 0; e < NSOA; e ++) cnt[lo][e] += shr[a].cnt[e];
    }
    free(shr);
    for(j = 0; j < nm; j ++) {
        /* edge e at x_e = e SOA_STEP (units of rref): N(< x_e) >= nmain x_e^3 is a mean density >= thr_vir */
        double cum[NSOA + 1], nmain = mnm[j], R;
        int e, last = -1;
        cum[0] = 0;
        for(e = 0; e < NSOA; e ++) cum[e + 1] = cum[e] + cnt[j][e];
        for(e = NSOA; e >= 1; e --) {
            double xe = e * SOA_STEP;
            if(cum[e] >= 2 && cum[e] >= nmain * xe * xe * xe) { last = e; break; }
        }
        if(last < 0) R = mref[j];                               /* no dense centre: the usual radius */
        else if(last == NSOA) R = NSOA * SOA_STEP * mref[j];
        else {
            double x0 = last * SOA_STEP, x1 = (last + 1) * SOA_STEP;
            double v0 = x0 * x0 * x0, v1 = x1 * x1 * x1, c0 = cum[last], c1 = cum[last + 1];
            double slope = (c1 - c0) / (v1 - v0);
            double v = (c0 - slope * v0) / (nmain - slope);      /* c0 + slope (v - v0) = nmain v */
            if(!(v >= v0)) v = v0; else if(!(v <= v1)) v = v1;   /* the root is in [v0, v1]: rounding only */
            R = cbrt(v) * mref[j];
        }
        rso[ma[j]] = R;
    }
    free(cnt); free(ma); free(mref); free(mnm);
}

/* split outskirts: a grid of the spheres (radius r rout) of one group's kept cores. A particle can only go to a
 * split host whose sphere holds it, and only a core whose sphere holds it can be the nearest in units of the
 * radius when that host is (without split_vel), so the cores listed in the particle's cell (ascending, as the full
 * loop visits them) decide the same as all of them. Offsets are periodic about the main core's centre. */
#ifndef OTF_KGRID
#define OTF_KGRID 16   /* groups with at least this many kept cores get a grid */
#endif
typedef struct { double x0[3], lo[3], h; int n[3]; int64_t * start, * list; } CoreGrid;

static CoreGrid *
coregrid_build(const double (*cx)[3], const double * rad, int64_t K, double rout, double L)
{
    CoreGrid * g = calloc(1, sizeof(CoreGrid));
    int d;
    int64_t t;
    double lo[3], hi[3];
    for(d = 0; d < 3; d ++) { g->x0[d] = cx[0][d]; lo[d] = DBL_MAX; hi[d] = -DBL_MAX; }
    for(t = 0; t < K; t ++) {
        double sr = rad[t] * rout * (1 + 1e-6) + 1e-12;
        for(d = 0; d < 3; d ++) {
            double o = periodic(cx[t][d] - g->x0[d], L);
            if(o - sr < lo[d]) lo[d] = o - sr;
            if(o + sr > hi[d]) hi[d] = o + sr;
        }
    }
    /* about cbrt(K) cells per side (at most 64): the main core's sphere covers them all, a small core a few */
    int G = (int) ceil(cbrt((double) K));
    if(G < 2) G = 2;
    if(G > 64) G = 64;
    double ext = 0;
    for(d = 0; d < 3; d ++) if(hi[d] - lo[d] > ext) ext = hi[d] - lo[d];
    g->h = ext / G * (1 + 1e-9);
    for(d = 0; d < 3; d ++) {
        g->lo[d] = lo[d];
        g->n[d] = (int) floor((hi[d] - lo[d]) / g->h) + 1;
        if(g->n[d] > G) g->n[d] = G;
    }
    int64_t nc = (int64_t) g->n[0] * g->n[1] * g->n[2];
    g->start = calloc(nc + 1, sizeof(int64_t));
    int pass;
    for(pass = 0; pass < 2; pass ++) {
        int64_t * fill = NULL;
        if(pass == 1) {
            int64_t c;
            for(c = 0; c < nc; c ++) g->start[c + 1] += g->start[c];
            g->list = malloc(sizeof(int64_t) * (g->start[nc] + 1));
            fill = malloc(sizeof(int64_t) * (nc + 1));
            memcpy(fill, g->start, sizeof(int64_t) * nc);
        }
        for(t = 0; t < K; t ++) {
            double sr = rad[t] * rout * (1 + 1e-6) + 1e-12;
            int a0[3], a1[3];
            for(d = 0; d < 3; d ++) {
                double o = periodic(cx[t][d] - g->x0[d], L);
                a0[d] = (int) floor((o - sr - g->lo[d]) / g->h);
                a1[d] = (int) floor((o + sr - g->lo[d]) / g->h);
                if(a0[d] < 0) a0[d] = 0;
                if(a1[d] > g->n[d] - 1) a1[d] = g->n[d] - 1;
            }
            int ix, iy, iz;
            for(ix = a0[0]; ix <= a1[0]; ix ++)
            for(iy = a0[1]; iy <= a1[1]; iy ++)
            for(iz = a0[2]; iz <= a1[2]; iz ++) {
                int64_t c = ((int64_t) ix * g->n[1] + iy) * g->n[2] + iz;
                if(pass == 0) g->start[c + 1] ++;
                else g->list[fill[c] ++] = t;   /* t ascending within each cell */
            }
        }
        free(fill);
    }
    return g;
}

/* the cell list of position x (cores t of the group, ascending), or 0 entries if no sphere reaches x */
static int64_t
coregrid_cell(const CoreGrid * g, const double x[3], double L, const int64_t ** list)
{
    int d, ic[3];
    for(d = 0; d < 3; d ++) {
        double o = periodic(x[d] - g->x0[d], L);
        double f = floor((o - g->lo[d]) / g->h);
        if(f < 0 || f >= g->n[d]) return 0;
        ic[d] = (int) f;
    }
    int64_t c = ((int64_t) ic[0] * g->n[1] + ic[1]) * g->n[2] + ic[2];
    *list = g->list + g->start[c];
    return g->start[c + 1] - g->start[c];
}

static void
coregrid_free(CoreGrid * g)
{
    if(!g) return;
    free(g->start); free(g->list); free(g);
}

void
halo_otf_run(HaloOTFParams * P, HaloOTFState * S, FastPMSolver * fastpm, FastPMStore * p, int snap, double aout)
{
    MPI_Comm comm = fastpm->comm;
    int ThisTask, NTask;
    MPI_Comm_rank(comm, &ThisTask);
    MPI_Comm_size(comm, &NTask);
    double L = P->boxsize;
    double Ntot = (double) P->nc * P->nc * P->nc;
    double mp = P->Om * RHO_CRIT * L * L * L / Ntot;
    double shift = 0.5 * L / P->nc;   /* pkdgrav3 frame */
    double zout = 1 / aout - 1;
    int with_pot = p->potential != NULL && zout <= P->pot_maxz + 1e-6;
    double t0 = MPI_Wtime(), tl = t0;
    double tim[8] = {0};
#define LAP(k) do { double _t = MPI_Wtime(); tim[k] += _t - tl; tl = _t; } while(0)
    otf_mem(comm, snap, "before");   /* since the previous output: forces, kicks, drifts, the .pkc of this one */
    exch_max[0] = exch_max[1] = 0; exch_line[0] = exch_line[1] = 0;

    /* ---------------- 1. FOF */
    FastPMStore halos[1];
    fastpm_store_set_name(halos, "OTF");
    FastPMFOFFinder fof = { .periodic = 1, .nmin = P->nmin, .kdtree_thresh = P->kdtree_thresh,
                            .nthreads = P->fof_cores > 0 ? -P->fof_cores : P->fof_threads };
    double ll = P->ll * L / P->nc;
    fastpm_fof_init(&fof, ll, p, fastpm->basepm);
    ptrdiff_t i, k;
    int32_t * head;   /* local halo slot of each particle, -1 for none */
    {
        /* 4 bytes instead of 8 per particle for the rest of halo_otf (34 GB at 2048^3, during the second FOF);
         * only local particles are read below. fof_execute leaves its array on top of the memory stack. */
        ptrdiff_t * head8 = fastpm_fof_execute(&fof, ll, halos, NULL);
        if(halos->np >= INT32_MAX / 2) fastpm_raise(-1, "halo_otf: %td local groups\n", halos->np);
        head = malloc(sizeof(int32_t) * (p->np + 1));
        for(i = 0; i < p->np; i ++) head[i] = (int32_t) head8[i];
        fastpm_memory_free(p->mem, head8);
    }
    otf_mem(comm, snap, "fof");
    ptrdiff_t nh = halos->np;
    ptrdiff_t nh_fof = nh;   /* local slots >= nh_fof are split hosts */
    /* tracked cores (split with track_cores): owned count, owner ranges, and the local particles in them */
    int64_t nvown = 0, * voffsN = NULL, * vgid = NULL;
    size_t nvp = 0;
    ptrdiff_t * vpi = NULL;

    int64_t nown = 0;
    for(i = 0; i < nh; i ++) if(halos->mask[i]) nown ++;
    int64_t myoff = 0, ntot = 0;
    MPI_Exscan(&nown, &myoff, 1, MPI_INT64_T, MPI_SUM, comm);
    if(ThisTask == 0) myoff = 0;
    MPI_Allreduce(&nown, &ntot, 1, MPI_INT64_T, MPI_SUM, comm);
    int64_t * offs = malloc(sizeof(int64_t) * (NTask + 1));
    MPI_Allgather(&myoff, 1, MPI_INT64_T, offs, 1, MPI_INT64_T, comm);
    offs[NTask] = ntot;

    OTFHalo * H = calloc(nown + 1, sizeof(OTFHalo));
    int64_t * hg = malloc(sizeof(int64_t) * (nh + 1));
    {
        int64_t j = 0;
        for(i = 0; i < nh; i ++) {
            hg[i] = -1;
            if(!halos->mask[i]) continue;
            hg[i] = myoff + j;
            OTFHalo * h = &H[j ++];
            h->g = hg[i];
            h->length = halos->length[i];
            int d;
            for(d = 0; d < 3; d ++) {
                h->xcm[d] = wrap(halos->x[i][d], L);
                h->vfof[d] = halos->v[i][d];
                h->cen[d] = h->xcm[d];
            }
            h->phimin = DBL_MAX;
            h->prog = -1;
        }
    }
    /* global index of the non-primary copies, through the rank minid % NTask */
    {
        IdRec * s = malloc(sizeof(IdRec) * (nh + 1));
        int * dest = malloc(sizeof(int) * (nh + 1));
        for(i = 0; i < nh; i ++) {
            s[i].minid = halos->minid[i]; s[i].g = hg[i]; s[i].src = ThisTask; s[i].idx = i;
            dest[i] = (int) (halos->minid[i] % (uint64_t) NTask);
        }
        size_t nr;
        IdRec * r = exchange(s, dest, nh, sizeof(IdRec), &nr, comm);
        free(s); free(dest);
        qsort(r, nr, sizeof(IdRec), cmp_idrec);
        size_t a = 0;
        while(a < nr) {
            size_t b = a;
            int64_t g = -1;
            while(b < nr && r[b].minid == r[a].minid) { if(r[b].g >= 0) g = r[b].g; b ++; }
            size_t c;
            for(c = a; c < b; c ++) r[c].g = g;
            a = b;
        }
        dest = malloc(sizeof(int) * (nr + 1));
        for(a = 0; a < nr; a ++) dest[a] = r[a].src;
        size_t nb;
        IdRec * back = exchange(r, dest, nr, sizeof(IdRec), &nb, comm);
        free(r); free(dest);
        for(a = 0; a < nb; a ++) hg[back[a].idx] = back[a].g;
        free(back);
    }

    /* ---------------- 1b. split FOF groups into hosts (halo_otf_split_ll > 0)
     * FOF at b = 0.2 bridges small halos lying 1-3 Rvir from a larger one into its group; the SO step, centred on
     * the group's main density peak, then misses them, although a 6D / SO finder keeps them as separate hosts (not
     * subhalos). A second FOF with the shorter linking length split_ll (same finder, nested groups) finds the dense
     * cores of each b = 0.2 group. At the owner of the group, cores are taken in decreasing size: the largest is
     * the main core; another core of >= nmin particles becomes a host of its own when its centre of mass lies
     * outside split_rfac x Rvir of every core kept before it (main and earlier split hosts). Rvir is estimated as
     * (thr_200b / thr_vir)^(1/3) R200b(N), with N the group's particles not in other cores (main) or the core's
     * particles (a split host). The core's particles move to the new host (its FOF members for centring, links and
     * Nfof); all other particles, including bridges and rejected cores (subhalos), stay with the group. Split hosts
     * carry flags bit 9, and their particles bit 29 of hprev. Hysteresis (split_hyst > 0): a core more than half of
     * whose particles were in a split host at the previous output needs only to lie beyond split_hyst times that
     * radius, so a host near the boundary is not split at one output and absorbed at the next. Outskirts (below):
     * group particles outside the cores go to the split host whose sphere holds them. */
    if(P->split_ll > 0) {
        double tsplit = MPI_Wtime();
        /* profile of the split's parts on this rank (wall time, waits in exchanges included), logged as max and mean
         * over ranks at the end of the split: a part whose max is far above its mean is unbalanced local work */
        double tsp[13] = {0}, tsl = tsplit;
#define SLAP(k) do { double _t = MPI_Wtime(); tsp[k] += _t - tsl; tsl = _t; } while(0)
        double a3s = aout * aout * aout, Omas = P->Om / a3s / (P->Om / a3s + 1 - P->Om), xs = Omas - 1;
        double rvf = cbrt(200.0 / ((18 * M_PI * M_PI + 82 * xs - 39 * xs * xs) / Omas));   /* Rvir / R200b at equal N */
        double rfac = P->split_rfac * rvf;
        double rho200 = 200 * P->Om * RHO_CRIT;
        FastPMStore cores[1];
        fastpm_store_set_name(cores, "OTFcores");
        /* only particles of groups with >= 2 nmin members can form a split host (a core of >= nmin and a main core
         * at least as large), so the second FOF links those alone: same cores, a fraction of the cost */
        /* sized to the store's capacity: when particles and ghosts fit in it, the kd-tree builder appends the
         * ghosts' mask after the local particles' in this array (libfastpm/fof.c _create_kdtree) */
        size_t nact = p->np_upper > p->np ? p->np_upper : p->np;
        FastPMParticleMaskType * act = calloc(nact + 1, sizeof(FastPMParticleMaskType));
        for(i = 0; i < p->np; i ++) act[i] = head[i] >= 0 && halos->length[head[i]] >= 2 * P->nmin;
        ptrdiff_t * head2 = fastpm_fof_execute(&fof, P->split_ll * L / P->nc, cores, act);
        free(act);
        SLAP(0);
        otf_mem(comm, snap, "splitfof");   /* the split's memory in parts: its FOF, split_ll2, the rest ("split") */
        /* the split's cores: the FOF's, or with split_ll2 the cores not cut and the fragments of those cut */
        CoreSet cset[1];
        if(P->split_ll2 > 0) split_fragments(P, &fof, p, cores, head2, cset, comm);
        else {
            coreset_alloc(cset, cores->np);
            for(i = 0; i < cores->np; i ++) coreset_copy(cset, i, cores, i);
        }
        SLAP(1);
        if(P->split_ll2 > 0) otf_mem(comm, snap, "ll2");
        ptrdiff_t nc2 = cset->n;
        /* hysteresis: particles of each core that were in a split host at the previous output (hprev bit 29),
         * summed over the core's copies through the rank minid % NTask */
        int64_t * nps = calloc(nc2 + 1, sizeof(int64_t));
        if(P->split_hyst > 0 && p->hprev && S->have_prev) {
            for(i = 0; i < p->np; i ++) {
                uint32_t k0 = p->hprev[i];
                if(head2[i] >= 0 && k0 != 0 && ((k0 >> 29) & 1) && S->valid[k0 >> 30]
                   && S->snapof[k0 >> 30] == S->prev_snap) nps[head2[i]] ++;
            }
            IdRec * s = malloc(sizeof(IdRec) * (nc2 + 1));
            int * dest = malloc(sizeof(int) * (nc2 + 1));
            for(i = 0; i < nc2; i ++) {
                s[i].minid = cset->minid[i]; s[i].g = nps[i]; s[i].src = ThisTask; s[i].idx = (int32_t) i;
                dest[i] = (int) (cset->minid[i] % (uint64_t) NTask);
            }
            size_t nr;
            IdRec * r = exchange(s, dest, nc2, sizeof(IdRec), &nr, comm);
            free(s); free(dest);
            qsort(r, nr, sizeof(IdRec), cmp_idrec);
            size_t a = 0;
            while(a < nr) {
                size_t b = a, c;
                int64_t t = 0;
                while(b < nr && r[b].minid == r[a].minid) t += r[b ++].g;
                for(c = a; c < b; c ++) r[c].g = t;
                a = b;
            }
            dest = malloc(sizeof(int) * (nr + 1));
            for(a = 0; a < nr; a ++) dest[a] = r[a].src;
            size_t nb;
            IdRec * back = exchange(r, dest, nr, sizeof(IdRec), &nb, comm);
            free(r); free(dest);
            for(a = 0; a < nb; a ++) nps[back[a].idx] = back[a].g;
            free(back);
        }
        /* split_vel: 3D velocity dispersion of each core about its mean velocity (cset->v, global), from the
         * partial sums of the local copies */
        double * cs2 = calloc(nc2 + 1, sizeof(double));
        if(P->split_vel || P->dump_cores) {
            for(i = 0; i < p->np; i ++) {
                ptrdiff_t c = head2[i];
                if(c < 0) continue;
                int d;
                for(d = 0; d < 3; d ++) { double dv = (double) p->v[i][d] - cset->v[c][d]; cs2[c] += dv * dv; }
            }
            DRec * s = malloc(sizeof(DRec) * (nc2 + 1));
            int * dest = malloc(sizeof(int) * (nc2 + 1));
            for(i = 0; i < nc2; i ++) {
                s[i].minid = cset->minid[i]; s[i].s = cs2[i]; s[i].src = ThisTask; s[i].idx = (int32_t) i;
                dest[i] = (int) (cset->minid[i] % (uint64_t) NTask);
            }
            size_t nr;
            DRec * r = exchange(s, dest, nc2, sizeof(DRec), &nr, comm);
            free(s); free(dest);
            qsort(r, nr, sizeof(DRec), cmp_drec);
            size_t a = 0;
            while(a < nr) {
                size_t b = a, c;
                double t = 0;
                while(b < nr && r[b].minid == r[a].minid) t += r[b ++].s;
                for(c = a; c < b; c ++) r[c].s = t;
                a = b;
            }
            dest = malloc(sizeof(int) * (nr + 1));
            for(a = 0; a < nr; a ++) dest[a] = r[a].src;
            size_t nb;
            DRec * back = exchange(r, dest, nr, sizeof(DRec), &nb, comm);
            free(r); free(dest);
            for(a = 0; a < nb; a ++) cs2[back[a].idx] = back[a].s / (cset->length[back[a].idx] > 0 ? cset->length[back[a].idx] : 1);
            free(back);
        }
        SLAP(2);
        /* parent (b = 0.2 group, global index) of each local core copy, from one of its local particles */
        int64_t * par = malloc(sizeof(int64_t) * (nc2 + 1));
        for(i = 0; i < nc2; i ++) par[i] = -1;
        for(i = 0; i < p->np; i ++)
            if(head2[i] >= 0 && par[head2[i]] < 0 && head[i] >= 0) par[head2[i]] = hg[head[i]];
        size_t ncr = 0;
        for(i = 0; i < nc2; i ++) if(cset->mask[i] && par[i] >= 0) ncr ++;
        CoreRec * cs = malloc(sizeof(CoreRec) * (ncr + 1));
        int * dest = malloc(sizeof(int) * (ncr + 1));
        ncr = 0;
        for(i = 0; i < nc2; i ++) {
            if(!cset->mask[i] || par[i] < 0) continue;
            CoreRec * c = &cs[ncr];
            c->minid = cset->minid[i]; c->parent = par[i]; c->n = cset->length[i];
            c->prev = 2 * nps[i] > c->n;
            c->frag = cset->frag[i];
            int d;
            for(d = 0; d < 3; d ++) { c->x[d] = wrap(cset->x[i][d], L); c->v[d] = cset->v[i][d]; }
            c->s2 = cs2[i];
            dest[ncr ++] = owner_of(par[i], offs, NTask);
        }
        size_t nrc;
        CoreRec * rc = exchange(cs, dest, ncr, sizeof(CoreRec), &nrc, comm);
        free(cs); free(dest);
        /* sort by parent, then size (descending), then minid */
        qsort(rc, nrc, sizeof(CoreRec), cmp_core);
        SLAP(3);
        /* split_so: the main's SO radius, for the groups with another core of >= nmin */
        double * rso = calloc(nrc + 1, sizeof(double));
        if(P->split_so > 0)
            split_so_radii(P, rc, nrc, H, myoff, offs, p, head, hg, halos->length, nh,
                           rvf * cbrt(3 * mp / (4 * M_PI * rho200)), rso, comm);
        SLAP(4);
        uint8_t * acc = calloc(nrc + 1, 1);
        uint8_t * vrt = calloc(nrc + 1, 1);   /* rejected cores of >= nmin particles: tracked (not written) */
        double * rad = calloc(nrc + 1, sizeof(double));   /* radius of the main core and of each split host */
        /* dump_cores: d / r of the kept core that rejected a core (-1 none), whether that was a split host, and
         * the group's N outside the other cores (main core only) */
        double * ru = P->dump_cores ? malloc(sizeof(double) * (nrc + 1)) : NULL;
        int8_t * rj = P->dump_cores ? calloc(nrc + 1, 1) : NULL;
        int64_t * rnm = P->dump_cores ? calloc(nrc + 1, sizeof(int64_t)) : NULL;
        double * rak = P->dump_cores ? calloc(nrc + 1, sizeof(double)) : NULL;   /* acceptance radius of a main */
        int64_t nsec = 0;
        {
            size_t a = 0;
            double (*kc)[4] = malloc(sizeof(double) * 4 * (nrc + 1));   /* kept centres and radii of one group */
            while(a < nrc) {
                size_t b = a;
                int64_t nother = 0;
                while(b < nrc && rc[b].parent == rc[a].parent) { if(b > a && rc[b].n >= P->nmin) nother += rc[b].n; b ++; }
                OTFHalo * hp = &H[rc[a].parent - myoff];
                int64_t nmain = hp->length - nother;
                if(nmain < rc[a].n) nmain = rc[a].n;
                int nk = 0;
                memcpy(kc[0], rc[a].x, sizeof(double) * 3);
                kc[0][3] = rfac * cbrt(3 * nmain * mp / (4 * M_PI * rho200));
                rad[a] = kc[0][3];
                if(P->split_so > 0) {   /* acceptance only: rad[a] keeps the group-based radius */
                    if(rso[a] > 0) kc[0][3] = P->split_so * rso[a];
                } else if(P->split_racc > 0) {
                    double r1 = P->split_racc * rfac * cbrt(3 * rc[a].n * mp / (4 * M_PI * rho200));
                    if(r1 < kc[0][3]) kc[0][3] = r1;
                }
                if(ru) { size_t q; for(q = a; q < b; q ++) ru[q] = -1; rnm[a] = nmain; rak[a] = kc[0][3]; }
                nk = 1;
                size_t c;
                for(c = a + 1; c < b; c ++) {
                    if(rc[c].n < P->nmin) continue;
                    int ok = 1, j;
                    double f = rc[c].prev ? P->split_hyst : 1.0;
                    for(j = 0; j < nk && ok; j ++) {
                        double d2 = 0;
                        int d;
                        for(d = 0; d < 3; d ++) { double dd = periodic(rc[c].x[d] - kc[j][d], L); d2 += dd * dd; }
                        if(d2 < f * f * kc[j][3] * kc[j][3]) {
                            ok = 0;
                            if(ru) { ru[c] = sqrt(d2) / kc[j][3]; rj[c] = j > 0; }
                        }
                    }
                    if(!ok) { vrt[c] = P->track_cores != 0; continue; }
                    acc[c] = 1;
                    nsec ++;
                    memcpy(kc[nk], rc[c].x, sizeof(double) * 3);
                    kc[nk][3] = rfac * cbrt(3 * rc[c].n * mp / (4 * M_PI * rho200));
                    rad[c] = kc[nk][3];
                    nk ++;
                }
                a = b;
            }
            free(kc);
        }
        free(rso);
        SLAP(5);
        if(P->dump_cores) {   /* debug table, one file per rank */
            char path[4096];
            snprintf(path, sizeof path, "%s/cores_%d.%d.txt", P->prefix, snap, ThisTask);
            FILE * fp = fopen(path, "w");
            if(!fp) fastpm_raise(-1, "halo_otf: cannot write %s\n", path);
            fprintf(fp, "# a %.6f; split cores of >= %d particles (pkdgrav3 frame, Mpc/h; km/s): x y z vx vy vz sigma3d n "
                        "group_n parent status(0 main, 1 split host, 2 rejected, 3 below nmin) u_rej(d/r of the rejecting core) "
                        "rej_by_split r_acc(Mpc/h; main: the acceptance radius used; others: from n) nmain(main) minid "
                        "frag(1: a fragment of a core cut at split_ll2)\n", aout, P->nmin);
            size_t a = 0;
            while(a < nrc) {
                size_t b = a, c;
                while(b < nrc && rc[b].parent == rc[a].parent) b ++;
                int64_t glen = H[rc[a].parent - myoff].length;
                for(c = a; c < b; c ++) {
                    int st = c == a ? 0 : acc[c] ? 1 : rc[c].n < P->nmin ? 3 : 2;
                    fprintf(fp, "%.5f %.5f %.5f %.2f %.2f %.2f %.2f %ld %ld %ld %d %.4f %d %.5f %ld %lu %d\n",
                            wrap(rc[c].x[0] + shift, L), wrap(rc[c].x[1] + shift, L), wrap(rc[c].x[2] + shift, L),
                            rc[c].v[0], rc[c].v[1], rc[c].v[2], sqrt(rc[c].s2 > 0 ? rc[c].s2 : 0),
                            (long) rc[c].n, (long) glen, (long) rc[c].parent, st, ru[c], (int) rj[c],
                            st == 0 ? rak[c] : rfac * cbrt(3 * rc[c].n * mp / (4 * M_PI * rho200)),
                            (long) (c == a ? rnm[a] : 0), (unsigned long) rc[c].minid, (int) rc[c].frag);
                }
                a = b;
            }
            fclose(fp);
            free(ru); free(rj); free(rnm); free(rak);
        }
        SLAP(6);
        /* new numbering: each rank's groups, then its split hosts */
        {   /* tracked cores: numbered per rank in rc order */
            size_t a;
            for(a = 0; a < nrc; a ++) nvown += vrt[a];
            int64_t vmy = 0, vtot = 0;
            MPI_Exscan(&nvown, &vmy, 1, MPI_INT64_T, MPI_SUM, comm);
            if(ThisTask == 0) vmy = 0;
            MPI_Allreduce(&nvown, &vtot, 1, MPI_INT64_T, MPI_SUM, comm);
            if(vtot >= (1LL << 28) - 1) fastpm_raise(-1, "halo_otf: %ld tracked cores exceed 28 bits\n", (long) vtot);
            voffsN = malloc(sizeof(int64_t) * (NTask + 1));
            MPI_Allgather(&vmy, 1, MPI_INT64_T, voffsN, 1, MPI_INT64_T, comm);
            voffsN[NTask] = vtot;
        }
        int64_t nown2 = nown + nsec, myoff2 = 0, ntot2 = 0;
        MPI_Exscan(&nown2, &myoff2, 1, MPI_INT64_T, MPI_SUM, comm);
        if(ThisTask == 0) myoff2 = 0;
        MPI_Allreduce(&nown2, &ntot2, 1, MPI_INT64_T, MPI_SUM, comm);
        int64_t * offs2 = malloc(sizeof(int64_t) * (NTask + 1));
        MPI_Allgather(&myoff2, 1, MPI_INT64_T, offs2, 1, MPI_INT64_T, comm);
        offs2[NTask] = ntot2;
#define REMAP(g) ((g) < 0 ? (int64_t) -1 : (g) - offs[owner_of((g), offs, NTask)] + offs2[owner_of((g), offs, NTask)])
        OTFHalo * H2 = calloc(nown2 + 1, sizeof(OTFHalo));
        memcpy(H2, H, sizeof(OTFHalo) * nown);
        for(k = 0; k < nown; k ++) H2[k].g = myoff2 + k;
        /* the split hosts' new indices, sent to every copy of their core (through the rank minid % NTask) */
        size_t nacc = 0;
        {
            size_t a;
            int64_t j = nown;
            for(a = 0; a < nrc; a ++) {
                if(!acc[a]) continue;
                OTFHalo * h = &H2[j];
                h->g = myoff2 + j;
                h->length = rc[a].n;
                memcpy(h->xcm, rc[a].x, sizeof h->xcm); memcpy(h->cen, rc[a].x, sizeof h->cen);
                memcpy(h->vfof, rc[a].v, sizeof h->vfof);
                h->phimin = DBL_MAX; h->prog = -1; h->flags = 1 << 9;
                H2[rc[a].parent - myoff].length -= rc[a].n;
                j ++;
                nacc ++;
            }
        }
        /* kept cores of the groups that split (main core first, newid -1), in parent order, for the outskirts */
        typedef struct { int64_t parent, newid; double x[3], r, v[3], s2, m; } KRec;
        KRec * kl = malloc(sizeof(KRec) * (nrc + 1));
        size_t nkl = 0;
        {
            size_t a = 0;
            int64_t j = nown;
            while(a < nrc) {
                size_t b = a, c;
                int any = 0;
                while(b < nrc && rc[b].parent == rc[a].parent) any |= acc[b ++];
                int64_t jc = j;   /* index of each accepted core, in the order of the minid exchange below */
                for(c = a; c < b; c ++) {
                    if(c > a && !acc[c]) continue;
                    if(!any) continue;
                    KRec * e = &kl[nkl ++];
                    e->parent = rc[c].parent; e->newid = c == a ? -1 : myoff2 + jc ++;
                    memcpy(e->x, rc[c].x, sizeof e->x); e->r = rad[c];
                    memcpy(e->v, rc[c].v, sizeof e->v); e->s2 = rc[c].s2; e->m = rc[c].n * mp;
                    /* split_rsym: the main core in units of the radius of its own core particles, as a split
                     * host (rad[a], from the group's particles outside the other cores, still decides the split) */
                    if(c == a && P->split_rsym) e->r = rfac * cbrt(3 * rc[a].n * mp / (4 * M_PI * rho200));
                }
                for(c = a; c < b; c ++) if(acc[c]) j ++;
                a = b;
            }
        }
        free(rad);
        IdRec * s = malloc(sizeof(IdRec) * (nacc + nvown + nc2 + 1));
        dest = malloc(sizeof(int) * (nacc + nvown + nc2 + 1));
        size_t ns = 0;
        {
            size_t a;
            int64_t j = nown;
            for(a = 0; a < nrc; a ++) {
                if(!acc[a]) continue;
                s[ns].minid = rc[a].minid; s[ns].g = myoff2 + j ++; s[ns].src = -1; s[ns].idx = -1;
                dest[ns] = (int) (rc[a].minid % (uint64_t) NTask); ns ++;
            }
            /* tracked cores: global index with bit 62 set */
            int64_t v = voffsN[ThisTask];
            for(a = 0; a < nrc; a ++) {
                if(!vrt[a]) continue;
                s[ns].minid = rc[a].minid; s[ns].g = (v ++) | (1LL << 62); s[ns].src = -1; s[ns].idx = -1;
                dest[ns] = (int) (rc[a].minid % (uint64_t) NTask); ns ++;
            }
        }
        for(i = 0; i < nc2; i ++) {
            s[ns].minid = cset->minid[i]; s[ns].g = -1; s[ns].src = ThisTask; s[ns].idx = (int32_t) i;
            dest[ns] = (int) (cset->minid[i] % (uint64_t) NTask); ns ++;
        }
        free(rc); free(acc); free(vrt);
        size_t nr;
        IdRec * r = exchange(s, dest, ns, sizeof(IdRec), &nr, comm);
        free(s); free(dest);
        qsort(r, nr, sizeof(IdRec), cmp_idrec);
        size_t a = 0, nback = 0;
        while(a < nr) {
            size_t b = a;
            int64_t g = -1;
            while(b < nr && r[b].minid == r[a].minid) { if(r[b].src < 0) g = r[b].g; b ++; }
            size_t c;
            for(c = a; c < b; c ++) { r[c].g = g; if(r[c].src >= 0) r[nback ++] = r[c]; }
            a = b;
        }
        dest = malloc(sizeof(int) * (nback + 1));
        for(a = 0; a < nback; a ++) dest[a] = r[a].src;
        size_t nb;
        IdRec * back = exchange(r, dest, nback, sizeof(IdRec), &nb, comm);
        free(r); free(dest);
        int64_t * cg = malloc(sizeof(int64_t) * (nc2 + 1));
        for(i = 0; i < nc2; i ++) cg[i] = -1;
        int64_t * cvg = malloc(sizeof(int64_t) * (nc2 + 1));
        for(i = 0; i < nc2; i ++) cvg[i] = -1;
        for(a = 0; a < nb; a ++) {
            int64_t g = back[a].g;
            if(g >= 0 && ((g >> 62) & 1)) cvg[back[a].idx] = g & ((1LL << 62) - 1);
            else cg[back[a].idx] = g;
        }
        free(back);
        SLAP(7);
        /* local particles in tracked cores (their hprev is set to the core after the centre step) */
        for(i = 0; i < p->np; i ++) if(head2[i] >= 0 && cvg[head2[i]] >= 0) nvp ++;
        vpi = malloc(sizeof(ptrdiff_t) * (nvp + 1));
        vgid = malloc(sizeof(int64_t) * (nvp + 1));
        nvp = 0;
        for(i = 0; i < p->np; i ++)
            if(head2[i] >= 0 && cvg[head2[i]] >= 0) { vpi[nvp] = i; vgid[nvp ++] = cvg[head2[i]]; }
        free(cvg);
        SLAP(8);
        /* outskirts: every local copy of a group that split asks its owner for the kept cores; a member particle
         * not in a core goes to the split host whose sphere (radius as above, times split_rout) contains it, the
         * nearest in units of the radius, unless the main core is nearer in the same units. A host then holds its
         * bound outskirts, not only its b = split_ll core, so its membership (and its merger links) does not follow
         * the core's noise. The radius is that of the core's own particles, about 0.7-0.8 of the host's Rvir. The
         * main core's is that of the group's particles outside the other cores (about 1.05-1.1 of its Rvir), or
         * with split_rsym that of its own core particles, so that both sides are measured in comparable units.
         * split_vel: the nearest kept core in phase space, d^2/r^2 + |v - v_core|^2/sigma_core^2 (Rockstar's metric,
         * sigma_core the core particles' 3D dispersion); a split host still needs d^2/r^2 < split_rout^2.
         * split_bound: first, a particle within split_rout of split hosts and bound to one of their cores (point mass
         * of the core particles, physical velocity with the Hubble flow, distance softened to the split linking
         * length) goes to the nearest such host in units of the radius: subhalo first. */
        typedef struct { int64_t g; int32_t src, idx; } KQ;
        typedef struct { int64_t newid; double x[3], r, v[3], s2, m; int32_t idx; } KA;
        KA * ka = NULL;
        size_t nka = 0;
        {
            size_t nq = 0;
            for(i = 0; i < nh; i ++) if(hg[i] >= 0 && halos->length[i] >= 2 * P->nmin) nq ++;
            KQ * q = malloc(sizeof(KQ) * (nq + 1));
            dest = malloc(sizeof(int) * (nq + 1));
            nq = 0;
            for(i = 0; i < nh; i ++) {
                if(!(hg[i] >= 0 && halos->length[i] >= 2 * P->nmin)) continue;
                q[nq].g = hg[i]; q[nq].src = ThisTask; q[nq].idx = (int32_t) i;
                dest[nq ++] = owner_of(hg[i], offs, NTask);
            }
            size_t nqr;
            KQ * qr = exchange(q, dest, nq, sizeof(KQ), &nqr, comm);
            free(q); free(dest);
            size_t cap = 16, na = 0;
            KA * ans = malloc(sizeof(KA) * cap);
            int * dd = malloc(sizeof(int) * cap);
            for(a = 0; a < nqr; a ++) {
                size_t lo = 0, hi = nkl;   /* first entry with parent >= g */
                while(lo < hi) { size_t mid = (lo + hi) / 2; if(kl[mid].parent < qr[a].g) lo = mid + 1; else hi = mid; }
                for(; lo < nkl && kl[lo].parent == qr[a].g; lo ++) {
                    if(na == cap) { cap *= 2; ans = realloc(ans, sizeof(KA) * cap); dd = realloc(dd, sizeof(int) * cap); }
                    ans[na].newid = kl[lo].newid; memcpy(ans[na].x, kl[lo].x, sizeof ans[na].x);
                    ans[na].r = kl[lo].r; ans[na].idx = qr[a].idx;
                    memcpy(ans[na].v, kl[lo].v, sizeof ans[na].v); ans[na].s2 = kl[lo].s2; ans[na].m = kl[lo].m;
                    dd[na ++] = qr[a].src;
                }
            }
            free(qr);
            ka = exchange(ans, dd, na, sizeof(KA), &nka, comm);
            free(ans); free(dd);
        }
        free(kl);
        SLAP(9);
        /* per local copy, its range of kept cores in ka */
        int64_t * kstart = calloc(nh + 2, sizeof(int64_t));
        for(a = 0; a < nka; a ++) kstart[ka[a].idx + 1] ++;
        for(i = 0; i < nh; i ++) kstart[i + 1] += kstart[i];
        {
            KA * tmp = malloc(sizeof(KA) * (nka + 1));
            int64_t * fill = malloc(sizeof(int64_t) * (nh + 1));
            memcpy(fill, kstart, sizeof(int64_t) * nh);
            for(a = 0; a < nka; a ++) tmp[fill[ka[a].idx] ++] = ka[a];
            free(fill); free(ka); ka = tmp;
        }
        /* local slots: the FOF copies (remapped), one slot per core copy that became a host, one per kept core of
         * each local copy (outskirts) */
        int64_t * hg2 = malloc(sizeof(int64_t) * (nh + nc2 + nka + 1));
        for(i = 0; i < nh; i ++) hg2[i] = REMAP(hg[i]);
        for(i = 0; i < nc2; i ++) hg2[nh + i] = cg[i];
        for(a = 0; a < nka; a ++) hg2[nh + nc2 + a] = ka[a].newid;
        int64_t * kcnt = calloc(nka + 1, sizeof(int64_t));
        double rout2 = P->split_rout * P->split_rout;   /* 1 unless split_rout is set: as before */
        /* split_bound: Hubble rate (km/s per Mpc/h comoving separation, times a for physical) and softening */
        double Ha = 100 * sqrt(P->Om / (aout * aout * aout) + 1 - P->Om) * aout;
        double eps2 = (P->split_ll * L / P->nc) * (P->split_ll * L / P->nc);
        /* with FOF threads (halo_otf_fof_threads / _cores) this loop runs on threads too, as many as the rank's share
         * of the node by its work (particles times the kept cores of their groups); each particle is decided alone,
         * so the result does not depend on the threads */
        int nth_out = 1;
        if(fof.nthreads != 0) {
            double wl = 0;
            for(i = 0; i < p->np; i ++) if(head[i] >= 0) wl += (double) (kstart[head[i] + 1] - kstart[head[i]]);
            nth_out = fastpm_fof_thread_count(fof.nthreads, wl, comm);
            if(nth_out < 1) nth_out = 1;
        }
        SLAP(10);
        /* grids of the groups with many kept cores (not with split_vel, whose metric needs every core) */
        CoreGrid ** grid = calloc(nh + 1, sizeof(CoreGrid *));
        if(!P->split_vel) {
            ptrdiff_t gi;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth_out) if(nth_out > 1)
            for(gi = 0; gi < nh; gi ++) {
                int64_t K = kstart[gi + 1] - kstart[gi];
                if(K < OTF_KGRID) continue;
                double (*cx)[3] = malloc(sizeof(double) * 3 * K);
                double * rad = malloc(sizeof(double) * K);
                int64_t u;
                for(u = 0; u < K; u ++) { memcpy(cx[u], ka[kstart[gi] + u].x, sizeof cx[u]); rad[u] = ka[kstart[gi] + u].r; }
                grid[gi] = coregrid_build((const double (*)[3]) cx, rad, K, P->split_rout, L);
                free(cx); free(rad);
            }
        }
#pragma omp parallel for schedule(dynamic, 256) num_threads(nth_out) if(nth_out > 1)
        for(i = 0; i < p->np; i ++) {
            if(head2[i] >= 0 && cg[head2[i]] >= 0) { head[i] = nh + head2[i]; continue; }
            ptrdiff_t h0 = head[i];
            if(h0 < 0 || kstart[h0 + 1] == kstart[h0]) continue;
            double best = DBL_MAX, bpos = DBL_MAX;   /* best metric; its position part, d^2 / r^2 */
            double bbound = DBL_MAX;                 /* split_bound: d^2 / r^2 of the nearest split host binding it */
            int64_t bt = -1, bb = -1, t;
            const int64_t * cand = NULL;            /* with a grid: the group's cores listed in this particle's cell */
            int64_t nt = kstart[h0 + 1] - kstart[h0], e;
            if(grid[h0]) {
                double xi[3] = {p->x[i][0], p->x[i][1], p->x[i][2]};
                nt = coregrid_cell(grid[h0], xi, L, &cand);
            }
            for(e = 0; e < nt; e ++) {
                t = kstart[h0] + (cand ? cand[e] : e);
                double d2 = 0, dxv[3];
                int d;
                for(d = 0; d < 3; d ++) { double dx = periodic((double) p->x[i][d] - ka[t].x[d], L); dxv[d] = dx; d2 += dx * dx; }
                double u = d2 / (ka[t].r * ka[t].r), up = u;
                if(P->split_bound && ka[t].newid >= 0 && up < rout2 && up < bbound) {
                    double dv2 = 0;   /* physical relative velocity: peculiar + Hubble flow */
                    for(d = 0; d < 3; d ++) { double dv = (double) p->v[i][d] - ka[t].v[d] + Ha * dxv[d]; dv2 += dv * dv; }
                    if(0.5 * dv2 * aout * sqrt(d2 > eps2 ? d2 : eps2) < G_NEWTON * ka[t].m) { bbound = up; bb = t; }
                }
                if(P->split_vel && ka[t].s2 > 0) {   /* Rockstar's phase-space metric */
                    double dv2 = 0;
                    for(d = 0; d < 3; d ++) { double dv = (double) p->v[i][d] - ka[t].v[d]; dv2 += dv * dv; }
                    u += dv2 / ka[t].s2;
                }
                if(u < best) { best = u; bpos = up; bt = t; }
            }
            if(bb >= 0) {
                head[i] = nh + nc2 + bb;
#pragma omp atomic
                kcnt[bb] ++;
            } else if(bt >= 0 && ka[bt].newid >= 0 && bpos < rout2) {
                head[i] = nh + nc2 + bt;
#pragma omp atomic
                kcnt[bt] ++;
            }
        }
        for(i = 0; i < nh; i ++) coregrid_free(grid[i]);
        free(grid);
        SLAP(11);
        /* move the outskirts' counts from the parents to the split hosts (same owner) */
        {
            typedef struct { int64_t newid, parent, n; } KN;
            size_t nn = 0;
            for(a = 0; a < nka; a ++) if(kcnt[a] > 0) nn ++;
            KN * kn = malloc(sizeof(KN) * (nn + 1));
            dest = malloc(sizeof(int) * (nn + 1));
            nn = 0;
            for(a = 0; a < nka; a ++) {
                if(kcnt[a] == 0) continue;
                kn[nn].newid = ka[a].newid; kn[nn].parent = hg2[ka[a].idx]; kn[nn].n = kcnt[a];
                dest[nn ++] = owner_of(ka[a].newid, offs2, NTask);
            }
            size_t nkr;
            KN * kr = exchange(kn, dest, nn, sizeof(KN), &nkr, comm);
            free(kn); free(dest);
            for(a = 0; a < nkr; a ++) {
                H2[kr[a].newid - myoff2].length += kr[a].n;
                H2[kr[a].parent - myoff2].length -= kr[a].n;
            }
            free(kr);
        }
        free(kcnt); free(kstart); free(ka);
#undef REMAP
        free(cg); free(par); free(nps); free(cs2);
        fastpm_memory_free(p->mem, head2);
        fastpm_store_destroy(cores);
        coreset_free(cset);
        free(hg); hg = hg2;
        nh_fof = nh;
        nh += nc2 + nka;
        free(H); H = H2;
        free(offs); offs = offs2;
        nown = nown2; myoff = myoff2; ntot = ntot2;
        int64_t nsec_all = nsec;
        MPI_Allreduce(MPI_IN_PLACE, &nsec_all, 1, MPI_INT64_T, MPI_SUM, comm);
        fastpm_info("halo_otf: %ld FOF groups split off %ld hosts (cores at b = %g, %ld in all); split %.2f s\n",
                    (long) (ntot - nsec_all), (long) nsec_all, P->split_ll, (long) ntot, MPI_Wtime() - tsplit);
        SLAP(12);
#undef SLAP
        {
            static const char * nm[13] = {"fof", "frag", "hyst+vel", "cores", "so", "accept", "dump", "number",
                                          "tracked", "query", "kstart", "outskirts", "counts"};
            double mx[13], sm[13];
            MPI_Allreduce(tsp, mx, 13, MPI_DOUBLE, MPI_MAX, comm);
            MPI_Allreduce(tsp, sm, 13, MPI_DOUBLE, MPI_SUM, comm);
            char buf[1024];
            int o = 0, q;
            for(q = 0; q < 13; q ++)
                o += snprintf(buf + o, sizeof buf - o, " %s %.2f/%.2f", nm[q], mx[q], sm[q] / NTask);
            fastpm_info("halo_otf split timers (s, max/mean over ranks):%s\n", buf);
        }
    }
    LAP(0);
    otf_mem(comm, snap, "split");

    /* ---------------- 2. merger links
     * Pairs (key of the particle's last halo, new halo) are counted and reduced at the owner of the old halo. An
     * old halo of the previous output, or an older one (up to OTF_NGAP outputs back) that has no descendant yet
     * (its particles were in no halo in between: below nmin, or briefly bridged), takes as descendant the new
     * halo receiving most of its particles. The new halo's main progenitor is the old halo giving it most
     * particles among those choosing it. */
    if(ntot >= (1LL << 28) - 1) {
        fastpm_raise(-1, "halo_otf: %ld halos do not fit the 28-bit index of hprev\n", (long) ntot);
    }
    typedef struct { int64_t prev, desc, n, main; } LinkRow;
    LinkRow * links = NULL;
    size_t nlinks = 0;
#define KEY_SLOT(k) ((int) ((k) >> 30))
#define KEY_IDX(k) ((int64_t) ((k) & 0x0fffffffu) - 1)
#define KEY_VIRT(k) ((int) (((k) >> 28) & 1))
#define VFLAG (1u << 31)   /* new-halo field of a pair: a tracked core of this output */
    int64_t * vancN = NULL;   /* tracked cores of this output (owned): last real halo they descend from */
    if(nvown > 0 || voffsN) { vancN = malloc(sizeof(int64_t) * (nvown + 1)); for(k = 0; k < nvown; k ++) vancN[k] = -1; }
    int ngap = P->ngap < 1 ? 1 : P->ngap > OTF_NGAP ? OTF_NGAP : P->ngap;
#define KEY_OK(k) ((k) != 0 && S->valid[KEY_SLOT(k)] && (!KEY_VIRT(k) || S->voffs[KEY_SLOT(k)]) \
                   && snap - S->snapof[KEY_SLOT(k)] >= 1 \
                   && snap - S->snapof[KEY_SLOT(k)] <= ngap)
    int64_t * newmstart = NULL;
    OTFMerged * newmlist = NULL;
    if(p->hprev && S->have_prev) {
        size_t npair = 0;
        for(i = 0; i < p->np; i ++) if(head[i] >= 0 && KEY_OK(p->hprev[i])) npair ++;
        size_t t;
        for(t = 0; t < nvp; t ++) if(KEY_OK(p->hprev[vpi[t]])) npair ++;
        uint64_t * key = malloc(sizeof(uint64_t) * (npair + 1));
        npair = 0;
        for(i = 0; i < p->np; i ++)
            if(head[i] >= 0 && KEY_OK(p->hprev[i]))
                key[npair ++] = ((uint64_t) p->hprev[i] << 32) | (uint64_t) hg[head[i]];
        /* particles in tracked cores also count towards the core */
        for(t = 0; t < nvp; t ++)
            if(KEY_OK(p->hprev[vpi[t]]))
                key[npair ++] = ((uint64_t) p->hprev[vpi[t]] << 32) | (uint64_t) (VFLAG | (uint32_t) vgid[t]);
        otf_radix_u64(key, npair);   /* qsort's order (cmp_u64), 8 times faster */
        Pair * pr = malloc(sizeof(Pair) * (npair + 1));
        size_t nu = 0, a = 0;
        while(a < npair) {
            size_t b = a;
            while(b < npair && key[b] == key[a]) b ++;
            pr[nu].key = key[a]; pr[nu].n = b - a; nu ++;
            a = b;
        }
        free(key);
        int * dest = malloc(sizeof(int) * (nu + 1));
        for(a = 0; a < nu; a ++) {
            uint32_t k0 = (uint32_t) (pr[a].key >> 32);
            dest[a] = owner_of(KEY_IDX(k0), KEY_VIRT(k0) ? S->voffs[KEY_SLOT(k0)] : S->offs[KEY_SLOT(k0)], NTask);
        }
        size_t nr;
        Pair * r = exchange(pr, dest, nu, sizeof(Pair), &nr, comm);
        free(pr); free(dest);
        qsort(r, nr, sizeof(Pair), cmp_pair);
        /* merge duplicates */
        size_t m = 0;
        for(a = 0; a < nr; a ++) {
            if(m > 0 && r[m - 1].key == r[a].key) r[m - 1].n += r[a].n;
            else r[m ++] = r[a];
        }
        nr = m;
        links = malloc(sizeof(LinkRow) * (nr + 1));
        typedef struct { int64_t g, prev, n, isdesc; double x[3], v[3], m, r, a; } ProgRec;
        ProgRec * pg = malloc(sizeof(ProgRec) * (nr + 1));
        dest = malloc(sizeof(int) * (nr + 1));
        size_t npg = 0;
        /* tracked cores: VR = a re-emerging host's candidate progenitor (the core's ancestor), sent to the new
         * halo receiving most of an old core; VA = ancestor offered to a new core by its largest donor; VP = a
         * real old halo's largest new core, held until it is known whether the old halo merged */
        typedef struct { int64_t g, anc, n; } VRec;
        typedef struct { int64_t sl, loc, prevID, w, n; } VPend;
        size_t nvr = 0, nva = 0, nvpd = 0;
        VRec * vr = malloc(sizeof(VRec) * (nr + 1)), * va = malloc(sizeof(VRec) * (nr + 1));
        int * vrd = malloc(sizeof(int) * (nr + 1)), * vad = malloc(sizeof(int) * (nr + 1));
        VPend * vpd = malloc(sizeof(VPend) * (nr + 1));
        a = 0;
        while(a < nr) {
            size_t b = a, best = a, bestv = a, c;
            int64_t nbest = -1, nbestv = -1;
            while(b < nr && (r[b].key >> 32) == (r[a].key >> 32)) {
                int isv = (r[b].key & VFLAG) != 0;
                if(!isv && r[b].n > nbest) { nbest = r[b].n; best = b; }
                if(isv && r[b].n > nbestv) { nbestv = r[b].n; bestv = b; }
                b ++;
            }
            uint32_t k0 = (uint32_t) (r[a].key >> 32);
            int sl = KEY_SLOT(k0);
            int64_t prev = KEY_IDX(k0);
            int age = snap - S->snapof[sl];
            int64_t prevID = ((int64_t) S->snapof[sl] << 32) | prev;
            if(KEY_VIRT(k0)) {
                /* an old tracked core: its ancestor goes to the new halo and to the new core receiving most of it */
                int64_t loc = prev - S->voffs[sl][ThisTask];
                int64_t anc = (loc >= 0 && loc < S->vnown[sl] && S->vanc[sl]) ? S->vanc[sl][loc] : -1;
                if(nbest >= 0 && anc >= 0) {
                    int64_t g = (int64_t) (r[best].key & 0xffffffffu);
                    vr[nvr].g = g; vr[nvr].anc = anc; vr[nvr].n = nbest; vrd[nvr ++] = owner_of(g, offs, NTask);
                }
                if(nbestv >= 0 && voffsN) {
                    int64_t w = (int64_t) (r[bestv].key & 0x7fffffffu);
                    va[nva].g = w; va[nva].anc = anc; va[nva].n = nbestv; vad[nva ++] = owner_of(w, voffsN, NTask);
                }
                a = b;
                continue;
            }
            int64_t loc = prev - S->offs[sl][ThisTask];
            int eligible = nbest >= 0 && loc >= 0 && loc < S->nown[sl] && !(age > 1 && S->hasdesc[sl][loc]);
            if(eligible) S->hasdesc[sl][loc] = 1;
            if(nbestv >= 0 && voffsN && loc >= 0 && loc < S->nown[sl]) {
                VPend * e = &vpd[nvpd ++];
                e->sl = sl; e->loc = loc; e->prevID = prevID; e->w = (int64_t) (r[bestv].key & 0x7fffffffu); e->n = nbestv;
            }
            for(c = a; c < b; c ++) {
                if(r[c].key & VFLAG) continue;
                int64_t g = (int64_t) (r[c].key & 0xffffffffu);
                /* rows of an old halo that already has a descendant (its leftover particles) are not written */
                if(age > 1 && !eligible) continue;
                links[nlinks].prev = prevID;
                links[nlinks].desc = ((int64_t) snap << 32) | g;
                links[nlinks].n = r[c].n;
                links[nlinks].main = eligible && c == best;
                nlinks ++;
                pg[npg].g = g; pg[npg].prev = prevID; pg[npg].n = r[c].n; pg[npg].isdesc = eligible && c == best;
                if(loc >= 0 && loc < S->nown[sl] && S->lite[sl]) {
                    const OTFLite * o = &S->lite[sl][loc];
                    memcpy(pg[npg].x, o->x, sizeof o->x); memcpy(pg[npg].v, o->v, sizeof o->v);
                    pg[npg].m = o->m; pg[npg].r = o->r;
                } else {
                    memset(pg[npg].x, 0, sizeof pg[npg].x); memset(pg[npg].v, 0, sizeof pg[npg].v);
                    pg[npg].m = 0; pg[npg].r = 0;
                }
                pg[npg].a = S->aof[sl];
                dest[npg ++] = owner_of(g, offs, NTask);
            }
            a = b;
        }
        free(r);
        ProgRec * q = exchange(pg, dest, npg, sizeof(ProgRec), &m, comm);
        free(pg); free(dest);
        int64_t * fdon = malloc(sizeof(int64_t) * (nown + 1)), * fdn = calloc(nown + 1, sizeof(int64_t));
        for(k = 0; k < nown; k ++) fdon[k] = -1;
        for(a = 0; a < m; a ++) {
            OTFHalo * h = &H[q[a].g - myoff];
            if(!q[a].isdesc) {   /* largest donor whose descendant is another halo */
                if(q[a].n > fdn[q[a].g - myoff]) { fdn[q[a].g - myoff] = q[a].n; fdon[q[a].g - myoff] = q[a].prev; }
                continue;
            }
            h->nprog ++;
            if(q[a].n > h->prog_n || (q[a].n == h->prog_n && q[a].prev < h->prog)) {
                h->prog_n = q[a].n;
                h->prog = q[a].prev;
            }
        }
        /* re-emerging hosts: a halo with no main progenitor that receives most of an old tracked core takes the
         * core's ancestor (the largest such core; >= nmin / 2 shared particles). flags bit 11, is_main_desc 4. */
        size_t nvre = 0;
        {
            size_t nrr;
            VRec * rr = exchange(vr, vrd, nvr, sizeof(VRec), &nrr, comm);
            free(vr); free(vrd);
            int64_t * vbn = calloc(nown + 1, sizeof(int64_t)), * vba = malloc(sizeof(int64_t) * (nown + 1));
            for(k = 0; k < nown; k ++) vba[k] = -1;
            for(a = 0; a < nrr; a ++) {
                int64_t l = rr[a].g - myoff;
                if(H[l].prog >= 0 || 2 * rr[a].n < P->nmin) continue;
                if(rr[a].n > vbn[l] || (rr[a].n == vbn[l] && rr[a].anc < vba[l])) { vbn[l] = rr[a].n; vba[l] = rr[a].anc; }
            }
            free(rr);
            for(k = 0; k < nown; k ++) {
                if(vba[k] < 0) continue;
                H[k].prog = vba[k]; H[k].prog_n = vbn[k]; H[k].flags |= 1 << 11;
                links = realloc(links, sizeof(LinkRow) * (nlinks + 1));
                links[nlinks].prev = vba[k];
                links[nlinks].desc = ((int64_t) snap << 32) | H[k].g;
                links[nlinks].n = vbn[k];
                links[nlinks].main = 4;
                nlinks ++;
                nvre ++;
            }
            free(vbn); free(vba);
        }
        /* merged progenitors (choose this halo, not its main progenitor), kept for the fragment step at the next
         * output */
        newmstart = calloc(nown + 2, sizeof(int64_t));
        for(a = 0; a < m; a ++)
            if(q[a].isdesc && q[a].prev != H[q[a].g - myoff].prog) newmstart[q[a].g - myoff + 1] ++;
        for(k = 0; k < nown; k ++) newmstart[k + 1] += newmstart[k];
        newmlist = malloc(sizeof(OTFMerged) * (newmstart[nown] + 1));
        {
            int64_t * fill = malloc(sizeof(int64_t) * (nown + 1));
            memcpy(fill, newmstart, sizeof(int64_t) * nown);
            for(a = 0; a < m; a ++) {
                if(!q[a].isdesc || q[a].prev == H[q[a].g - myoff].prog) continue;
                OTFMerged * e = &newmlist[fill[q[a].g - myoff] ++];
                e->prev = q[a].prev; memcpy(e->x, q[a].x, sizeof e->x); memcpy(e->v, q[a].v, sizeof e->v);
                e->m = q[a].m; e->r = q[a].r; e->a = q[a].a;
            }
            free(fill);
        }
        /* mark at their owners the old halos whose descendant took another main progenitor (hasdesc = 2): such a
         * halo can itself be the progenitor of a halo that separates again (rescue in the fragment step) */
        {
            size_t nmk = 0;
            for(a = 0; a < m; a ++) if(q[a].isdesc && q[a].prev != H[q[a].g - myoff].prog) nmk ++;
            int64_t * mk = malloc(sizeof(int64_t) * (nmk + 1));
            int * mdest = malloc(sizeof(int) * (nmk + 1));
            nmk = 0;
            for(a = 0; a < m; a ++) {
                if(!q[a].isdesc || q[a].prev == H[q[a].g - myoff].prog) continue;
                int sl = (int) ((q[a].prev >> 32) & 3);
                mk[nmk] = q[a].prev;
                mdest[nmk ++] = owner_of(q[a].prev & 0xffffffffLL, S->offs[sl], NTask);
            }
            size_t nmr;
            int64_t * mr = exchange(mk, mdest, nmk, sizeof(int64_t), &nmr, comm);
            free(mk); free(mdest);
            for(a = 0; a < nmr; a ++) {
                int sl = (int) ((mr[a] >> 32) & 3);
                int64_t loc = (mr[a] & 0xffffffffLL) - S->offs[sl][ThisTask];
                if(S->valid[sl] && S->snapof[sl] == (int) (mr[a] >> 32) && loc >= 0 && loc < S->nown[sl])
                    S->hasdesc[sl][loc] = 2;
            }
            free(mr);
        }
        free(q);
        /* ancestors of the new tracked cores: from the old halo giving each most particles; a real old halo passes
         * itself if it did not continue as a real halo's main progenitor (merged: hasdesc 2, or no real descendant) */
        for(a = 0; a < nvpd; a ++) {
            VPend * e = &vpd[a];
            va[nva].g = e->w; va[nva].n = e->n;
            va[nva].anc = S->hasdesc[e->sl][e->loc] == 1 ? -1 : e->prevID;
            vad[nva ++] = owner_of(e->w, voffsN, NTask);
        }
        free(vpd);
        {
            size_t nar;
            VRec * ar = exchange(va, vad, nva, sizeof(VRec), &nar, comm);
            int64_t * vn = calloc(nvown + 1, sizeof(int64_t));
            for(a = 0; a < nar; a ++) {
                int64_t l = ar[a].g - voffsN[ThisTask];
                if(l < 0 || l >= nvown) continue;
                if(ar[a].n > vn[l] || (ar[a].n == vn[l] && ar[a].anc > vancN[l])) { vn[l] = ar[a].n; vancN[l] = ar[a].anc; }
            }
            free(ar); free(vn);
        }
        free(va); free(vad);
        /* fragments: a halo with no main progenitor whose largest donor G descends into another halo (a pair
         * bridged by FOF at an earlier output separates again). Its progenitor is taken among the halos that merged
         * into G: the one whose drifted position is closest to this halo's FOF centre, within 1.5 of the larger
         * radius and with FOF mass ratio in [1/4, 4]. Recorded with flags bit 8 and a link row is_main_desc = 2.
         * G itself is a candidate too if it merged into its descendant (hasdesc 2: not that halo's main
         * progenitor), with the same cuts: a split host whose particles went mostly to its parent, for instance.
         * Then flags bit 10 and is_main_desc = 3. */
        if(P->link_fragments) {
            typedef struct { int64_t slot, don; int32_t src, self; double x[3], m, r, a; int64_t best; } FReq;
            size_t nf = 0;
            for(k = 0; k < nown; k ++) if(H[k].prog < 0 && fdon[k] >= 0) nf ++;
            FReq * fq = malloc(sizeof(FReq) * (nf + 1));
            dest = malloc(sizeof(int) * (nf + 1));
            nf = 0;
            for(k = 0; k < nown; k ++) {
                if(!(H[k].prog < 0 && fdon[k] >= 0)) continue;
                int dsnap = (int) (fdon[k] >> 32), sl = dsnap & 3;
                if(!S->valid[sl] || S->snapof[sl] != dsnap || !S->mstart[sl]) continue;
                FReq * f = &fq[nf];
                f->slot = k; f->don = fdon[k]; f->src = ThisTask; f->self = 0; f->best = -1;
                memcpy(f->x, H[k].xcm, sizeof f->x);
                f->m = H[k].length * mp;
                f->r = cbrt(3 * f->m / (4 * M_PI * 200 * P->Om * RHO_CRIT));
                f->a = aout;
                dest[nf ++] = owner_of(fdon[k] & 0xffffffffLL, S->offs[sl], NTask);
            }
            size_t nfr;
            FReq * fr = exchange(fq, dest, nf, sizeof(FReq), &nfr, comm);
            free(fq); free(dest);
            dest = malloc(sizeof(int) * (nfr + 1));
            for(a = 0; a < nfr; a ++) {
                FReq * f = &fr[a];
                dest[a] = f->src;
                int sl = (int) ((f->don >> 32) & 3);
                int64_t loc = (f->don & 0xffffffffLL) - S->offs[sl][ThisTask];
                if(loc < 0 || loc >= S->nown[sl]) continue;
                double bestd = DBL_MAX;
                int64_t e, e0 = S->mstart[sl][loc], e1 = S->mstart[sl][loc + 1];
                /* e = e0 - 1: the donor itself, if it merged into another halo (hasdesc 2) */
                OTFMerged gself;
                if(S->hasdesc[sl][loc] == 2 && S->lite[sl]) {
                    const OTFLite * o = &S->lite[sl][loc];
                    gself.prev = f->don; memcpy(gself.x, o->x, sizeof o->x); memcpy(gself.v, o->v, sizeof o->v);
                    gself.m = o->m; gself.r = o->r; gself.a = S->aof[sl];
                    e0 --;
                }
                for(e = e0; e < e1; e ++) {
                    const OTFMerged * c = e < S->mstart[sl][loc] ? &gself : &S->mlist[sl][e];
                    if(c->m <= 0 || c->m > 4 * f->m || 4 * c->m < f->m) continue;
                    /* comoving drift: dx = v int da / (a^2 H(a)), H = 100 E(a) km/s/(Mpc/h), 8 midpoint steps */
                    double D = 0, da = (f->a - c->a) / 8;
                    int t;
                    for(t = 0; t < 8; t ++) {
                        double aa = c->a + (t + 0.5) * da;
                        D += da / (aa * aa * 100 * sqrt(P->Om / (aa * aa * aa) + 1 - P->Om));
                    }
                    double d2 = 0;
                    int d;
                    for(d = 0; d < 3; d ++) {
                        double dd = periodic(c->x[d] + c->v[d] * D - f->x[d], L);
                        d2 += dd * dd;
                    }
                    double rr = 1.5 * fmax(c->r, f->r);
                    if(d2 > rr * rr) continue;
                    if(d2 / (rr * rr) < bestd) { bestd = d2 / (rr * rr); f->best = c->prev; f->self = c == &gself; }
                }
            }
            FReq * fb = exchange(fr, dest, nfr, sizeof(FReq), &nf, comm);
            free(fr); free(dest);
            size_t nfrag = 0, nself = 0;
            for(a = 0; a < nf; a ++) {
                if(fb[a].best < 0) continue;
                OTFHalo * h = &H[fb[a].slot];
                h->prog = fb[a].best; h->prog_n = 0; h->flags |= fb[a].self ? 1 << 10 : 1 << 8;
                nfrag ++; nself += fb[a].self;
                links = realloc(links, sizeof(LinkRow) * (nlinks + 1));
                links[nlinks].prev = fb[a].best;
                links[nlinks].desc = ((int64_t) snap << 32) | h->g;
                links[nlinks].n = 0;
                links[nlinks].main = fb[a].self ? 3 : 2;
                nlinks ++;
            }
            free(fb);
            int64_t nfr_all[2] = {nfrag, nself};
            MPI_Allreduce(MPI_IN_PLACE, nfr_all, 2, MPI_INT64_T, MPI_SUM, comm);
            fastpm_info("halo_otf: %ld halos took a progenitor through the fragment step (%ld their largest donor, "
                        "which had merged)\n", (long) nfr_all[0], (long) nfr_all[1]);
        }
        {
            int64_t t2[2] = {(int64_t) nvre, 0};
            for(k = 0; k < nvown; k ++) t2[1] += vancN[k] >= 0;
            MPI_Allreduce(MPI_IN_PLACE, t2, 2, MPI_INT64_T, MPI_SUM, comm);
            int64_t vt = voffsN ? voffsN[NTask] : 0;
            fastpm_info("halo_otf: %ld halos took the ancestor of a tracked core as progenitor; %ld tracked cores "
                        "(%ld with an ancestor)\n", (long) t2[0], (long) vt, (long) t2[1]);
        }
        free(fdon); free(fdn);
    }
    if(p->hprev) {
        int sl = snap & 3;
        for(i = 0; i < p->np; i ++) {
            uint32_t k0 = p->hprev[i];
            if(head[i] >= 0) p->hprev[i] = ((uint32_t) sl << 30) | ((uint32_t) (head[i] >= nh_fof) << 29)
                                           | (uint32_t) (hg[head[i]] + 1);
            else if(k0 != 0 && (!S->valid[KEY_SLOT(k0)] || snap - S->snapof[KEY_SLOT(k0)] >= ngap
                                || snap - S->snapof[KEY_SLOT(k0)] < 1))
                p->hprev[i] = 0;   /* would be older than ngap outputs at the next one */
        }
        free(S->offs[sl]); free(S->hasdesc[sl]);
        S->offs[sl] = malloc(sizeof(int64_t) * (NTask + 1));
        memcpy(S->offs[sl], offs, sizeof(int64_t) * (NTask + 1));
        S->hasdesc[sl] = calloc(nown + 1, 1);
        free(S->mstart[sl]); free(S->mlist[sl]); free(S->lite[sl]);
        if(!newmstart) { newmstart = calloc(nown + 2, sizeof(int64_t)); newmlist = malloc(sizeof(OTFMerged)); }
        S->mstart[sl] = newmstart; S->mlist[sl] = newmlist;
        newmstart = NULL; newmlist = NULL;
        S->lite[sl] = NULL;      /* filled after the SO step */
        S->aof[sl] = aout;
        S->nown[sl] = nown;
        free(S->voffs[sl]); free(S->vanc[sl]);
        S->voffs[sl] = voffsN; S->vanc[sl] = vancN; S->vnown[sl] = voffsN ? nvown : 0;
        voffsN = NULL; vancN = NULL;
        S->valid[sl] = 1;
        S->snapof[sl] = snap;
        S->prev_snap = snap;
        S->have_prev = 1;
    }
#undef KEY_SLOT
#undef KEY_IDX
#undef KEY_OK
#undef KEY_VIRT
#undef VFLAG
    free(voffsN); free(vancN);   /* not kept (no hprev) */
    LAP(1);
    otf_mem(comm, snap, "links");

    /* ---------------- 3. lowest particle potential in each group (phi_min column) */
    if(p->potential) {
        typedef struct { int64_t g; double phi, x[3]; } CRec;
        double * pmin = malloc(sizeof(double) * (nh + 1));
        ptrdiff_t * imin = malloc(sizeof(ptrdiff_t) * (nh + 1));
        for(i = 0; i < nh; i ++) { pmin[i] = DBL_MAX; imin[i] = -1; }
        for(i = 0; i < p->np; i ++) {
            ptrdiff_t h = head[i];
            if(h < 0) continue;
            if(p->potential[i] < pmin[h]) { pmin[h] = p->potential[i]; imin[h] = i; }
        }
        size_t nc = 0;
        for(i = 0; i < nh; i ++) if(imin[i] >= 0 && hg[i] >= 0) nc ++;
        CRec * s = malloc(sizeof(CRec) * (nc + 1));
        int * dest = malloc(sizeof(int) * (nc + 1));
        nc = 0;
        for(i = 0; i < nh; i ++) {
            if(imin[i] < 0 || hg[i] < 0) continue;
            s[nc].g = hg[i]; s[nc].phi = pmin[i];
            int d;
            for(d = 0; d < 3; d ++) s[nc].x[d] = p->x[imin[i]][d];
            dest[nc ++] = owner_of(hg[i], offs, NTask);
        }
        size_t nr;
        CRec * r = exchange(s, dest, nc, sizeof(CRec), &nr, comm);
        free(s); free(dest); free(pmin); free(imin);
        size_t a;
        for(a = 0; a < nr; a ++) {
            OTFHalo * h = &H[r[a].g - myoff];
            if(r[a].phi < h->phimin) h->phimin = r[a].phi;
        }
        free(r);
    }
    free(head);
    fastpm_fof_destroy(&fof);
    fastpm_store_destroy(halos);
    free(hg);
    /* particles of tracked cores now carry the core's key, so the next output links through the core; the centre step
     * below selects a group's members by hprev, so it leaves them out. With so_excl the SO step must know the halo of
     * each particle: they keep their halo's key, marked with bit 28 (centre as before), and take the core's key after
     * the SO step, found by particle ID (the value-added decomposition moves the particles). */
    VKey * vk = NULL;   /* so_excl: (ID, tracked core) of the marked particles at rank ID % NTask, sorted by ID */
    size_t nvk = 0;
    int64_t nmark = 0;
    if(p->hprev && P->so_excl) {
        VKey * s = malloc(sizeof(VKey) * (nvp + 1));
        int * dest = malloc(sizeof(int) * (nvp + 1));
        size_t t;
        for(t = 0; t < nvp; t ++) {
            s[t].id = p->id[vpi[t]]; s[t].v = vgid[t];
            dest[t] = (int) (s[t].id % (uint64_t) NTask);
            p->hprev[vpi[t]] |= 1u << 28;
        }
        nmark = (int64_t) nvp;
        vk = exchange(s, dest, nvp, sizeof(VKey), &nvk, comm);
        free(s); free(dest);
        qsort(vk, nvk, sizeof(VKey), cmp_vkey);
    } else if(p->hprev && nvp > 0) {
        size_t t;
        for(t = 0; t < nvp; t ++)
            p->hprev[vpi[t]] = ((uint32_t) (snap & 3) << 30) | (1u << 28) | (uint32_t) (vgid[t] + 1);
    }
    free(vpi); free(vgid); vpi = NULL; vgid = NULL;
    LAP(2);
    otf_mem(comm, snap, "centre");

    /* ---------------- 4. SO properties */
    double tso0 = MPI_Wtime();   /* SO step timers, logged after the spheres step */
    int nthf = P->field_threads > 0 ? P->field_threads : 1;   /* threads per rank of the value-added fields' loops */
    int ntfft = P->field_fft_threads > 0 ? P->field_fft_threads : 1;   /* and of their FFTs */
    int fftprev = ntfft > 1 ? pm_set_fft_threads(ntfft) : 0;   /* the FFT plans of pp on ntfft threads */
    PM * pp = fastpm_create_pm(P->pp_grid, fastpm->config->NprocY, 1, L, comm);
    if(ntfft > 1) pm_set_fft_threads(fftprev);
    double tsu[3];   /* the set-up's parts: the mesh, the decomposition, the cell list */
    tsu[0] = MPI_Wtime();
    if(0 != fastpm_store_decompose(p, (fastpm_store_target_func) FastPMTargetPM, pp, comm))
        fastpm_raise(-1, "halo_otf: out of particle storage space in the value-added decomposition\n");
    /* with FOF threads (halo_otf_fof_threads / _cores) the sphere loops of the SO and spheres steps run on threads too,
     * as many as the rank's share of the node: by the loops' thread time a particle at the previous output (by its
     * particles at the first; libfastpm/fof_shares.c, key SO_SHARE_KEY); each query is summed alone (in the cell
     * list's order), so the result does not depend on the threads. The cell list is built on them too. */
    const double SO_SHARE_KEY = -1.0;
    int nso = 1;
    {
        int req = P->fof_cores > 0 ? -P->fof_cores : P->fof_threads;
        if(req != 0) nso = fastpm_fof_share_threads(req, SO_SHARE_KEY, (double) p->np, comm);
        if(nso < 1) nso = 1;
    }
    tsu[1] = MPI_Wtime();   /* the shares (two small collectives) count as decomposition */
    CellList cl[1];
    cell_list_build(cl, p, pp, L, nso);
    tsu[2] = MPI_Wtime();
    /* tsb: start of the centre, pass 1, pass 1b, the host rule, pass 2; tso[1, 3, 5, 7]: their sphere loops */
    double tsb[5] = {MPI_Wtime(), 0, 0, 0, 0}, tso[8] = {0}, tq0;
    int nshrink = 0;

    double a3 = aout * aout * aout;
    double Oma = P->Om / a3 / (P->Om / a3 + 1 - P->Om);
    double xx = Oma - 1;
    double rhom = P->Om * RHO_CRIT;
    double thr[NSO] = { 200 * rhom, (18 * M_PI * M_PI + 82 * xx - 39 * xx * xx) / Oma * rhom, 200 * rhom / Oma, 500 * rhom / Oma,
                        2500 * rhom / Oma };   /* flags bit t: radius t at the search edge */
    for(k = 0; k < nown; k ++) {
        double rguess = cbrt(3 * H[k].length * mp / (4 * M_PI * 200 * rhom));
        H[k].rsearch = 2.5 * rguess;
    }
    int * stamp = malloc(sizeof(int) * NTask);
    int * ranks = malloc(sizeof(int) * NTask);
    for(k = 0; k < NTask; k ++) stamp[k] = -1;

    /* centre: shrinking sphere over the group's members (Power et al. 2003; members from hprev, which holds the
     * current group + 1 here; all particles if links are off), from the FOF centre of mass and R0 = 2.5 R200b(N_fof):
     * mean position within R, R -> 0.85 R, until fewer than max(SHRINK_NMIN, Nfof / 100) members remain.
     * (The PM potential is smooth on the mesh scale, so its minimum is not a good centre for small groups.) */
    {
        typedef struct { int64_t slot; double c[3], R; int32_t src; uint32_t g1; } QS;
        typedef struct { int64_t slot; double s[3]; int64_t n; } AS;
        double * R = malloc(sizeof(double) * (nown + 1));
        int * active = malloc(sizeof(int) * (nown + 1));
        for(k = 0; k < nown; k ++) {
            R[k] = H[k].rsearch;
            active[k] = 1;
            memcpy(H[k].cen, H[k].xcm, sizeof(double) * 3);
        }
        int it, tag = 0;
        for(it = 0; it < 60; it ++) {
            int64_t nact = 0;
            for(k = 0; k < nown; k ++) nact += active[k];
            MPI_Allreduce(MPI_IN_PLACE, &nact, 1, MPI_INT64_T, MPI_SUM, comm);
            if(nact == 0) break;
            size_t nq = 0, cap = nown + 16;
            QS * s = malloc(sizeof(QS) * cap);
            int * dest = malloc(sizeof(int) * cap);
            for(k = 0; k < nown; k ++) {
                if(!active[k]) continue;
                int nr = overlap_ranks(pp, H[k].cen, R[k], ranks, stamp, tag ++);
                int j;
                for(j = 0; j < nr; j ++) {
                    if(nq == cap) { cap *= 2; s = realloc(s, sizeof(QS) * cap); dest = realloc(dest, sizeof(int) * cap); }
                    s[nq].slot = k; memcpy(s[nq].c, H[k].cen, sizeof(double) * 3); s[nq].R = R[k];
                    s[nq].g1 = ((uint32_t) (snap & 3) << 30) | ((uint32_t) ((H[k].flags >> 9) & 1) << 29)
                             | (uint32_t) (H[k].g + 1);   /* hprev key of this output */
                    s[nq].src = ThisTask; dest[nq ++] = ranks[j];
                }
            }
            size_t nr;
            QS * q = exchange(s, dest, nq, sizeof(QS), &nr, comm);
            free(s); free(dest);
            AS * ans = calloc(nr + 1, sizeof(AS));
            dest = malloc(sizeof(int) * (nr + 1));
            size_t a;
            tq0 = MPI_Wtime();
#pragma omp parallel for schedule(dynamic, 64) num_threads(nso) if(nso > 1)
            for(a = 0; a < nr; a ++) {
                ans[a].slot = q[a].slot;
                dest[a] = q[a].src;
                FOR_SPHERE(cl, p, L, q[a].c, q[a].R, {
                    if(p->hprev && p->hprev[i] != q[a].g1) continue;   /* members of this group only */
                    ans[a].s[0] += dx[0]; ans[a].s[1] += dx[1]; ans[a].s[2] += dx[2];
                    ans[a].n ++;
                });
            }
            free(q);
            tso[1] += MPI_Wtime() - tq0;
            AS * r = exchange(ans, dest, nr, sizeof(AS), &nq, comm);
            free(ans); free(dest);
            double (*sum)[4] = calloc(nown + 1, sizeof(double) * 4);
            for(a = 0; a < nq; a ++) {
                int d;
                for(d = 0; d < 3; d ++) sum[r[a].slot][d] += r[a].s[d];
                sum[r[a].slot][3] += r[a].n;
            }
            free(r);
            for(k = 0; k < nown; k ++) {
                if(!active[k]) continue;
                double nstop = H[k].length / 100.0 > SHRINK_NMIN ? H[k].length / 100.0 : SHRINK_NMIN;
                if(sum[k][3] < nstop) { active[k] = 0; continue; }
                int d;
                for(d = 0; d < 3; d ++) H[k].cen[d] = wrap(H[k].cen[d] + sum[k][d] / sum[k][3], L);
                R[k] *= 0.85;
            }
            free(sum);
            for(k = 0; k < NTask; k ++) stamp[k] = -1;
            tag = 0;
        }
        nshrink = it;
        free(R); free(active);
    }
    for(k = 0; k < NTask; k ++) stamp[k] = -1;

    /* so_excl: passes 1, 1b and 2 (except its .vpot sphere sums) skip the particles of other halos of this output */
    const int excl = P->so_excl && p->hprev != NULL;
    const uint32_t cur = (uint32_t) (snap & 3);
#define OWN_KEY(h) (((uint32_t) (snap & 3) << 30) | ((uint32_t) (((h)->flags >> 9) & 1) << 29) | (uint32_t) ((h)->g + 1))

    tsb[1] = MPI_Wtime();
    /* pass 1: radial counts */
    {
        typedef struct { int64_t g; double c[3], R; int32_t src; uint32_t g1; } Q1;
        typedef struct { int64_t g; double cnt[NB + 1]; } A1;
        size_t nq = 0, cap = nown + 16;
        Q1 * s = malloc(sizeof(Q1) * cap);
        int * dest = malloc(sizeof(int) * cap);
        for(k = 0; k < nown; k ++) {
            int nr = overlap_ranks(pp, H[k].cen, H[k].rsearch, ranks, stamp, (int) k);
            int j;
            for(j = 0; j < nr; j ++) {
                if(nq == cap) { cap *= 2; s = realloc(s, sizeof(Q1) * cap); dest = realloc(dest, sizeof(int) * cap); }
                s[nq].g = H[k].g; memcpy(s[nq].c, H[k].cen, sizeof(double) * 3); s[nq].R = H[k].rsearch;
                s[nq].g1 = OWN_KEY(&H[k]);
                s[nq].src = ThisTask; dest[nq ++] = ranks[j];
            }
        }
        for(k = 0; k < NTask; k ++) stamp[k] = -1;
        size_t nr;
        Q1 * q = exchange(s, dest, nq, sizeof(Q1), &nr, comm);
        free(s); free(dest);
        A1 * ans = calloc(nr + 1, sizeof(A1));
        dest = malloc(sizeof(int) * (nr + 1));
        size_t a;
        tq0 = MPI_Wtime();
#pragma omp parallel for schedule(dynamic, 64) num_threads(nso) if(nso > 1)
        for(a = 0; a < nr; a ++) {
            ans[a].g = q[a].g;
            dest[a] = q[a].src;
            double R = q[a].R, lr0 = log10(R) - DEX;
            FOR_SPHERE(cl, p, L, q[a].c, R, {
                if(excl && other_halo(p->hprev[i], cur, q[a].g1)) continue;
                double lr = 0.5 * log10(r2 > 0 ? r2 : 1e-300);
                int bin = lr < lr0 ? 0 : (int) floor((lr - lr0) / DEX * NB) + 1;
                if(bin > NB) bin = NB;
                ans[a].cnt[bin] += 1;
            });
        }
        free(q);
        tso[3] += MPI_Wtime() - tq0;
        A1 * r = exchange(ans, dest, nr, sizeof(A1), &nq, comm);
        free(ans); free(dest);
        double (*cnt)[NB + 1] = calloc(nown + 1, sizeof(double) * (NB + 1));
        for(a = 0; a < nq; a ++) {
            int j;
            for(j = 0; j <= NB; j ++) cnt[r[a].g - myoff][j] += r[a].cnt[j];
        }
        free(r);
        for(k = 0; k < nown; k ++) {
            OTFHalo * h = &H[k];
            double R = h->rsearch, rk[NB + 1], cum[NB + 1], dens[NB + 1];
            int j;
            double acc = 0;
            for(j = 0; j <= NB; j ++) {
                rk[j] = R * pow(10, -DEX + DEX * j / NB);
                acc += cnt[k][j];
                cum[j] = acc;
                dens[j] = cum[j] * mp / (4.0 / 3 * M_PI * rk[j] * rk[j] * rk[j]);
            }
            double rad[NSO], mass[NSO];
            int t;
            for(t = 0; t < NSO; t ++) {
                rad[t] = 0; mass[t] = 0;
                int jj = -1;
                for(j = NB; j >= 0; j --) if(dens[j] >= thr[t] && cum[j] >= 2) { jj = j; break; }
                if(jj < 0) continue;
                if(jj == NB) { rad[t] = rk[NB]; h->flags |= 1 << t; }
                else {
                    double f = (log(thr[t]) - log(dens[jj])) / (log(dens[jj + 1]) - log(dens[jj]));
                    rad[t] = exp(log(rk[jj]) + f * (log(rk[jj + 1]) - log(rk[jj])));
                }
                mass[t] = thr[t] * 4.0 / 3 * M_PI * rad[t] * rad[t] * rad[t];
            }
            h->r200b = rad[0]; h->m200b = mass[0];
            h->rvir = rad[1]; h->mvir = mass[1];
            h->r200c = rad[2]; h->m200c = mass[2];
            h->r500c = rad[3]; h->m500c = mass[3];
            h->r2500c = rad[4]; h->m2500c = mass[4];
            h->vmax = 0; h->rvmax = 0;
            for(j = 1; j <= NB; j ++) {
                if(rk[j] > h->rvir) break;
                double v2 = G_NEWTON * cum[j] * mp / (aout * rk[j]);
                if(v2 > h->vmax * h->vmax) { h->vmax = sqrt(v2); h->rvmax = rk[j]; }
            }
            h->rs = 0;
            if(h->rvir > 0 && h->vmax > 0) {
                double vvir2 = G_NEWTON * h->mvir / (aout * h->rvir);
                h->rs = h->rvir / klypin_c(h->vmax * h->vmax / vvir2);
            }
        }
        free(cnt);
    }
    tsb[2] = MPI_Wtime();
    /* pass 1b: refine each SO radius with NB2 linear bins over [0.8, 1.2] x the estimate; within the crossing bin
     * the enclosed count is taken linear in r^3, and M(r) = thr 4/3 pi r^3 solved exactly */
    {
        typedef struct { int64_t slot; double c[3], r[NSO]; int32_t src; uint32_t g1; } Q3;
        typedef struct { int64_t slot; double cnt[NSO][NB2 + 1]; } A3;
        size_t nq = 0, cap = nown + 16;
        Q3 * s = malloc(sizeof(Q3) * cap);
        int * dest = malloc(sizeof(int) * cap);
        for(k = 0; k < NTask; k ++) stamp[k] = -1;
        for(k = 0; k < nown; k ++) {
            OTFHalo * h = &H[k];
            double r4[NSO] = {h->r200b, h->rvir, h->r200c, h->r500c, h->r2500c}, rmax = 0;
            int t;
            for(t = 0; t < NSO; t ++) if(r4[t] > rmax) rmax = r4[t];
            if(rmax <= 0) continue;
            int nr = overlap_ranks(pp, h->cen, 1.2 * rmax, ranks, stamp, (int) k);
            int j;
            for(j = 0; j < nr; j ++) {
                if(nq == cap) { cap *= 2; s = realloc(s, sizeof(Q3) * cap); dest = realloc(dest, sizeof(int) * cap); }
                s[nq].slot = k; memcpy(s[nq].c, h->cen, sizeof(double) * 3); memcpy(s[nq].r, r4, sizeof(r4));
                s[nq].g1 = OWN_KEY(h);
                s[nq].src = ThisTask; dest[nq ++] = ranks[j];
            }
        }
        size_t nr;
        Q3 * q = exchange(s, dest, nq, sizeof(Q3), &nr, comm);
        free(s); free(dest);
        A3 * ans = calloc(nr + 1, sizeof(A3));
        dest = malloc(sizeof(int) * (nr + 1));
        size_t a;
        tq0 = MPI_Wtime();
#pragma omp parallel for schedule(dynamic, 64) num_threads(nso) if(nso > 1)
        for(a = 0; a < nr; a ++) {
            ans[a].slot = q[a].slot;
            dest[a] = q[a].src;
            double rmax = 0;
            int t;
            for(t = 0; t < NSO; t ++) if(q[a].r[t] > rmax) rmax = q[a].r[t];
            FOR_SPHERE(cl, p, L, q[a].c, 1.2 * rmax, {
                if(excl && other_halo(p->hprev[i], cur, q[a].g1)) continue;
                double rr = sqrt(r2);
                for(t = 0; t < NSO; t ++) {
                    double r0 = q[a].r[t];
                    if(r0 <= 0) continue;
                    double u = (rr / r0 - 0.8) / 0.4 * NB2;   /* edge e at r0 (0.8 + 0.4 e / NB2) */
                    int e = u < 0 ? 0 : (int) ceil(u);           /* counted below every edge >= rr */
                    if(e <= NB2) ans[a].cnt[t][e] += 1;
                }
            });
        }
        free(q);
        tso[5] += MPI_Wtime() - tq0;
        A3 * r = exchange(ans, dest, nr, sizeof(A3), &nq, comm);
        free(ans); free(dest);
        double (*cnt)[NSO][NB2 + 1] = calloc(nown + 1, sizeof(double) * NSO * (NB2 + 1));
        for(a = 0; a < nq; a ++) {
            int t, e;
            for(t = 0; t < NSO; t ++) for(e = 0; e <= NB2; e ++) cnt[r[a].slot][t][e] += r[a].cnt[t][e];
        }
        free(r);
        for(k = 0; k < nown; k ++) {
            OTFHalo * h = &H[k];
            double * rp[NSO] = {&h->r200b, &h->rvir, &h->r200c, &h->r500c, &h->r2500c};
            double * mpp[NSO] = {&h->m200b, &h->mvir, &h->m200c, &h->m500c, &h->m2500c};
            int t, e;
            for(t = 0; t < NSO; t ++) {
                double r0 = *rp[t];
                if(r0 <= 0 || (h->flags & (1 << t))) continue;
                double cum[NB2 + 1], re[NB2 + 1], acc = 0;
                for(e = 0; e <= NB2; e ++) {
                    acc += cnt[k][t][e];
                    cum[e] = acc;                 /* particles with r <= re[e] */
                    re[e] = r0 * (0.8 + 0.4 * e / NB2);
                }
                int last = -1;
                for(e = NB2; e >= 0; e --)
                    if(cum[e] >= 2 && cum[e] * mp >= thr[t] * 4.0 / 3 * M_PI * re[e] * re[e] * re[e]) { last = e; break; }
                if(last < 0 || last == NB2) continue;    /* crossing outside the window: keep pass 1 */
                double v0 = re[last] * re[last] * re[last], v1 = re[last + 1] * re[last + 1] * re[last + 1];
                double c0 = cum[last] * mp, c1 = cum[last + 1] * mp, kk = 4.0 / 3 * M_PI * thr[t];
                /* c0 + (c1 - c0) (v - v0) / (v1 - v0) = kk v */
                double slope = (c1 - c0) / (v1 - v0);
                double v = (c0 - slope * v0) / (kk - slope);
                if(!(v >= v0)) v = v0; else if(!(v <= v1)) v = v1;   /* the root is in [v0, v1]: rounding only */
                *rp[t] = cbrt(v);
                *mpp[t] = kk * v;
            }
        }
        free(cnt);
        for(k = 0; k < nown; k ++) {   /* rs from the refined Rvir, Mvir */
            OTFHalo * h = &H[k];
            h->rs = 0;
            if(h->rvir > 0 && h->vmax > 0) {
                double vvir2 = G_NEWTON * h->mvir / (aout * h->rvir);
                h->rs = h->rvir / klypin_c(h->vmax * h->vmax / vvir2);
            }
        }
    }
    tsb[3] = MPI_Wtime();
    {
        double th = MPI_Wtime();
        int64_t nsub, nss;
        host_rule(H, nown, myoff, offs, L, &nsub, &nss, comm);
        fastpm_info("halo_otf: %ld of %ld halos lie inside Rvir of a more massive halo (pid >= 0, flags bit 12; %ld of "
                    "them split hosts); host rule %.2f s\n", (long) nsub, (long) ntot, (long) nss, MPI_Wtime() - th);
    }
    LAP(3);
    otf_mem(comm, snap, "SO");

    tsb[4] = MPI_Wtime();
    /* pass 2: exact spheres (potential sums) and the core velocity (within 0.1 Rvir) */
    {
        typedef struct { int64_t g; double c[3], r[NSPH + 1]; int32_t src; uint32_t g1; } Q2;
        /* m: within Rvir (sphere 3) sums of v (3), |v|^2, dx (3), dx x v (3), then a histogram of r / Rvir, over nm
         * particles (n[3] unless so_excl) */
        typedef struct { int64_t g; int64_t n[NSPH + 1], nm; double phi[NSPH], v[3], m[10 + NHALF]; } A2;
        size_t nq = 0, cap = nown + 16;
        Q2 * s = malloc(sizeof(Q2) * cap);
        int * dest = malloc(sizeof(int) * cap);
        for(k = 0; k < nown; k ++) {
            OTFHalo * h = &H[k];
            double r[NSPH + 1] = { h->rs, h->r200b, 0.5 * h->rvir, h->rvir, 1.5 * h->rvir,
                                   h->rvir > 0 ? 0.1 * h->rvir : 0.1 * h->r200b };
            double rmax = 0;
            int j;
            for(j = 0; j <= NSPH; j ++) if(r[j] > rmax) rmax = r[j];
            if(rmax <= 0) continue;
            int nr = overlap_ranks(pp, h->cen, rmax, ranks, stamp, (int) k);
            for(j = 0; j < nr; j ++) {
                if(nq == cap) { cap *= 2; s = realloc(s, sizeof(Q2) * cap); dest = realloc(dest, sizeof(int) * cap); }
                s[nq].g = h->g; memcpy(s[nq].c, h->cen, sizeof(double) * 3); memcpy(s[nq].r, r, sizeof(r));
                s[nq].g1 = OWN_KEY(h);
                s[nq].src = ThisTask; dest[nq ++] = ranks[j];
            }
        }
        size_t nr;
        Q2 * q = exchange(s, dest, nq, sizeof(Q2), &nr, comm);
        free(s); free(dest);
        A2 * ans = calloc(nr + 1, sizeof(A2));
        dest = malloc(sizeof(int) * (nr + 1));
        size_t a;
        tq0 = MPI_Wtime();
#pragma omp parallel for schedule(dynamic, 64) num_threads(nso) if(nso > 1)
        for(a = 0; a < nr; a ++) {
            ans[a].g = q[a].g;
            dest[a] = q[a].src;
            double rmax = 0, r2s[NSPH + 1];
            int j;
            for(j = 0; j <= NSPH; j ++) { if(q[a].r[j] > rmax) rmax = q[a].r[j]; r2s[j] = q[a].r[j] * q[a].r[j]; }
            FOR_SPHERE(cl, p, L, q[a].c, rmax, {
                double phi = p->potential ? p->potential[i] * C_KMS * C_KMS : 0;
                for(j = 0; j < NSPH; j ++)
                    if(r2 < r2s[j]) { ans[a].n[j] ++; ans[a].phi[j] += phi; }
                if(excl && other_halo(p->hprev[i], cur, q[a].g1)) continue;   /* below: this halo's particles */
                if(r2 < r2s[NSPH]) {
                    ans[a].n[NSPH] ++;
                    ans[a].v[0] += p->v[i][0]; ans[a].v[1] += p->v[i][1]; ans[a].v[2] += p->v[i][2];
                }
                if(r2 < r2s[3]) {   /* within Rvir */
                    ans[a].nm ++;
                    double * m = ans[a].m;
                    double vx = p->v[i][0]; double vy = p->v[i][1]; double vz = p->v[i][2];   /* no commas: macro argument */
                    m[0] += vx; m[1] += vy; m[2] += vz; m[3] += vx * vx + vy * vy + vz * vz;
                    m[4] += dx[0]; m[5] += dx[1]; m[6] += dx[2];
                    m[7] += dx[1] * vz - dx[2] * vy; m[8] += dx[2] * vx - dx[0] * vz; m[9] += dx[0] * vy - dx[1] * vx;
                    int hb = (int) (sqrt(r2 / r2s[3]) * NHALF);
                    m[10 + (hb < NHALF ? hb : NHALF - 1)] += 1;
                }
            });
        }
        free(q);
        tso[7] += MPI_Wtime() - tq0;
        A2 * r = exchange(ans, dest, nr, sizeof(A2), &nq, comm);
        free(ans); free(dest);
        int64_t * nv = calloc(nown + 1, sizeof(int64_t));
        int64_t * nmv = calloc(nown + 1, sizeof(int64_t));
        double (*mv)[10 + NHALF] = calloc(nown + 1, sizeof(double) * (10 + NHALF));
        for(a = 0; a < nq; a ++) {
            OTFHalo * h = &H[r[a].g - myoff];
            int j;
            for(j = 0; j < NSPH; j ++) { h->nsph[j] += r[a].n[j]; h->phisph[j] += r[a].phi[j]; }
            nv[r[a].g - myoff] += r[a].n[NSPH];
            nmv[r[a].g - myoff] += r[a].nm;
            for(j = 0; j < 3; j ++) h->vel[j] += r[a].v[j];
            for(j = 0; j < 10 + NHALF; j ++) mv[r[a].g - myoff][j] += r[a].m[j];
        }
        free(r);
        if(excl) {   /* how many particles within Rvir the old rule (every particle) would add: split hosts, others */
            double st[8] = {0};   /* per kind: halos, with > 1.25x, with > 2x, foreign particles / own particles */
            for(k = 0; k < nown; k ++) {
                int kd = (H[k].flags >> 9) & 1;
                if(nmv[k] <= 0) continue;
                double f = (double) H[k].nsph[3] / nmv[k];
                st[4 * kd] += 1; st[4 * kd + 1] += f > 1.25; st[4 * kd + 2] += f > 2; st[4 * kd + 3] += f - 1;
            }
            MPI_Allreduce(MPI_IN_PLACE, st, 8, MPI_DOUBLE, MPI_SUM, comm);
            int64_t nm_all = nmark;
            MPI_Allreduce(MPI_IN_PLACE, &nm_all, 1, MPI_INT64_T, MPI_SUM, comm);
            fastpm_info("halo_otf so_excl: particles of other halos within Rvir, as a fraction of the halo's own: "
                        "main hosts %.0f, > 1.25x %.0f, > 2x %.0f, mean %.4f; split hosts %.0f, > 1.25x %.0f, > 2x %.0f, "
                        "mean %.4f; %ld particles of tracked cores counted for their halo\n",
                        st[0], st[1], st[2], st[0] > 0 ? st[3] / st[0] : 0, st[4], st[5], st[6],
                        st[4] > 0 ? st[7] / st[4] : 0, (long) nm_all);
        }
        for(k = 0; k < nown; k ++) {
            OTFHalo * h = &H[k];
            int j;
            for(j = 0; j < NSPH; j ++) h->phisph[j] = h->nsph[j] > 0 ? h->phisph[j] / h->nsph[j] : NAN;
            for(j = 0; j < 3; j ++) h->vel[j] = nv[k] > 0 ? h->vel[j] / nv[k] : h->vfof[j];
            /* within Rvir: Rockstar's vrms, Xoff, Voff, J, halfmass_radius (all particles, or with so_excl the
             * halo's, centre = h->cen, halo velocity = core velocity h->vel) */
            const double * m = mv[k];
            double n = (double) nmv[k];
            h->vrms = h->xoff = h->voff = h->rhalf = 0;
            h->J[0] = h->J[1] = h->J[2] = 0;
            if(n > 0) {
                double vm[3] = {m[0] / n, m[1] / n, m[2] / n}, xm[3] = {m[4] / n, m[5] / n, m[6] / n};
                double var = m[3] / n - (vm[0] * vm[0] + vm[1] * vm[1] + vm[2] * vm[2]);
                h->vrms = var > 0 ? sqrt(var) : 0;
                h->xoff = sqrt(xm[0] * xm[0] + xm[1] * xm[1] + xm[2] * xm[2]);
                double dv[3] = {vm[0] - h->vel[0], vm[1] - h->vel[1], vm[2] - h->vel[2]};
                h->voff = sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]);
                /* sum dx x (v - vc) = sum dx x v - (sum dx) x vc; Rockstar: PARTICLE_MASS * SCALE_NOW * L */
                const double * vc = h->vel;
                h->J[0] = mp * aout * (m[7] - (m[5] * vc[2] - m[6] * vc[1]));
                h->J[1] = mp * aout * (m[8] - (m[6] * vc[0] - m[4] * vc[2]));
                h->J[2] = mp * aout * (m[9] - (m[4] * vc[1] - m[5] * vc[0]));
                double half = 0.5 * n, cum = 0;
                for(j = 0; j < NHALF; j ++) {
                    double c = m[10 + j];
                    if(cum + c >= half && c > 0) { h->rhalf = h->rvir * (j + (half - cum) / c) / NHALF; break; }
                    cum += c;
                }
            }
        }
        free(nv); free(nmv); free(mv);
    }
    free(stamp); free(ranks);
    free(cl->start);
    if(excl) {   /* the marked particles of tracked cores take their core's key, found by particle ID */
        size_t nm = 0, t;
#define MARKED(k) ((k) != 0 && ((k) >> 30) == cur && (((k) >> 28) & 1))
        for(i = 0; i < p->np; i ++) if(MARKED(p->hprev[i])) nm ++;
        VKey * s = malloc(sizeof(VKey) * (nm + 1));
        int * dest = malloc(sizeof(int) * (nm + 1));
        nm = 0;
        for(i = 0; i < p->np; i ++) {
            if(!MARKED(p->hprev[i])) continue;
            s[nm].id = p->id[i]; s[nm].v = ((int64_t) ThisTask << 32) | (int64_t) i;
            dest[nm ++] = (int) (p->id[i] % (uint64_t) NTask);
        }
#undef MARKED
        int64_t chk[2] = {nmark, (int64_t) nm};
        MPI_Allreduce(MPI_IN_PLACE, chk, 2, MPI_INT64_T, MPI_SUM, comm);
        if(chk[0] != chk[1])
            fastpm_raise(-1, "halo_otf so_excl: %ld particles of tracked cores marked, %ld found after the SO step\n",
                         (long) chk[0], (long) chk[1]);
        size_t nr;
        VKey * q = exchange(s, dest, nm, sizeof(VKey), &nr, comm);
        free(s);
        dest = realloc(dest, sizeof(int) * (nr + 1));
        for(t = 0; t < nr; t ++) {
            VKey key = { q[t].id, 0 };
            VKey * f = bsearch(&key, vk, nvk, sizeof(VKey), cmp_vkey);
            if(!f) fastpm_raise(-1, "halo_otf so_excl: particle %lu of a tracked core is not in the table\n",
                                (unsigned long) q[t].id);
            dest[t] = (int) (q[t].v >> 32);
            q[t].id = (uint64_t) (q[t].v & 0xffffffffLL);   /* answer: local index at the requester, tracked core */
            q[t].v = f->v;
        }
        size_t nb;
        VKey * back = exchange(q, dest, nr, sizeof(VKey), &nb, comm);
        free(q); free(dest);
        for(t = 0; t < nb; t ++)
            p->hprev[back[t].id] = (cur << 30) | (1u << 28) | (uint32_t) (back[t].v + 1);
        free(back);
    }
    free(vk);
#undef OWN_KEY
    LAP(4);
    otf_mem(comm, snap, "spheres");
    /* the sphere loops' thread time, for the next output's shares */
    fastpm_fof_share_record_cost(SO_SHARE_KEY, (double) p->np, 0, (tso[1] + tso[3] + tso[5] + tso[7]) * nso);
    {   /* SO and spheres step timers: set-up (decomposition, cell list), centre, pass 1, pass 1b, their sphere loops,
         * the spheres loop; max/mean over ranks */
        double v[11] = {tsb[0] - tso0, tsb[1] - tsb[0], tso[1], tsb[2] - tsb[1], tso[3], tsb[3] - tsb[2], tso[5], tso[7],
                        (double) nso, (double) nshrink, 0};
        double mx[11], sm[11];
        MPI_Allreduce(v, mx, 11, MPI_DOUBLE, MPI_MAX, comm);
        MPI_Allreduce(v, sm, 11, MPI_DOUBLE, MPI_SUM, comm);
        double m[11];
        int q;
        for(q = 0; q < 11; q ++) m[q] = sm[q] / NTask;
        fastpm_info("halo_otf SO timers (s, max/mean over ranks): setup %.2f/%.2f centre %.2f/%.2f (loops %.2f/%.2f, %d "
                    "iterations) pass1 %.2f/%.2f (loop %.2f/%.2f) pass1b %.2f/%.2f (loop %.2f/%.2f); spheres loop %.2f/%.2f; "
                    "threads %g/%.2f\n", mx[0], m[0], mx[1], m[1], mx[2], m[2], (int) mx[9], mx[3], m[3], mx[4], m[4],
                    mx[5], m[5], mx[6], m[6], mx[7], m[7], mx[8], m[8]);
        double u[3] = {tsu[0] - tso0, tsu[1] - tsu[0], tsu[2] - tsu[1]}, ux[3], us[3];
        MPI_Allreduce(u, ux, 3, MPI_DOUBLE, MPI_MAX, comm);
        MPI_Allreduce(u, us, 3, MPI_DOUBLE, MPI_SUM, comm);
        fastpm_info("halo_otf SO set-up (s, max/mean over ranks): mesh %.2f/%.2f decomposition %.2f/%.2f cell list "
                    "%.2f/%.2f\n", ux[0], us[0] / NTask, ux[1], us[1] / NTask, ux[2], us[2] / NTask);
    }

    /* ---------------- 5. value-added fields */
    int G = P->pp_grid;
    int nS = P->n_rg + 3;                   /* RG table, then 2, 3, 5 Mpc/h */
    int NF = nS * 6 + 2 * 6 + (with_pot ? 2 * nS : 0);   /* NGP values per halo */
    float * vals = NULL;                    /* nown x NF */
    double * b1 = calloc(nown + 1, sizeof(double));
    int * allowed = calloc(nown + 1, sizeof(int));
    for(k = 0; k < nown; k ++) allowed[k] = (float) H[k].m200b > P->mmin;   /* as the float32 column */
#ifdef _OPENMP
    int omp_prev = omp_get_max_threads();
#endif
    if(P->vahc) {
        vals = calloc((size_t) (nown + 1) * NF, sizeof(float));
        /* requests: NGP cell of every allowed halo; 8 CIC corners for b1 of every halo */
        size_t nq = 0, cap = 9 * nown + 16;
        Req * s = malloc(sizeof(Req) * cap);
        int * dest = malloc(sizeof(int) * cap);
        for(k = 0; k < nown; k ++) {
            double hp[3];
            int d;
            for(d = 0; d < 3; d ++) hp[d] = wrap(H[k].cen[d] + shift, L);
            if(allowed[k]) {
                for(d = 0; d < 3; d ++) s[nq].ipos[d] = (int) fmod(nearbyint(hp[d] * G / L), G);
                s[nq].hslot = k; s[nq].src = ThisTask; s[nq].w = 1; s[nq].kind = 0;
                dest[nq] = pm_ipos_to_rank(pp, s[nq].ipos);
                nq ++;
            }
            double hgp[3], fr[3];
            int hc[3];
            for(d = 0; d < 3; d ++) { hgp[d] = hp[d] * G / L; hc[d] = (int) fmod(hgp[d], G); fr[d] = fabs(hgp[d] - floor(hgp[d])); }
            int a, b, c;
            for(a = 0; a < 2; a ++) for(b = 0; b < 2; b ++) for(c = 0; c < 2; c ++) {
                s[nq].ipos[0] = (hc[0] + a) % G; s[nq].ipos[1] = (hc[1] + b) % G; s[nq].ipos[2] = (hc[2] + c) % G;
                s[nq].w = (a ? fr[0] : 1 - fr[0]) * (b ? fr[1] : 1 - fr[1]) * (c ? fr[2] : 1 - fr[2]);
                s[nq].hslot = k; s[nq].src = ThisTask; s[nq].kind = 1;
                dest[nq] = pm_ipos_to_rank(pp, s[nq].ipos);
                nq ++;
            }
        }
        size_t nr;
        Req * q = exchange(s, dest, nq, sizeof(Req), &nr, comm);
        free(s); free(dest);
        size_t a;
        for(a = 0; a < nr; a ++) {
            ptrdiff_t ix = q[a].ipos[0] - pp->IRegion.start[0], iy = q[a].ipos[1] - pp->IRegion.start[1],
                      iz = q[a].ipos[2] - pp->IRegion.start[2];
            if(ix < 0 || ix >= pp->IRegion.size[0] || iy < 0 || iy >= pp->IRegion.size[1] || iz < 0 || iz >= pp->IRegion.size[2])
                fastpm_raise(-1, "halo_otf: cell request sent to the wrong rank\n");
            q[a].cell = ix * pp->IRegion.strides[0] + iy * pp->IRegion.strides[1] + iz * pp->IRegion.strides[2];
        }
        /* NGP answers, NF per NGP request (row0: its row; the CIC requests have none) */
        size_t * row0 = malloc(sizeof(size_t) * (nr + 1));
        size_t n0 = 0;
        for(a = 0; a < nr; a ++) row0[a] = q[a].kind == 0 ? n0 ++ : (size_t) -1;
        float * qv = calloc((n0 + 1) * NF, sizeof(float));
        double * qb = calloc(nr + 1, sizeof(double));                 /* CIC answers */

        /* density and potential grids in the pkdgrav3 frame */
        FastPMFloat * work = pm_alloc(pp);
        FastPMFloat * B = pm_alloc(pp);
        FastPMFloat * Bpot = with_pot ? pm_alloc(pp) : NULL;
        PMGhostData * pgd = pm_ghosts_create(pp, p, COLUMN_POS | (with_pot ? COLUMN_POTENTIAL : 0), 4);
        pm_ghosts_send(pgd, COLUMN_POS | (with_pot ? COLUMN_POTENTIAL : 0));
#ifdef _OPENMP
        /* FFTW and PFFT run their threaded loops with the default OpenMP team: nthf from here (after the ghosts,
         * which pm_ghosts_create orders by atomic increments on that team) to the end of the step */
        if(ntfft > 1) omp_set_num_threads(ntfft);
#endif
        int pass;
        for(pass = 0; pass < (with_pot ? 2 : 1); pass ++) {
            pm_clear(pp, work);
            deposit_threads(pp, work, p, p->np, shift, L, pass, nthf);
            deposit_threads(pp, work, pgd->p, pgd->p->np, shift, L, pass, nthf);
            if(pass == 0) {
                double sum = 0;
                double norm = (double) G * G * G / Ntot;
#pragma omp parallel num_threads(nthf) if(nthf > 1) reduction(+:sum)
                {
                    PMXIter xi;
                    for(pm_xiter_init(pp, &xi); !pm_xiter_stop(&xi); pm_xiter_next(&xi)) sum += work[xi.ind];
                }
                MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, comm);
#pragma omp parallel num_threads(nthf) if(nthf > 1)
                {
                    PMXIter xi;
                    for(pm_xiter_init(pp, &xi); !pm_xiter_stop(&xi); pm_xiter_next(&xi)) work[xi.ind] = work[xi.ind] * norm - 1.0;
                }
                fastpm_info("halo_otf: density grid %d^3 holds %.6g of %.6g particles\n", G, sum, Ntot);
            }
            FastPMFloat * dst = pass == 0 ? B : Bpot;
            pm_r2c(pp, work, dst);
            /* CIC deconvolution, as vahc_fast: divide by (sinc(kx/G) sinc(ky/G) sinc(kz/G))^2; the sincs per axis
             * index from tables (the same values) */
            double * sincxy = malloc(sizeof(double) * G), * sincz = malloc(sizeof(double) * G);
            int it;
            for(it = 0; it < G; it ++) {
                sincxy[it] = np_sinc((double) signed_index(it, G, 0) / G);
                sincz[it] = np_sinc((double) signed_index(it, G, 1) / G);
            }
#pragma omp parallel num_threads(nthf) if(nthf > 1)
            {
                PMKIter kiter;
                pm_kiter_init(pp, &kiter);
                if(pm_kiter_fast_axis(pp) == 0) {
                    PMKRow row;
                    while(pm_kiter_next_row(&kiter, &row)) {
                        const double * w0 = sincxy + row.iabs[0];
                        const double w1 = sincxy[row.iabs[1]], w2 = sincz[row.iabs[2]];
                        FastPMFloat * x = dst + row.ind;
                        ptrdiff_t r;
                        for(r = 0; r < row.n; r ++) {
                            double w = 1;
                            w *= w0[r];
                            w *= w1;
                            w *= w2;
                            w = w * w;
                            x[2 * r] /= w;
                            x[2 * r + 1] /= w;
                        }
                    }
                } else
                for(; !pm_kiter_stop(&kiter); pm_kiter_next(&kiter)) {
                    double w = 1;
                    int d;
                    for(d = 0; d < 3; d ++) w *= (d == 2 ? sincz : sincxy)[kiter.iabs[d]];
                    w = w * w;
                    dst[kiter.ind] /= w;
                    dst[kiter.ind + 1] /= w;
                }
            }
            free(sincxy); free(sincz);
        }
        pm_ghosts_free(pgd);

        /* b1 (vahc_fast.calc_b1_fast) */
        {
            int nbin = P->nbin;
            double * psum = calloc((size_t) nbin * nthf, sizeof(double));   /* per thread, then added in order */
            double * nmod = calloc((size_t) nbin * nthf, sizeof(double));
#pragma omp parallel num_threads(nthf) if(nthf > 1)
            {
                int it = 0;
#ifdef _OPENMP
                it = omp_get_thread_num();
#endif
                double * ps = psum + (size_t) it * nbin, * nm = nmod + (size_t) it * nbin;
                PMKIter kiter;
                pm_kiter_init(pp, &kiter);
                if(pm_kiter_fast_axis(pp) == 0) {
                    /* rows along x (pmkrows.h): the loop below, mode by mode; KK is an integer, exact either way */
                    PMKRow row;
                    while(pm_kiter_next_row(&kiter, &row)) {
                        int m1 = signed_index(row.iabs[1], G, 0), m2 = (int) row.iabs[2];
                        double w = (m2 == 0 || (G % 2 == 0 && m2 == G / 2)) ? 1.0 : 2.0;
                        const FastPMFloat * b = B + row.ind;
                        ptrdiff_t r;
                        for(r = 0; r < row.n; r ++) {
                            int m0 = signed_index(row.iabs[0] + r, G, 0);
                            double KK = (double) m0 * m0 + (double) m1 * m1 + (double) m2 * m2;
                            int lo = 0, hi = nbin + 1;
                            while(lo < hi) { int mid = (lo + hi) / 2; if(P->k2edges[mid] <= KK) lo = mid + 1; else hi = mid; }
                            int kb = lo - 1;
                            if(kb < 0 || kb >= nbin) continue;
                            FastPMFloat re = b[2 * r], im = b[2 * r + 1];   /* |B|^2 in FastPMFloat, as below */
                            ps[kb] += w * (re * re + im * im);
                            nm[kb] += w;
                        }
                    }
                } else
                for(; !pm_kiter_stop(&kiter); pm_kiter_next(&kiter)) {
                    int m0 = signed_index(kiter.iabs[0], G, 0), m1 = signed_index(kiter.iabs[1], G, 0), m2 = (int) kiter.iabs[2];
                    double KK = (double) m0 * m0 + (double) m1 * m1 + (double) m2 * m2;
                    int lo = 0, hi = nbin + 1;   /* kbin = searchsorted(k2edges, KK, 'right') - 1 */
                    while(lo < hi) { int mid = (lo + hi) / 2; if(P->k2edges[mid] <= KK) lo = mid + 1; else hi = mid; }
                    int kb = lo - 1;
                    if(kb < 0 || kb >= nbin) continue;
                    double w = (m2 == 0 || (G % 2 == 0 && m2 == G / 2)) ? 1.0 : 2.0;
                    ps[kb] += w * (B[kiter.ind] * B[kiter.ind] + B[kiter.ind + 1] * B[kiter.ind + 1]);
                    nm[kb] += w;
                }
            }
            {
                int t, jb;
                for(t = 1; t < nthf; t ++)
                    for(jb = 0; jb < nbin; jb ++) {
                        psum[jb] += psum[(size_t) t * nbin + jb];
                        nmod[jb] += nmod[(size_t) t * nbin + jb];
                    }
            }
            MPI_Allreduce(MPI_IN_PLACE, psum, nbin, MPI_DOUBLE, MPI_SUM, comm);
            MPI_Allreduce(MPI_IN_PLACE, nmod, nbin, MPI_DOUBLE, MPI_SUM, comm);
            int j;
            for(j = 0; j < nbin; j ++)
                if(fabs(nmod[j] - P->isize[j]) > 0.5)
                    fastpm_raise(-1, "halo_otf: mode count %g in bin %d differs from the table (%g)\n", nmod[j], j, P->isize[j]);
            double Vbox = L * L * L;
            double * Pk = malloc(sizeof(double) * nbin);
            for(j = 0; j < nbin; j ++) Pk[j] = psum[j] * Vbox / (P->isize[j] + P->tiny);
            int last = -1;
            for(j = 0; j < nbin; j ++) if(P->ktab[j] <= P->kmax_b1) last = j;
            double kmaxf = last < nbin / 2.0 ? last : nbin / 2.0;
            int kend = (int) ceil(kmaxf);
            int kmin = -1;
            for(j = 0; j < nbin; j ++) if(Pk[j] > 0) { kmin = j; break; }
            int b1ok = last >= 0 && kmin >= 0 && kmin < kmaxf;
            if(!b1ok) {
                fastpm_info("halo_otf: no P(k) bin with k <= kmax_b1 = %g (vahc_fast would fail); b1 = nan\n", P->kmax_b1);
                kmin = kend = 0;
            }
            double * cbin = calloc(nbin + 1, sizeof(double));
            double wsum = 0;
            for(j = kmin; j < kend; j ++) wsum += (Pk[j] > 0 ? P->isize[j] : 0) * (Pk[j] + P->tiny);
            for(j = kmin; j < kend; j ++) {
                double wt = (Pk[j] > 0 ? P->isize[j] : 0) * (Pk[j] + P->tiny) / wsum;
                cbin[j] = Vbox * wt / ((P->isize[j] + P->tiny) * (Pk[j] + P->tiny));
            }
#pragma omp parallel num_threads(nthf) if(nthf > 1)
            {
                PMKIter kiter;
                pm_kiter_init(pp, &kiter);
                if(pm_kiter_fast_axis(pp) == 0) {
                    PMKRow row;
                    while(pm_kiter_next_row(&kiter, &row)) {
                        int m1 = signed_index(row.iabs[1], G, 0), m2 = (int) row.iabs[2];
                        const FastPMFloat * b = B + row.ind;
                        FastPMFloat * x = work + row.ind;
                        ptrdiff_t r;
                        for(r = 0; r < row.n; r ++) {
                            int m0 = signed_index(row.iabs[0] + r, G, 0);
                            double KK = (double) m0 * m0 + (double) m1 * m1 + (double) m2 * m2;
                            int lo = 0, hi = nbin + 1;
                            while(lo < hi) { int mid = (lo + hi) / 2; if(P->k2edges[mid] <= KK) lo = mid + 1; else hi = mid; }
                            int kb = lo - 1;
                            double c = (kb >= 0 && kb < nbin) ? cbin[kb] : 0;
                            x[2 * r] = c * b[2 * r];
                            x[2 * r + 1] = c * b[2 * r + 1];
                        }
                    }
                } else
                for(; !pm_kiter_stop(&kiter); pm_kiter_next(&kiter)) {
                    int m0 = signed_index(kiter.iabs[0], G, 0), m1 = signed_index(kiter.iabs[1], G, 0), m2 = (int) kiter.iabs[2];
                    double KK = (double) m0 * m0 + (double) m1 * m1 + (double) m2 * m2;
                    int lo = 0, hi = nbin + 1;
                    while(lo < hi) { int mid = (lo + hi) / 2; if(P->k2edges[mid] <= KK) lo = mid + 1; else hi = mid; }
                    int kb = lo - 1;
                    double c = (kb >= 0 && kb < nbin) ? cbin[kb] : 0;
                    work[kiter.ind] = c * B[kiter.ind];
                    work[kiter.ind + 1] = c * B[kiter.ind + 1];
                }
            }
            pm_c2r(pp, work);
#pragma omp parallel for schedule(static) num_threads(nthf) if(nthf > 1)
            for(a = 0; a < nr; a ++) if(q[a].kind == 1) qb[a] = b1ok ? q[a].w * work[q[a].cell] : NAN;
            free(psum); free(nmod); free(Pk); free(cbin);
        }

        /* smoothed tensors at the NGP cells */
        double * K0 = malloc(sizeof(double) * G), * K1 = malloc(sizeof(double) * G), * K2 = malloc(sizeof(double) * G);
        /* sin(2 pi m / G) per axis index: the 3 sines per mode were most of the loop cost */
        double * S01 = malloc(sizeof(double) * G), * S2 = malloc(sizeof(double) * G);
        for(k = 0; k < G; k ++) {
            S01[k] = sin(2 * M_PI * signed_index(k, G, 0) / G);
            S2[k] = sin(2 * M_PI * signed_index(k, G, 1) / G);
        }
        double tf_fft = 0, tf_loop = 0, tf_read = 0, tf_t;
#define TF(acc) do { double _t = MPI_Wtime(); acc += _t - tf_t; tf_t = _t; } while(0)
        tf_t = MPI_Wtime();
        int sidx;
        /* grid per scale: pp_grid, or (halo_otf_coarse > 0) the smallest G / 2^j >= coarse_c L / R, read out
         * with 6-point Lagrange interpolation at the pp_grid NGP point; the Gaussian is < exp(-pi^2 c^2 / 2)
         * at the coarse Nyquist frequency, so only the interpolation differs (~1e-4 of the rms at c = 4) */
        int * Gs = malloc(sizeof(int) * nS);
        int gmin = 2 * (pp->Nproc[0] > pp->Nproc[1] ? pp->Nproc[0] : pp->Nproc[1]);
        if(gmin < 32) gmin = 32;
        double * Kall = malloc(sizeof(double) * G * nS);   /* vahc_fast 1-D kernel per scale */
        for(sidx = 0; sidx < nS; sidx ++) {
            double scale = sidx < P->n_rg ? P->rgtab[sidx] : (sidx == P->n_rg ? 2.0 : sidx == P->n_rg + 1 ? 3.0 : 5.0);
            double * Ks = Kall + (size_t) sidx * G;
            kernel1d(G, scale / L, Ks, nthf);
            Gs[sidx] = G;
            if(P->coarse_c > 0)
                while(Gs[sidx] % 2 == 0 && Gs[sidx] / 2 >= gmin && Gs[sidx] / 2 >= P->coarse_c * L / scale) {
                    /* the kernel is the DFT of a Gaussian wrapped in the box: when R is not << L it has a
                     * high-k floor, so test the dropped modes themselves */
                    int gt = Gs[sidx] / 2, j;
                    double tail = 0;
                    for(j = gt / 2; j <= G / 2; j ++) if(fabs(Ks[j]) > tail) tail = fabs(Ks[j]);
                    if(tail > 1e-7 * fabs(Ks[0])) break;
                    Gs[sidx] = gt;
                }
        }
        /* the 8 modes with every index 0 or G/2 (sin = 0): absent from the tidal trace, present in W * delta */
        double Bcorner[8] = {0};
        {
            int cc;
            for(cc = 0; cc < 8; cc ++) {
                ptrdiff_t ci[3] = { (cc & 1) ? G / 2 : 0, (cc & 2) ? G / 2 : 0, (cc & 4) ? G / 2 : 0 };
                int d, in = 1;
                ptrdiff_t off = 0;
                for(d = 0; d < 3; d ++) {
                    ptrdiff_t r = ci[d] - pp->ORegion.start[d];
                    if(r < 0 || r >= pp->ORegion.size[d]) in = 0;
                    off += r * pp->ORegion.strides[d];
                }
                if(in) Bcorner[cc] = B[2 * off];
            }
            MPI_Allreduce(MPI_IN_PLACE, Bcorner, 8, MPI_DOUBLE, MPI_SUM, comm);
        }
        double * Kcorner = calloc(nS * 2, sizeof(double));   /* K0[0], K0[G/2] per scale */
        int nfine = 0;
        FastPMFloat * BK = pm_alloc(pp);
        GhostFaces gf;
        if(P->field_grad) ghost_faces_alloc(pp, &gf);
        for(sidx = 0; sidx < nS; sidx ++) {
            double scale = sidx < P->n_rg ? P->rgtab[sidx] : (sidx == P->n_rg ? 2.0 : sidx == P->n_rg + 1 ? 3.0 : 5.0);
            (void) scale;
            memcpy(K0, Kall + (size_t) sidx * G, sizeof(double) * G);
            Kcorner[2 * sidx] = K0[0]; Kcorner[2 * sidx + 1] = K0[G / 2];
            if(Gs[sidx] != G) continue;
            nfine ++;
            memcpy(K1, K0, sizeof(double) * G);
            memcpy(K2, K0, sizeof(double) * G);
#pragma omp parallel num_threads(nthf) if(nthf > 1)
            kernel_product(pp, B, BK, K0, K1, K2);
            int hess = sidx >= nS - 2;   /* Hessian at 3 and 5 Mpc/h */
            int tsel;
            for(tsel = 0; tsel < (hess ? 2 : 1); tsel ++) {
                if(P->field_grad) {
                    /* g_j = c2r(i s_j BK / s^2) (tidal) or c2r(i s_j BK) (Hessian); its central difference along d,
                     * of symbol i s_d, is c2r(-s_d s_j BK / s^2), i.e. minus the tidal component (d, j), or the
                     * Hessian component (d, j). Components (j, d >= j): g_x gives xx, xy, xz (x and y faces), g_y
                     * gives yy, yz (y faces), g_z gives zz. */
                    int j;
                    for(j = 0; j < 3; j ++) {
#pragma omp parallel num_threads(nthf) if(nthf > 1)
                        {
                            PMKIter kiter;
                            pm_kiter_init(pp, &kiter);
                            if(pm_kiter_fast_axis(pp) == 0) {
                                /* rows along x (pmkrows.h): the loop below, mode by mode, with the same sums */
                                PMKRow row;
                                while(pm_kiter_next_row(&kiter, &row)) {
                                    const double * s0 = S01 + row.iabs[0];
                                    const double s1r = S01[row.iabs[1]], s2r = S2[row.iabs[2]];
                                    const FastPMFloat * b = BK + row.ind;
                                    FastPMFloat * x = work + row.ind;
                                    ptrdiff_t r;
                                    for(r = 0; r < row.n; r ++) {
                                        double s1 = s1r, s2 = s2r;
                                        ROW_OPAQUE(s1);
                                        ROW_OPAQUE(s2);
                                        double s[3] = { s0[r], s1, s2 };
                                        double f = s[j];
                                        if(tsel == 0) f /= (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + P->tiny);
                                        double re = b[2 * r], im = b[2 * r + 1];
                                        x[2 * r] = -f * im;
                                        x[2 * r + 1] = f * re;
                                    }
                                }
                            } else
                            for(; !pm_kiter_stop(&kiter); pm_kiter_next(&kiter)) {
                                double s[3] = { S01[kiter.iabs[0]], S01[kiter.iabs[1]], S2[kiter.iabs[2]] };
                                double f = s[j];
                                if(tsel == 0) f /= (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + P->tiny);
                                double re = BK[kiter.ind], im = BK[kiter.ind + 1];
                                work[kiter.ind] = -f * im;
                                work[kiter.ind + 1] = f * re;
                            }
                        }
                        TF(tf_loop);
                        pm_c2r(pp, work);
                        TF(tf_fft);
                        ghost_faces_fill(pp, work, j == 0, j <= 1, &gf);
#pragma omp parallel for schedule(static) num_threads(nthf) if(nthf > 1)
                        for(a = 0; a < nr; a ++) {
                            if(q[a].kind != 0) continue;
                            ptrdiff_t ix = q[a].ipos[0] - pp->IRegion.start[0], iy = q[a].ipos[1] - pp->IRegion.start[1],
                                      iz = q[a].ipos[2] - pp->IRegion.start[2];
                            int d;
                            for(d = j; d < 3; d ++) {
                                double v = central_diff(pp, work, &gf, ix, iy, iz, d);
                                int c = d == j ? j : (j == 0 ? 2 + d : 5);   /* xy 3, xz 4, yz 5 */
                                int slot = tsel == 0 ? sidx * 6 + c : nS * 6 + (sidx - (nS - 2)) * 6 + c;
                                qv[row0[a] * NF + slot] = tsel == 0 ? -v : v;
                            }
                        }
                        TF(tf_read);
                    }
                    continue;
                }
                int c;
                for(c = 0; c < 6; c ++) {
                    int c1 = c < 3 ? c : (c == 3 ? 0 : c == 4 ? 0 : 1);
                    int c2 = c < 3 ? c : (c == 3 ? 1 : c == 4 ? 2 : 2);
#pragma omp parallel num_threads(nthf) if(nthf > 1)
                    {
                        PMKIter kiter;
                        for(pm_kiter_init(pp, &kiter); !pm_kiter_stop(&kiter); pm_kiter_next(&kiter)) {
                            double s[3] = { S01[kiter.iabs[0]], S01[kiter.iabs[1]], S2[kiter.iabs[2]] };
                            double f = s[c1] * s[c2];
                            if(tsel == 0) f /= (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + P->tiny);
                            else f = -f;
                            work[kiter.ind] = BK[kiter.ind] * f;
                            work[kiter.ind + 1] = BK[kiter.ind + 1] * f;
                        }
                    }
                    TF(tf_loop);
                    pm_c2r(pp, work);
                    TF(tf_fft);
                    int slot = tsel == 0 ? sidx * 6 + c : nS * 6 + (sidx - (nS - 2)) * 6 + c;
#pragma omp parallel for schedule(static) num_threads(nthf) if(nthf > 1)
                    for(a = 0; a < nr; a ++) if(q[a].kind == 0) qv[row0[a] * NF + slot] = work[q[a].cell];
                    TF(tf_read);
                }
            }
            if(with_pot) {
                /* num = W * potgrid at the cell; den = nbar (1 + W * delta) is the tidal trace plus the corner
                 * modes (filled in at the halo owner) */
#pragma omp parallel num_threads(nthf) if(nthf > 1)
                kernel_product(pp, Bpot, work, K0, K1, K2);
                TF(tf_loop);
                pm_c2r(pp, work);
                TF(tf_fft);
#pragma omp parallel for schedule(static) num_threads(nthf) if(nthf > 1)
                for(a = 0; a < nr; a ++) if(q[a].kind == 0) qv[row0[a] * NF + nS * 6 + 12 + sidx] = work[q[a].cell];
                TF(tf_read);
            }
        }
        if(P->field_grad) ghost_faces_free(&gf);
        double tf_coarse = MPI_Wtime();
        /* coarse grids, largest first */
        int gc;
        for(gc = G / 2; gc >= gmin; gc /= 2) {
            int nsc = 0, nsl = 0;
            for(sidx = 0; sidx < nS; sidx ++) if(Gs[sidx] == gc) { nsc ++; nsl += 6 + (sidx >= nS - 2 ? 6 : 0) + (with_pot ? 1 : 0); }
            if(nsc == 0) continue;
            int fprev = ntfft > 1 ? pm_set_fft_threads(ntfft) : 0;
            PM * pc = fastpm_create_pm(gc, fastpm->config->NprocY, 1, L, comm);
            if(ntfft > 1) pm_set_fft_threads(fprev);
            KOwner ko;
            kowner_init(&ko, pc, comm);
            /* modes |m| < gc / 2 of B (and Bpot) to the coarse layout */
            typedef struct { int32_t i[3]; float b[4]; } KRec;
            size_t nk = 0;
            /* rows along x (pmkrows.h), skipping the rows outside the coarse cube; the modes in the same order */
            PMKIter kiter;
            PMKRow row;
            for(pm_kiter_init(pp, &kiter); pm_kiter_next_row(&kiter, &row); ) {
                int m1 = signed_index(row.iabs[1], G, 0), m2 = (int) row.iabs[2];
                if(!(abs(m1) < gc / 2 && m2 < gc / 2)) continue;
                ptrdiff_t r;
                for(r = 0; r < row.n; r ++) if(abs(signed_index(row.iabs[0] + r, G, 0)) < gc / 2) nk ++;
            }
            KRec * kr = malloc(sizeof(KRec) * (nk + 1));
            int * kd = malloc(sizeof(int) * (nk + 1));
            nk = 0;
            for(pm_kiter_init(pp, &kiter); pm_kiter_next_row(&kiter, &row); ) {
                int m1 = signed_index(row.iabs[1], G, 0), m2 = (int) row.iabs[2];
                if(!(abs(m1) < gc / 2 && m2 < gc / 2)) continue;
                ptrdiff_t r;
                for(r = 0; r < row.n; r ++) {
                    int m0 = signed_index(row.iabs[0] + r, G, 0);
                    if(!(abs(m0) < gc / 2)) continue;
                    ptrdiff_t ind = row.ind + 2 * r;
                    kr[nk].i[0] = (m0 + gc) % gc; kr[nk].i[1] = (m1 + gc) % gc; kr[nk].i[2] = m2;
                    kr[nk].b[0] = B[ind]; kr[nk].b[1] = B[ind + 1];
                    kr[nk].b[2] = with_pot ? Bpot[ind] : 0; kr[nk].b[3] = with_pot ? Bpot[ind + 1] : 0;
                    kd[nk] = kowner_rank(&ko, kr[nk].i);
                    nk ++;
                }
            }
            size_t nkr;
            KRec * kg = exchange(kr, kd, nk, sizeof(KRec), &nkr, comm);
            free(kr); free(kd);
            FastPMFloat * Bc = pm_alloc(pc);
            FastPMFloat * Bpc = with_pot ? pm_alloc(pc) : NULL;
            FastPMFloat * Wc = pm_alloc(pc);
            FastPMFloat * BKc = pm_alloc(pc);
            pm_clear(pc, Bc);
            if(Bpc) pm_clear(pc, Bpc);
            for(a = 0; a < nkr; a ++) {
                ptrdiff_t off = 0;
                int d;
                for(d = 0; d < 3; d ++) off += (kg[a].i[d] - pc->ORegion.start[d]) * pc->ORegion.strides[d];
                Bc[2 * off] = kg[a].b[0]; Bc[2 * off + 1] = kg[a].b[1];
                if(Bpc) { Bpc[2 * off] = kg[a].b[2]; Bpc[2 * off + 1] = kg[a].b[3]; }
            }
            free(kg);
            kowner_free(&ko);
            /* readout requests: each allowed halo to every rank holding part of its 6^3 stencil */
            typedef struct { int64_t hslot; int32_t src; int32_t i0[3]; double t[3]; } CReq;
            size_t ncq = 0, ccap = 4 * (size_t) nown + 16;
            CReq * cq = malloc(sizeof(CReq) * ccap);
            int * cqd = malloc(sizeof(int) * ccap);
            for(k = 0; k < nown; k ++) {
                if(!allowed[k]) continue;
                CReq r;
                int d, ranks[64], nrk = 0;
                r.hslot = k; r.src = ThisTask;
                for(d = 0; d < 3; d ++) {
                    int ig = (int) fmod(nearbyint(wrap(H[k].cen[d] + shift, L) * G / L), G);
                    double u = (double) ig * gc / G;
                    r.i0[d] = (int) floor(u);
                    r.t[d] = u - r.i0[d];
                }
                int jx, jy;
                for(jx = -2; jx <= 3; jx ++) for(jy = -2; jy <= 3; jy ++) {
                    if((r.t[0] == 0 && jx != 0) || (r.t[1] == 0 && jy != 0)) continue;
                    int ip[3] = { ((r.i0[0] + jx) % gc + gc) % gc, ((r.i0[1] + jy) % gc + gc) % gc, 0 };
                    int rk = pm_ipos_to_rank(pc, ip), e;
                    for(e = 0; e < nrk; e ++) if(ranks[e] == rk) break;
                    if(e == nrk && nrk < 64) ranks[nrk ++] = rk;
                }
                int e;
                for(e = 0; e < nrk; e ++) {
                    if(ncq == ccap) { ccap *= 2; cq = realloc(cq, sizeof(CReq) * ccap); cqd = realloc(cqd, sizeof(int) * ccap); }
                    cq[ncq] = r; cqd[ncq ++] = ranks[e];
                }
            }
            size_t ncr;
            CReq * cr = exchange(cq, cqd, ncq, sizeof(CReq), &ncr, comm);
            free(cq); free(cqd);
            float * cv = calloc((ncr + 1) * nsl, sizeof(float));
            double * K0c = malloc(sizeof(double) * gc), * K2c = malloc(sizeof(double) * (gc / 2 + 1));
            int jsl = 0;
            for(sidx = 0; sidx < nS; sidx ++) {
                if(Gs[sidx] != gc) continue;
                memcpy(K0, Kall + (size_t) sidx * G, sizeof(double) * G);
                int j;
                for(j = 0; j < gc; j ++) K0c[j] = K0[(signed_index(j, gc, 0) + G) % G];
                for(j = 0; j <= gc / 2; j ++) K2c[j] = K0[j];
#pragma omp parallel num_threads(nthf) if(nthf > 1)
                coarse_kernel_product(pc, gc, Bc, BKc, K0c, K2c);
                int hess = sidx >= nS - 2;
                int nfld = 6 * (hess ? 2 : 1) + (with_pot ? 1 : 0), fl;
                for(fl = 0; fl < nfld; fl ++) {
                    int tsel = fl < 6 ? 0 : (fl < 12 && hess ? 1 : 2), c = fl % 6;
                    if(tsel < 2) {
                        int c1 = c < 3 ? c : (c == 3 ? 0 : c == 4 ? 0 : 1);
                        int c2 = c < 3 ? c : (c == 3 ? 1 : c == 4 ? 2 : 2);
#pragma omp parallel num_threads(nthf) if(nthf > 1)
                        {
                            PMKIter kiter;
                            pm_kiter_init(pc, &kiter);
                            if(pm_kiter_fast_axis(pc) == 0) {
                                /* rows along x (pmkrows.h): the loop below, mode by mode, with the same sums */
                                PMKRow row;
                                while(pm_kiter_next_row(&kiter, &row)) {
                                    const double s1r = S01[(signed_index(row.iabs[1], gc, 0) + G) % G], s2r = S2[row.iabs[2]];
                                    const FastPMFloat * b = BKc + row.ind;
                                    FastPMFloat * x = Wc + row.ind;
                                    ptrdiff_t r;
                                    for(r = 0; r < row.n; r ++) {
                                        double s1 = s1r, s2 = s2r;
                                        ROW_OPAQUE(s1);
                                        ROW_OPAQUE(s2);
                                        double s[3] = { S01[(signed_index(row.iabs[0] + r, gc, 0) + G) % G], s1, s2 };
                                        double f = s[c1] * s[c2];
                                        if(tsel == 0) f /= (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + P->tiny);
                                        else f = -f;
                                        x[2 * r] = b[2 * r] * f;
                                        x[2 * r + 1] = b[2 * r + 1] * f;
                                    }
                                }
                            } else
                            for(; !pm_kiter_stop(&kiter); pm_kiter_next(&kiter)) {
                                int f0 = (signed_index(kiter.iabs[0], gc, 0) + G) % G, f1 = (signed_index(kiter.iabs[1], gc, 0) + G) % G;
                                double s[3] = { S01[f0], S01[f1], S2[kiter.iabs[2]] };
                                double f = s[c1] * s[c2];
                                if(tsel == 0) f /= (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + P->tiny);
                                else f = -f;
                                Wc[kiter.ind] = BKc[kiter.ind] * f;
                                Wc[kiter.ind + 1] = BKc[kiter.ind + 1] * f;
                            }
                        }
                    } else {
#pragma omp parallel num_threads(nthf) if(nthf > 1)
                        coarse_kernel_product(pc, gc, Bpc, Wc, K0c, K2c);
                    }
                    TF(tf_loop);
                    pm_c2r(pc, Wc);
                    TF(tf_fft);
#pragma omp parallel for schedule(dynamic, 64) num_threads(nthf) if(nthf > 1)
                    for(a = 0; a < ncr; a ++) {
                        double w[3][NLAG];
                        int d;
                        for(d = 0; d < 3; d ++) lagrange6(cr[a].t[d], w[d]);
                        double sum = 0;
                        int jx, jy, jz;
                        for(jx = 0; jx < NLAG; jx ++) {
                            if(w[0][jx] == 0) continue;
                            ptrdiff_t gx = ((cr[a].i0[0] + jx - 2) % gc + gc) % gc - pc->IRegion.start[0];
                            if(gx < 0 || gx >= pc->IRegion.size[0]) continue;
                            for(jy = 0; jy < NLAG; jy ++) {
                                if(w[1][jy] == 0) continue;
                                ptrdiff_t gy = ((cr[a].i0[1] + jy - 2) % gc + gc) % gc - pc->IRegion.start[1];
                                if(gy < 0 || gy >= pc->IRegion.size[1]) continue;
                                for(jz = 0; jz < NLAG; jz ++) {
                                    if(w[2][jz] == 0) continue;
                                    ptrdiff_t gz = ((cr[a].i0[2] + jz - 2) % gc + gc) % gc - pc->IRegion.start[2];
                                    if(gz < 0 || gz >= pc->IRegion.size[2]) continue;
                                    sum += w[0][jx] * w[1][jy] * w[2][jz] *
                                        Wc[gx * pc->IRegion.strides[0] + gy * pc->IRegion.strides[1] + gz * pc->IRegion.strides[2]];
                                }
                            }
                        }
                        cv[a * nsl + jsl + fl] = sum;
                    }
                    TF(tf_read);
                }
                jsl += nfld;
            }
            free(K0c); free(K2c);
            pm_free(pc, BKc);
            pm_free(pc, Wc);
            if(Bpc) pm_free(pc, Bpc);
            pm_free(pc, Bc);
            fastpm_free_pm(pc);
            /* partial sums back to the halo owners */
            size_t el = sizeof(int64_t) + sizeof(float) * nsl;
            char * rb = malloc(el * (ncr + 1));
            int * rd = malloc(sizeof(int) * (ncr + 1));
            for(a = 0; a < ncr; a ++) {
                memcpy(rb + a * el, &cr[a].hslot, 8);
                memcpy(rb + a * el + 8, cv + a * nsl, sizeof(float) * nsl);
                rd[a] = cr[a].src;
            }
            free(cr); free(cv);
            size_t m;
            char * got = exchange(rb, rd, ncr, el, &m, comm);
            free(rb); free(rd);
            /* slot map of this grid */
            int * slots = malloc(sizeof(int) * nsl);
            jsl = 0;
            for(sidx = 0; sidx < nS; sidx ++) {
                if(Gs[sidx] != gc) continue;
                int hess = sidx >= nS - 2, c;
                for(c = 0; c < 6; c ++) slots[jsl ++] = sidx * 6 + c;
                if(hess) for(c = 0; c < 6; c ++) slots[jsl ++] = nS * 6 + (sidx - (nS - 2)) * 6 + c;
                if(with_pot) slots[jsl ++] = nS * 6 + 12 + sidx;
            }
            for(a = 0; a < m; a ++) {
                int64_t hs;
                memcpy(&hs, got + a * el, 8);
                float * fv = (float *) (got + a * el + 8);
                for(jsl = 0; jsl < nsl; jsl ++) vals[hs * NF + slots[jsl]] += fv[jsl];
            }
            free(got); free(slots);
            fastpm_info("halo_otf: %d scales on a %d^3 grid (%zu stencil requests)\n", nsc, gc, ncr);
        }
        tf_coarse = MPI_Wtime() - tf_coarse;
        fastpm_info("halo_otf: fields: %d of %d scales on %d^3; kernels/filters %.2f s, c2r %.2f s, readout %.2f s, coarse grids %.2f s (rank 0)\n",
                    nfine, nS, G, tf_loop, tf_fft, tf_read, tf_coarse);
#undef TF
        pm_free(pp, BK);
        free(K0); free(K1); free(K2); free(S01); free(S2);
        if(Bpot) pm_free(pp, Bpot);
        pm_free(pp, B);
        pm_free(pp, work);

        /* answers back to the halo owners */
        typedef struct { int64_t hslot; double b; } BRep;
        int * rdest = malloc(sizeof(int) * (nr + 1));
        size_t nngp = 0, ncic = 0;
        for(a = 0; a < nr; a ++) { if(q[a].kind == 0) nngp ++; else ncic ++; }
        size_t el = sizeof(int64_t) + sizeof(float) * NF;
        char * rb = malloc(el * (nngp + 1));
        BRep * cb = malloc(sizeof(BRep) * (ncic + 1));
        int * cdest = malloc(sizeof(int) * (ncic + 1));
        size_t u = 0, v = 0;
        for(a = 0; a < nr; a ++) {
            if(q[a].kind == 0) {
                memcpy(rb + u * el, &q[a].hslot, 8);
                memcpy(rb + u * el + 8, qv + row0[a] * NF, sizeof(float) * NF);
                rdest[u ++] = q[a].src;
            } else {
                cb[v].hslot = q[a].hslot; cb[v].b = qb[a]; cdest[v ++] = q[a].src;
            }
        }
        free(q); free(qv); free(qb); free(row0);
        size_t m;
        char * got = exchange(rb, rdest, nngp, el, &m, comm);
        free(rb); free(rdest);
        for(a = 0; a < m; a ++) {
            int64_t hs;
            memcpy(&hs, got + a * el, 8);
            float * fv = (float *) (got + a * el + 8);
            int j;
            for(j = 0; j < NF; j ++) vals[hs * NF + j] += fv[j];   /* coarse-grid slots were added already */
        }
        free(got);
        BRep * gb = exchange(cb, cdest, ncic, sizeof(BRep), &m, comm);
        free(cb); free(cdest);
        for(a = 0; a < m; a ++) b1[gb[a].hslot] += gb[a].b;
        free(gb);
        if(with_pot) {
            /* W * delta at the NGP cell = tidal trace + the 8 modes with sin = 0 on every axis */
            for(k = 0; k < nown; k ++) {
                if(!allowed[k]) continue;
                int ig[3], d;
                for(d = 0; d < 3; d ++) ig[d] = (int) fmod(nearbyint(wrap(H[k].cen[d] + shift, L) * G / L), G);
                float * vv = vals + (size_t) k * NF;
                for(sidx = 0; sidx < nS; sidx ++) {
                    double den = (double) vv[sidx * 6] + vv[sidx * 6 + 1] + vv[sidx * 6 + 2];
                    int cc;
                    for(cc = 0; cc < 8; cc ++) {
                        double Kc = 1;
                        int sg = 0;
                        for(d = 0; d < 3; d ++) { int bit = (cc >> d) & 1; Kc *= Kcorner[2 * sidx + bit]; if(bit) sg += ig[d]; }
                        den += Bcorner[cc] * Kc * ((sg & 1) ? -1 : 1);
                    }
                    vv[nS * 6 + 12 + nS + sidx] = den;
                }
            }
        }
        free(Gs); free(Kcorner); free(Kall);
    }
#ifdef _OPENMP
    if(ntfft > 1) omp_set_num_threads(omp_prev);
#endif
    fastpm_free_pm(pp);
    LAP(5);
    otf_mem(comm, snap, "fields");

    /* ---------------- 6. tables */
    otf_tio = 0;
    char path[2048];
    {
        Col cols[] = {
            {"haloID", 'q'}, {"Nfof", 'q'}, {"x", 'f'}, {"y", 'f'}, {"z", 'f'}, {"vx", 'f'}, {"vy", 'f'}, {"vz", 'f'},
            {"x_cm", 'f'}, {"y_cm", 'f'}, {"z_cm", 'f'}, {"vx_fof", 'f'}, {"vy_fof", 'f'}, {"vz_fof", 'f'},
            {"Mfof", 'f'}, {"M200b", 'f'}, {"R200b", 'f'}, {"Mvir", 'f'}, {"Rvir", 'f'}, {"M200c", 'f'}, {"R200c", 'f'},
            {"M500c", 'f'}, {"R500c", 'f'}, {"Vmax", 'f'}, {"Rvmax", 'f'}, {"rs", 'f'}, {"phi_min", 'f'},
            {"prog_haloID", 'q'}, {"prog_nshared", 'q'}, {"n_prog", 'q'}, {"flags", 'q'}, {"pid", 'q'}, {"upid", 'q'},
            {"M2500c", 'f'}, {"R2500c", 'f'}, {"vrms", 'f'}, {"Xoff", 'f'}, {"Voff", 'f'}, {"Jx", 'f'}, {"Jy", 'f'}, {"Jz", 'f'},
            {"Halfmass_Radius", 'f'} };
        int ncol = sizeof(cols) / sizeof(cols[0]);
        size_t rs = 0;
        int c;
        for(c = 0; c < ncol; c ++) rs += cols[c].type == 'q' ? 8 : 4;
        char * rows = malloc(rs * (nown + 1));
        for(k = 0; k < nown; k ++) {
            OTFHalo * h = &H[k];
            char * b = rows + k * rs;
            b = put_q(b, ((int64_t) snap << 32) | h->g);
            b = put_q(b, h->length);
            int d;
            for(d = 0; d < 3; d ++) b = put_f(b, wrap(h->cen[d] + shift, L));
            for(d = 0; d < 3; d ++) b = put_f(b, h->vel[d]);
            for(d = 0; d < 3; d ++) b = put_f(b, wrap(h->xcm[d] + shift, L));
            for(d = 0; d < 3; d ++) b = put_f(b, h->vfof[d]);
            b = put_f(b, h->length * mp);
            b = put_f(b, h->m200b); b = put_f(b, h->r200b * 1000);
            b = put_f(b, h->mvir); b = put_f(b, h->rvir * 1000);
            b = put_f(b, h->m200c); b = put_f(b, h->r200c * 1000);
            b = put_f(b, h->m500c); b = put_f(b, h->r500c * 1000);
            b = put_f(b, h->vmax); b = put_f(b, h->rvmax * 1000); b = put_f(b, h->rs * 1000);
            b = put_f(b, h->phimin < DBL_MAX ? h->phimin * C_KMS * C_KMS : NAN);
            b = put_q(b, h->prog); b = put_q(b, h->prog_n); b = put_q(b, h->nprog); b = put_q(b, h->flags);
            b = put_q(b, h->pid >= 0 ? ((int64_t) snap << 32) | h->pid : -1);
            b = put_q(b, h->upid >= 0 ? ((int64_t) snap << 32) | h->upid : -1);
            b = put_f(b, h->m2500c); b = put_f(b, h->r2500c * 1000);
            b = put_f(b, h->vrms); b = put_f(b, h->xoff * 1000); b = put_f(b, h->voff);
            b = put_f(b, h->J[0]); b = put_f(b, h->J[1]); b = put_f(b, h->J[2]);
            b = put_f(b, h->rhalf * 1000);
        }
        char header[4096];
        snprintf(header, sizeof header,
            "# FastPM on-the-fly halos: FOF b = %g (>= %d particles), centre = shrinking sphere over members (from the FOF centre of mass to < max(%d, Nfof/100) members), phi_min = lowest particle potential in the group, "
            "spherical overdensity around the centre; a = %.6f, z = %.6f, particle mass %.6g Msun/h; positions Mpc/h (pkdgrav3 frame), "
            "velocities km/s, masses Msun/h, radii kpc/h comoving; prog = main progenitor at the previous output; pid/upid = least/most massive halo whose Rvir holds the centre (Rockstar host rule), -1 for hosts; "
            "within Rvir as Rockstar but all particles (no unbinding): vrms about the mean velocity, Xoff (kpc/h) / Voff = offset of the mean position / velocity from the centre / core velocity (vx, vy, vz: within 0.1 Rvir), "
            "J = m a sum dx x (v - v_core) in Msun/h Mpc/h km/s (physical), Halfmass_Radius (kpc/h) holding half the particles\n#",
            P->ll, P->nmin, SHRINK_NMIN, aout, zout, mp);
        size_t hl = strlen(header);
        for(c = 0; c < ncol; c ++) hl += snprintf(header + hl, sizeof header - hl, " %s", cols[c].name);
        snprintf(header + hl, sizeof header - hl, "\n");
        snprintf(path, sizeof path, "%s/out_%d.fofso", P->prefix, snap);
        write_table(path, header, cols, ncol, rows, nown, comm);
        free(rows);
    }
    if(nlinks > 0 || S->have_prev) {
        Col cols[] = { {"prog_haloID", 'q'}, {"desc_haloID", 'q'}, {"nshared", 'q'}, {"is_main_desc", 'q'} };
        char * rows = malloc(32 * (nlinks + 1));
        size_t a;
        for(a = 0; a < nlinks; a ++) {
            char * b = rows + 32 * a;
            b = put_q(b, links[a].prev); b = put_q(b, links[a].desc); b = put_q(b, links[a].n); b = put_q(b, links[a].main);
        }
        char header[512];
        snprintf(header, sizeof header,
            "# FastPM on-the-fly merger links: particles of halo prog_haloID (previous output) in halo desc_haloID "
            "(output %d); is_main_desc = 1 for the descendant receiving most of them\n# prog_haloID desc_haloID nshared is_main_desc\n", snap);
        snprintf(path, sizeof path, "%s/out_%d.links", P->prefix, snap);
        write_table(path, header, cols, 4, rows, nlinks, comm);
        free(rows);
    }
    free(links);

    if(P->vahc) {
        double lgrg[64];
        int j;
        for(j = 0; j < P->n_rg; j ++) lgrg[j] = log10(P->rgtab[j]);
        int ns;
        /* .vahc */
        Col * cols = malloc(sizeof(Col) * 64);
        int nc = 0;
        strcpy(cols[nc].name, "haloID"); cols[nc ++].type = 'q';
        for(ns = 0; ns < NSTR; ns ++) for(j = 1; j <= 3; j ++) { sprintf(cols[nc].name, "lam%d_%s", j, SCALE_STR[ns]); cols[nc ++].type = 'f'; }
        for(ns = NSTR - 2; ns < NSTR; ns ++) for(j = 1; j <= 3; j ++) { sprintf(cols[nc].name, "lamH%d_%s", j, SCALE_STR[ns]); cols[nc ++].type = 'f'; }
        strcpy(cols[nc].name, "b1"); cols[nc ++].type = 'f';
        size_t rs = 8 + 4 * (nc - 1);
        char * rows = malloc(rs * (nown + 1));
        /* .tens */
        size_t rst = 8 + 4 * 6 * NSTR;
        char * rowt = malloc(rst * (nown + 1));
        /* .vpot */
        size_t rsp = 8 + (8 + 4) * NSPH + 4 * NSTR;
        char * rowp = malloc(rsp * (nown + 1));
        double * lam = malloc(sizeof(double) * 3 * nS);
        double * fp = malloc(sizeof(double) * nS);
        for(k = 0; k < nown; k ++) {
            OTFHalo * h = &H[k];
            float * V = vals + (size_t) k * NF;
            int64_t id = ((int64_t) snap << 32) | h->g;
            char * b = put_q(rows + k * rs, id);
            char * bt = put_q(rowt + k * rst, id);
            char * bp = put_q(rowp + k * rsp, id);
            double lgRG[NRSTR];
            for(ns = 0; ns < NRSTR; ns ++)
                lgRG[ns] = log10((ns + 1) * P->rg_norm * cbrt((h->m200b / P->m_norm) * (P->om_def / P->Om)));
            if(allowed[k]) {
                int sidx;
                for(sidx = 0; sidx < nS; sidx ++) {
                    double cc[6];
                    for(j = 0; j < 6; j ++) cc[j] = V[sidx * 6 + j];
                    eig3(cc, lam + 3 * sidx);
                }
            }
            /* eigenvalues per scale string */
            for(ns = 0; ns < NSTR; ns ++) for(j = 0; j < 3; j ++) {
                double v = 0;
                if(allowed[k]) {
                    if(ns < NRSTR) {
                        int sidx;
                        for(sidx = 0; sidx < P->n_rg; sidx ++) fp[sidx] = lam[3 * sidx + j];
                        v = interp_row(lgRG[ns], lgrg, fp, P->n_rg);
                    } else v = lam[3 * (P->n_rg + ns - NRSTR) + j];
                }
                b = put_f(b, v);
            }
            for(ns = 0; ns < 2; ns ++) {
                double cc[6], e[3] = {0, 0, 0};
                if(allowed[k]) { for(j = 0; j < 6; j ++) cc[j] = V[nS * 6 + ns * 6 + j]; eig3(cc, e); }
                for(j = 0; j < 3; j ++) b = put_f(b, e[j]);
            }
            b = put_f(b, b1[k]);
            /* tensor components per scale string */
            for(ns = 0; ns < NSTR; ns ++) for(j = 0; j < 6; j ++) {
                double v = 0;
                if(allowed[k]) {
                    if(ns < NRSTR) {
                        int sidx;
                        for(sidx = 0; sidx < P->n_rg; sidx ++) fp[sidx] = V[sidx * 6 + j];
                        v = interp_row(lgRG[ns], lgrg, fp, P->n_rg);
                    } else v = V[(P->n_rg + ns - NRSTR) * 6 + j];
                }
                bt = put_f(bt, v);
            }
            /* potential */
            for(j = 0; j < NSPH; j ++) { bp = put_q(bp, h->nsph[j]); bp = put_f(bp, h->phisph[j]); }
            for(ns = 0; ns < NSTR; ns ++) {
                double v = NAN;
                if(allowed[k] && with_pot) {
                    int sidx;
                    for(sidx = 0; sidx < nS; sidx ++) {
                        double num = V[nS * 6 + 12 + sidx];
                        double den = Ntot / ((double) G * G * G) * (1.0 + V[nS * 6 + 12 + nS + sidx]);
                        fp[sidx] = den > 0 ? num / den : NAN;
                    }
                    v = ns < NRSTR ? interp_row(lgRG[ns], lgrg, fp, P->n_rg) : fp[P->n_rg + ns - NRSTR];
                }
                bp = put_f(bp, v);
            }
        }
        char header[4096];
        size_t hl = snprintf(header, sizeof header, "# Value added halo catalog. All quantities computed on %d^3 grid\n# haloID", G);
        for(j = 1; j < nc; j ++) hl += snprintf(header + hl, sizeof header - hl, " %s", cols[j].name);
        snprintf(header + hl, sizeof header - hl, "\n");
        snprintf(path, sizeof path, "%s/out_%d.vahc", P->prefix, snap);
        write_table(path, header, cols, nc, rows, nown, comm);

        nc = 0;
        strcpy(cols[nc].name, "haloID"); cols[nc ++].type = 'q';
        const char * cn[6] = {"11", "22", "33", "12", "13", "23"};
        for(ns = 0; ns < NSTR; ns ++) for(j = 0; j < 6; j ++) { sprintf(cols[nc].name, "tens%s_%s", cn[j], SCALE_STR[ns]); cols[nc ++].type = 'f'; }
        hl = snprintf(header, sizeof header, "# Value added halo catalog. All quantities computed on %d^3 grid\n# haloID", G);
        for(j = 1; j < nc; j ++) hl += snprintf(header + hl, sizeof header - hl, " %s", cols[j].name);
        snprintf(header + hl, sizeof header - hl, "\n");
        if(P->tens) {
            snprintf(path, sizeof path, "%s/out_%d.tens", P->prefix, snap);
            write_table(path, header, cols, nc, rowt, nown, comm);
        }

        if(with_pot) {
            nc = 0;
            strcpy(cols[nc].name, "haloID"); cols[nc ++].type = 'q';
            for(j = 0; j < NSPH; j ++) {
                sprintf(cols[nc].name, "Np_%s", SPH_STR[j]); cols[nc ++].type = 'q';
                sprintf(cols[nc].name, "phi_%s", SPH_STR[j]); cols[nc ++].type = 'f';
            }
            for(ns = 0; ns < NSTR; ns ++) { sprintf(cols[nc].name, "phi_%s", SCALE_STR[ns]); cols[nc ++].type = 'f'; }
            hl = snprintf(header, sizeof header,
                "# Mean fastpm particle potential around halos, (km/s)^2, self term 0 (km/s)^2 removed; Np_*/phi_* within rs, "
                "R200b, 0.5/1/1.5 Rvir (spheres), phi_<scale> Gaussian-weighted on %d^3 grid (vahc_fast.py)\n# haloID ", G);
            for(j = 0; j < NSPH; j ++) hl += snprintf(header + hl, sizeof header - hl, "Np_%s phi_%s ", SPH_STR[j], SPH_STR[j]);
            for(ns = 0; ns < NSTR; ns ++) hl += snprintf(header + hl, sizeof header - hl, "%sphi_%s", ns ? " " : "", SCALE_STR[ns]);
            hl += snprintf(header + hl, sizeof header - hl, "\n# self_term_kms2 = 0 ; R200b from M200b with rho_m = Om * %.9g (Msun/h)/(Mpc/h)^3 ; nan = undefined\n", RHO_CRIT);
            snprintf(path, sizeof path, "%s/out_%d.vpot", P->prefix, snap);
            write_table(path, header, cols, nc, rowp, nown, comm);
        }
        free(rows); free(rowt); free(rowp); free(lam); free(fp); free(cols);
    }
    if(p->hprev) {
        int sl = snap & 3;
        free(S->lite[sl]);
        S->lite[sl] = malloc(sizeof(OTFLite) * (nown + 1));
        for(k = 0; k < nown; k ++) {
            OTFLite * o = &S->lite[sl][k];
            memcpy(o->x, H[k].cen, sizeof o->x);
            memcpy(o->v, H[k].vel, sizeof o->v);
            o->m = H[k].length * mp;
            o->r = H[k].r200b > 0 ? H[k].r200b : cbrt(3 * o->m / (4 * M_PI * 200 * P->Om * RHO_CRIT));
        }
    }
    free(vals); free(b1); free(allowed); free(H); free(offs);
    LAP(6);
    otf_mem(comm, snap, "write");
    {   /* the write step: the tables' files (write_table: open, write, close) and the rest (rows, eigenvalues) */
        double v[2] = {otf_tio, tim[6]}, mx[2], sm[2];
        MPI_Allreduce(v, mx, 2, MPI_DOUBLE, MPI_MAX, comm);
        MPI_Allreduce(v, sm, 2, MPI_DOUBLE, MPI_SUM, comm);
        fastpm_info("halo_otf write timers (s, max/mean over ranks): files %.2f/%.2f, the step %.2f/%.2f\n",
                    mx[0], sm[0] / NTask, mx[1], sm[1] / NTask);
    }
    fastpm_info("halo_otf snap %d (z = %.4f): %ld halos; time fof+ids %.2f links %.2f centre %.2f SO %.2f spheres %.2f "
                "fields %.2f write %.2f total %.2f s\n", snap, zout, (long) ntot, tim[0], tim[1], tim[2], tim[3], tim[4],
                tim[5], tim[6], MPI_Wtime() - t0);
    {   /* the largest exchange over ranks, with its source line */
        struct { double v; int i; } in[2], out[2];
        int k2;
        for(k2 = 0; k2 < 2; k2 ++) { in[k2].v = exch_max[k2]; in[k2].i = exch_line[k2]; }
        MPI_Allreduce(in, out, 2, MPI_DOUBLE_INT, MPI_MAXLOC, comm);
        /* MAXLOC returns the line of the first rank with the maximum: lines, not ranks, are what is needed */
        fastpm_info("halo_otf snap %d: largest exchange per rank %.3f GB sent (line %d), %.3f GB received (line %d)\n",
                snap, out[0].v / 1e9, out[0].i, out[1].v / 1e9, out[1].i);
    }
#undef LAP
}
