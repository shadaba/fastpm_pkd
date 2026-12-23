/* Compressed snapshot output in pkdgrav3's snapcomp (.pkc) format, so that FastPM outputs can go
 * through the Sahyadri halo pipeline (Rockstar reading .pkc, consistent-trees, value added, FITS)
 * unchanged. Format: pkdgrav3 docs/snapcomp_format.md (version 3); encoder: src/snapcomp/ (copied from
 * pkdgrav3 io/snapcomp, commit 10a9b1f4).
 *
 * Particles are written in pkdgrav3's frame: position = FastPM position + 0.5 L/N (pkdgrav3 lattice at
 * (i + 0.5) L/N), ID = ix + N (iy + N iz) (FastPM: iz + N (iy + N ix)), velocity = peculiar km/s (FastPM's
 * own unit). With matched ICs (pkdgrav3_seed) particle IDs then agree between the two codes.
 *
 * Each MPI rank writes one file per subsample, <prefix>.s<pct>.<rank>.pkc; the caller writes <prefix>.done
 * once all ranks are done (as pkdgrav3 does). OpenMP threads encode blocks in parallel.
 *
 * File names: <pct> is the percent with two digits when it is a whole number (s01, s25: pkdgrav3's names), else
 * the percent with the decimal point written as 'p' (0.1 -> s0p1, 99.2 -> s99p2). Readers identify a file by the
 * header (subsample index and percents), not by its name. With n_write < n_subsamples only the leading n_write
 * subsamples are written (e.g. percents {0.1, 0.2, 0.5, 99.2} and n_write = 3: 0.8% of the particles in three
 * files); the header still lists every percent, so membership stays a function of the ID alone.
 */
#ifndef FASTPM_PKCWRITE_H
#define FASTPM_PKCWRITE_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char * prefix;      /* e.g. "out/snap.02126" */
    uint64_t step;            /* step number stored in the header */
    uint64_t lattice_n;       /* N (particles per side) */
    uint64_t n_total;         /* N^3 */
    double boxsize;           /* Mpc/h */
    double a;                 /* scale factor of the snapshot */
    double omega_m, omega_l, h, omega_b, sigma8, n_s;
    double pos_step_kpch;     /* requested position quantum (kpc/h); pkdgrav3 default 1.95 */
    double vel_step_kms;      /* velocity quantum (km/s); pkdgrav3 default 2.44 */
    int n_subsamples;
    double percents[16];      /* must sum to 100 */
    int n_write;              /* write only subsamples 0 .. n_write - 1; <= 0 or >= n_subsamples: all */
    uint64_t subsample_seed;
    uint32_t block_size;      /* particles per block; pkdgrav3 default 65536 */
    int zstd_level;           /* pkdgrav3 default 3 */
    const char * info;        /* JSON text stored in the header (at most 3711 characters) */
    /* pkdgrav3 header conventions; 0 keeps FastPM's own (time = a, vel_to_kms = 1, pivot = 0):
     * time_code: pkdgrav3 code time of the snapshot; vel_to_kms: pkdgrav3 code velocity -> km/s, the velocities
     * are divided by it before encoding (the decoded V * vel_step is km/s either way); pivot in 1/Mpc */
    double time_code;
    double vel_to_kms;
    double pivot;
    /* potential (format v3 optional block): stored if pot_step_kms2 > 0 and pot != NULL. pot * pot_scale in (km/s)^2;
     * stored as (pot * pot_scale + pot_offset_kms2) / pot_to_kms2 in the header's unit (pkdgrav3 code unit, so that readers'
     * self-term formula -(105/64) m/eps * pot_to_kms2 gives pot_offset_kms2 back) */
    double pot_step_kms2;
    double pot_scale;
    double pot_to_kms2;
    double pot_offset_kms2;
} FastPMPkcParams;

typedef struct {
    uint64_t nbytes;          /* bytes written by this rank */
    uint64_t nwritten;        /* particles written by this rank */
    uint64_t nseen;           /* particles of this rank (written or not) */
    double t_encode, t_write; /* summed over threads, s */
    double t_wall;            /* wall time of the call, s */
} FastPMPkcStats;

/* Write the np local particles (FastPM frame and IDs; x in Mpc/h, v peculiar km/s) of this rank.
 * x is double[np][3], or float[np][3] if x_is_float (FASTPM_POS_PRECISION=32 builds).
 * Returns 0 on success, nonzero on error (message in errbuf). */
/* The ".s<pct>" part of the file name of a subsample percent (see above); buf of at least 32 bytes. */
void fastpm_pkc_suffix(double percent, char * buf, size_t len);

int fastpm_pkc_write(const FastPMPkcParams * par, int rank, int nranks,
                     size_t np, const void * x, int x_is_float, const float (*v)[3], const uint64_t * id,
                     const float * pot, FastPMPkcStats * stats, char * errbuf, size_t errlen);

#ifdef __cplusplus
}
#endif
#endif
