# FastPM for the Sahyadri simulations

This is the `pkdgrav3-ic` branch of `shadaba/fastpm_pkd`, a fork of [FastPM](https://github.com/fastpm/fastpm). It
runs the Sahyadri production box from the same initial conditions as the pkdgrav3 production runs. The box is
L = 200 Mpc/h with 2048³ particles and 101 outputs from z = 12 to 0. It finds halos during the run and writes particle
subsamples and halo tables in the production formats, with halo masses calibrated to pkdgrav3.

- Upstream FastPM's README: `README.rst`.
- Working notes with every test and measurement: `pkdcompare/notes/notes.tex` (built as `notes.pdf`). Section
  labels such as `sec:kdfast` below refer to it.
- Tools, job scripts, calibrations and results: `pkdcompare/` (`pkdcompare/README.md`).

## At a glance

The current build is `bin/v50` (commit `1e28ac9`). The figures are for the r3 initial conditions (seed 63048) on one
pawna node with 192 cores and 755 GiB, PBS job 2540271 on 2026-12-31.

| | FastPM, this branch | pkdgrav3 production |
|---|---|---|
| Wall time for 101 outputs | 5.60 h (20,161 s) | 260 h, in three jobs |
| Core-hours | 1,075, halos included | ~49,900, plus ~6,600 for the halo chain |
| Halo finding | during the run: FOF, host split, SO, merger links, value-added fields | Rockstar, vahc, consistent-trees and tables after the run |
| Peak memory | 737.8 GB PSS; at least 16.0 GiB of the node free | ~746 GB PSS |
| Output | 683 GB of particle subsamples and halo files, then ~374 GB of Parquet tables | |

- **Cost:** a FastPM run takes about 46 times fewer core-hours than pkdgrav3 alone. Turning its halo files into
  calibrated Parquet tables takes about another hour on the node (62 min in job 2540271). Counted against
  pkdgrav3's halo chain, that makes it about 44 times cheaper.
- **The whole job** held the node for 8.24 h (1,582 core-hours). After FastPM it copied the outputs to NFS
  (25 min), converted the tables (62 min), copied them to NFS (29 min) and compared them with pkdgrav3 (38 min).
  Without the comparisons, which production does not need, that is 7.6 h (1,460 core-hours), 39 times fewer than
  pkdgrav3 with its halo chain. The copies need few cores and could run in a separate small job.
- **Against the previous build:** the previous production-scale run (job 2540159, `bin/v24j`, 2026-12-29) took
  13.29 h. v50 is 2.4 times faster and gives the same halos up to rounding noise.

## What this branch adds to FastPM

### Initial conditions identical to pkdgrav3's

- **The option:** `pkdgrav3_seed = <iSeed>` draws pkdgrav3's white noise exactly (`libfastpm/pkdgrav3_noise.c`,
  `libfastpm/pkd_rngstream.c`).
  - It uses the MRG32k3a RngStream, with one stream per (ky, kz) pencil and Marsaglia polar pairs in float.
  - The precision is plain, as in pkdgrav3's build.
- **Settings it is used with:**
  - `read_powerspectrum` = the CLASS P(k) at z = 49;
  - `linear_density_redshift = 49` and `T_cmb = 0`;
  - `kernel_type = "1_4_DIFF0"`;
  - 2LPT, as in production.
- **Check at 128³ against the production pkdgrav3 binary:**
  - displacement correlation 0.999996;
  - rms difference 0.34% of the rms displacement;
  - power equal to ~10⁻⁷ up to the axis Nyquist frequency;
  - identical for any number of ranks and threads (`sec:ic`).
- **Frames:** pkdgrav3's position is FastPM's plus L/2N. Particle IDs are ix + N(iy + N iz) in pkdgrav3 and
  iz + N(iy + N ix) in FastPM.

### A 2048³ run that fits in one node

The memory work is in `sec:lean`, `sec:mem` and `sec:trim`.

- **Lean particles:** the build flag `-DFASTPM_POS_PRECISION=32` stores positions as floats, and `lean_store = true`
  drops the columns this configuration does not use. A particle costs 52 B with the potential and the halo-link
  column, 447 GB at 2048³.
- **Slots that cost nothing until written:** with `store_trim_slack = 0`, `np_alloc_factor = 3` reserves address
  space, and pages beyond the particles a rank actually holds go back to the system after each decomposition.
- **One mesh field per force:** with `force_realspace_gradient = true`, the acceleration comes from a real-space
  four-point gradient folded into the readout. That is the `1_4` kernel's operator, so the result is the same up to
  rounding. It needs one inverse FFT per force instead of three.
- **No heap growth (v50, `libfastpm/memory.c`):** small 64-byte-aligned blocks are allocated without glibc's heap
  fragmentation. v44–v49 held 0.4–0.6 GB more at 512³, an estimated 4 GB at 2048³.
- **Result at 2048³:** the force step on the 4096³ mesh is the peak, 737.8 GB PSS. At least 16.0 GiB of the node
  stays free. The halo stages keep at least 44 GiB free.
  - The v24j run kept 17.8 GiB free at its tightest point, though at 512³ v50 uses no more memory than v24j at any
    stage. The 1.8 GiB difference at 2048³ is not explained yet.

### Output in the production formats

- **Particles:** `.pkc` files are written directly (`src/pkcwrite.cxx`; `write_pkc`, `pkc_steps`). Every output has
  three subsample files of 0.1, 0.2 and 0.5% of the particles, 0.8% in all (`pkc_subsamples`, `pkc_write_percent`).
  - The subsamples use pkdgrav3's ID hash and seed, so every FastPM subsample particle is in pkdgrav3's file of the
    same name.
  - The potential is stored at z ≤ 0.5, as in production (`compute_potential`, `pkc_pot_step`, `pkc_pot_maxz`).
- **Halos:** each output gets `out_<snap>.fofso`, `.links`, `.vahc`, `.tens` and `.vpot` (z ≤ 0.5 only) in the
  production binary table format.
- **Tables:** `pkdcompare/tools/otf_to_parquet.py` writes the production Parquet tables (basic, extended, vahc,
  tens) with production's column names, order, dtypes and encodings.
  - `Mvir` is the calibrated mass, and `Mvir_fastpm` keeps FastPM's own.
  - The merger-history and tree columns are computed as consistent-trees does.
  - Columns FastPM cannot provide are NaN or −1.
- **Documentation:** `pkdcompare/notes/fastpm_outputs.md` (what a run saves and how to read it) and
  `pkdcompare/notes/fastpm_halo_data_model.md` (every column).

### Halos found during the run (`halo_otf`)

At every output, `src/halo_otf.c` (`sec:halos`) runs these steps:

1. **FOF:** b = 0.2, at least 20 particles.
2. **Host split** (`halo_otf_split_ll = 0.1`, `sec:split`): a second FOF at b = 0.1 finds each group's dense cores. A
   core outside the virial radius of every bigger core becomes a host of its own; the rest stay subhalos.
   Production uses the "ysl15" options (`sec:psplit`, `sec:r3ysl`):
   - `halo_otf_so_excl = true`: SO masses count only the halo's own particles, as Rockstar's production setting
     does;
   - `halo_otf_split_rout = 1.5` and `halo_otf_split_rsym = true`: the split hosts' outskirts in comparable units
     (`sec:rsym`);
   - `halo_otf_split_so = 1.0`: cores tested against the main halo's SO radius;
   - `halo_otf_split_ll2 = 0.07`: cores holding two denser cores are cut into fragments.
3. **Centre:** a shrinking sphere over the members.
4. **SO quantities:**
   - masses M200b, Mvir (Bryan & Norman), M200c, M500c and M2500c, with their radii;
   - Vmax, rs (Klypin) and the moments within Rvir.
5. **Merger links** to the previous output: the descendant, and the main progenitor.
6. **Value-added fields**, as production's `vahc_fast.py`, on the production 1024³ grid:
   - density and potential;
   - tidal tensors and Hessians at the production smoothing scales, per halo;
   - the per-halo linear bias b1;
   - mean potentials (`.vpot`).

### Speed

The details are in `sec:threads`, `sec:fields` and `sec:kdfast`. Each build is checked at 64³ on the laptop and at
512³ on pawna (`pkdcompare/jobs/threads/job_build.pbs`, `pkdcompare/jobs/kdfast/job_kdfast512.pbs`).

- **Exact changes:** the changes to FOF, SO, the links and the threads are exact. Each build writes the same files
  as the one before, for any number of threads. The first threaded FOF (v24b) differs from FastPM's serial FOF in at
  most 3 halos per output, by 1–4 particles.
- **Changes that round differently:** four changes agree with the old code only to rounding:
  - the one-pass force readout;
  - the gradient tidal tensors, within 3.3 × 10⁻⁵ of a column's rms;
  - the coarse grids, within 2 × 10⁻⁴;
  - the optimised FFTW.

  Their halos match the old ones at the rounding noise floor.

The changes:

- **FOF on threads:**
  - slab FOF with a boundary stitch and canonical roots (`libfastpm/fof_slabs.c`);
  - a kd-tree kernel on compact copies of each slab (`libfastpm/fof_kdfast.c`, `libfastpm/fof_kdslab.c`), 7–9 times
    faster than the kd-tree FOF it replaces;
  - the node's threads shared among the ranks by measured cost (`libfastpm/fof_shares.c`);
  - the thread budget is `halo_otf_fof_cores`, 384 for 192 cores.
- **The rest of the halo finder:** SO and the serial set-up loops run on threads, and the links use a radix sort
  (`src/otf_radix.h`).
- **Force:** the readout runs on threads (`force_readout_cores = 384`), P(k) is computed by rows
  (`libfastpm/pmkrows.h`), and the mesh is zero-filled only once.
- **Fields:**
  - tidal tensors from three gradient FFTs per scale (`halo_otf_field_grad = 1`);
  - kernels of 2 coarse cells or more on coarse grids (`halo_otf_coarse = 2`);
  - FFTW and PFFT built with `-O3 -march=native`, which makes the transforms 3.1 times faster
    (`pkdcompare/jobs/threads/job_fftw.pbs`).

Where the 5.6 h of the v50 run go (s, at 2048³):

| part | time [s] |
|---|---|
| FOF and particle IDs | 7,253 |
| value-added fields | 2,961 |
| SO | 2,649 |
| force FFTs (r2c and c2r) | 2,658 |
| rest of the force (paint, readout, exchanges) | 1,562 |
| interpolation to the outputs | 664 |
| halo-table writes | 503 |
| links, centres, spheres | 649 |
| the rest (decomposition, drift, kick, ICs, bookkeeping) | 1,262 |

The parts add up to the measured wall, 20,161 s. Halo finding is still about 70% of the run.

### Time steps

`pkdcompare/tools/make_fastpm_lua.py --scheme outramp --ramp 1.05 --steps 40 --a-switch 0.3333334` makes 67 steps
from z = 49 (`sec:o106`):

- one step per output above z = 2;
- then steps that grow by a factor of 1.05 each, up to the grid of 40 steps linear in a.

The outputs are interpolated to the 101 Sahyadri redshifts. This removes the mass transient that a sudden change of
step size causes after z = 2.

### Main new and changed files

| Area | Files |
|---|---|
| ICs | `libfastpm/pkdgrav3_noise.c`, `libfastpm/pkd_rngstream.{c,h}` |
| Memory | `libfastpm/store.c`, `libfastpm/memory.c`, `libfastpm/pm2lpt.c` (2LPT on 4 meshes instead of 6) |
| Force | `libfastpm/gravity.c`, `libfastpm/painter.c`, `libfastpm/pmghosts.c`, `libfastpm/pmpfft.{c,h}`, `libfastpm/transfer.c`, `libfastpm/powerspectrum.c`, `libfastpm/pmkrows.h` |
| Output | `src/pkcwrite.{cxx,h}`, `src/snapcomp/` |
| Halo finder | `src/halo_otf.{c,h}`, `src/fragtree.{c,h}` (the `split_ll2` fragments), `src/otf_radix.h` |
| FOF | `libfastpm/fof.c`, `libfastpm/fof_slabs.{c,h}`, `libfastpm/fof_kdfast.{c,h}`, `libfastpm/fof_kdslab.c`, `libfastpm/fof_shares.c` |
| Options | `src/lua-runtime-fastpm.lua`, `src/fastpm.c` |
| Checks | `src/otf-offline.c` (the halo finder on pkdgrav3 snapshots) |

## How it compares with pkdgrav3

The comparison is FastPM r3 against the pkdgrav3 production run r3, from the same initial conditions (`sec:r3cmp`,
`sec:r3pk`, `sec:o106`):

- **Matter:** FastPM's 0.8% subsample against the same particle IDs in pkdgrav3, on a 1024³ grid.
- **Halos:** FastPM hosts (`pid = -1`) with the calibrated Mvir, against pkdgrav3's Rockstar hosts.
- **Host power spectra in mass bins:** `pkdcompare/tools/halo_pk_bins.py`, with octant-jackknife errors.
- **Matching:** a pkdgrav3 host is matched if a FastPM host lies within 0.5 Rvir and the two masses are within a
  factor of 2.

The numbers below come from job 2540271 (`bin/v50`). The data are in `pkdcompare/results/prod2048/r3_v50/`
(`cmp2048/`, `pkbins_tables/`), and the figures of the host spectra are `pkdcompare/notes/fig/r3pk_v50_auto.pdf` and
`r3pk_v50_cross.pdf`.

The previous run, job 2540159 (`bin/v24j`, `results/prod2048/r3_ysl15jr/`), had the same settings, schedule, halo
finder and calibration; v50 changes only speed and memory. At 512³, v50's halo files are byte-identical to v29–v49's
and match v24j's at the rounding noise floor (99.0% of halos matched one to one, rms 0.03 dex in mass). At 2048³ the
two runs give the same comparison with pkdgrav3:
- The number of halos at z = 0 differs by 0.013% (10,260,488 against 10,259,174).
- Take the F/P ratios of the host auto spectra, cross spectra and biases: bins up to 10¹³, four k bands up to
  1 h/Mpc, the 10 outputs compared (1,052 ratios). v50's differ from v24j's by a median of 0.16σ, where σ is the
  octant-jackknife error of the comparison. 90% differ by less than 0.45σ, and 3 by more than 1σ (at most 1.66σ,
  all at 0.6 < k < 1). The largest change in a ratio is 0.023.

### Matter

P_F/P_P of the subsample, Poisson noise removed, and the cross-correlation r(k):

| z | k = 0.1 | 0.3 | 1 | 2 | 3 | 5 | 8 h/Mpc | r at k = 1 / 3 / 8 |
|---|---|---|---|---|---|---|---|---|
| 0.00 | 1.000 | 0.995 | 0.939 | 0.855 | 0.773 | 0.640 | 0.540 | 0.9993 / 0.9843 / 0.9076 |
| 0.38 | 1.000 | 0.996 | 0.941 | 0.853 | 0.782 | 0.676 | 0.601 | 0.9993 / 0.9875 / 0.9185 |
| 0.79 | 1.000 | 0.998 | 0.964 | 0.898 | 0.842 | 0.750 | 0.685 | 0.9997 / 0.9926 / 0.9440 |
| 1.24 | 1.000 | 0.999 | 0.984 | 0.942 | 0.905 | 0.841 | 0.784 | 0.9999 / 0.9970 / 0.9726 |
| 2.82 | 1.000 | 0.999 | 0.996 | 0.986 | 0.969 | 0.925 | 0.876 | 1.0000 / 0.9997 / 0.9950 |
| 4.91 | 1.000 | 1.000 | 0.998 | 0.995 | 0.990 | 0.975 | – | 1.0000 / – / – |

The large scales are exact. The small-scale power falls short because the particle-mesh force has a cell of
0.049 Mpc/h (a mesh of 4096³, `pm_nc_factor = 2`). At z = 0 the shortfall is 6% at k = 1 h/Mpc and 23% at k = 3.

### Halos at z = 0, per host-mass bin

The bins are in log10 Mvir [Msun/h]; FastPM's mass is the calibrated one.
- N_F/N_P is the ratio of host counts.
- "matched" is the fraction of pkdgrav3 hosts with a FastPM match, and the median offset in log10 M of the pairs.
- b_F/b_P is the large-scale bias ratio, from P_hm/P_mm at k < 0.1 h/Mpc.
- P_F/P_P is the hosts' auto power at k < 0.1, Poisson noise removed.
- r_FP is the correlation of the two codes' hosts of one bin at 0.6 < k < 1, noise included.

| bin | pkdgrav3 hosts | N_F/N_P | N_F/N_P, own mass | matched | median Δlog M | b_F/b_P | P_F/P_P | r_FP |
|---|---|---|---|---|---|---|---|---|
| 10.0–10.5 | 1,247,878 | 1.016 | 0.621 | – | – | 0.976 ± 0.003 | 0.957 ± 0.007 | 0.957 |
| 10.5–11.0 | 468,295 | 1.013 | 0.750 | 0.708 | 0.000 | 0.988 ± 0.007 | 0.985 ± 0.012 | 0.962 |
| 11.0–11.5 | 172,377 | 1.005 | 0.855 | 0.877 | −0.005 | 1.017 ± 0.002 | 1.033 ± 0.004 | 0.960 |
| 11.5–12.0 | 62,363 | 1.017 | 0.940 | 0.949 | −0.007 | 1.052 ± 0.006 | 1.094 ± 0.007 | 0.954 |
| 12.0–12.5 | 22,333 | 1.017 | 0.995 | 0.976 | −0.004 | 1.058 ± 0.007 | 1.104 ± 0.010 | 0.949 |
| 12.5–13.0 | 8,004 | 1.013 | 0.965 | 0.988 | −0.011 | 1.059 ± 0.020 | 1.094 ± 0.033 | 0.948 |
| 13.0–13.5 | 2,699 | 0.976 | 0.920 | 0.989 | −0.008 | 1.027 ± 0.010 | 1.053 ± 0.022 | 0.948 |
| 13.5–14.0 | 817 | 1.011 | 0.882 | 0.984 | −0.001 | 1.019 ± 0.027 | 1.007 ± 0.054 | 0.952 |
| 14.0–15.0 | 229 | 0.985 (14–14.5) | 0.842 (14–14.5) | 0.991 | +0.003 | 1.001 ± 0.037 | 1.017 ± 0.079 | 0.967 |

### Large-scale bias against redshift

b_F/b_P at k < 0.1 h/Mpc, with the mass function's worst bin below 10¹²·⁵:

| z | 10¹⁰–10¹⁰·⁵ | 10¹¹–10¹¹·⁵ | 10¹²–10¹²·⁵ | 10¹³–10¹³·⁵ | N_F/N_P, worst bin below 10¹²·⁵ |
|---|---|---|---|---|---|
| 0.00 | 0.976 ± 0.003 | 1.017 ± 0.002 | 1.058 ± 0.007 | 1.027 ± 0.010 | 1.017 |
| 0.22 | 0.988 ± 0.007 | 1.024 ± 0.005 | 1.071 ± 0.017 | 1.053 ± 0.016 | 1.035 |
| 0.38 | 0.997 ± 0.003 | 1.031 ± 0.007 | 1.054 ± 0.009 | 1.022 ± 0.013 | 1.015 |
| 0.79 | 1.027 ± 0.002 | 1.044 ± 0.007 | 1.045 ± 0.016 | 1.014 ± 0.016 | 1.025 |
| 1.24 | 1.050 ± 0.003 | 1.044 ± 0.006 | 1.047 ± 0.015 | 0.969 ± 0.020 | 1.029 |
| 1.83 | 1.066 ± 0.004 | 1.042 ± 0.007 | 1.004 ± 0.008 | 1.009 ± 0.016 | 1.025 |
| 2.82 | 1.072 ± 0.005 | 1.008 ± 0.004 | 0.975 ± 0.010 | – | 1.023 |
| 4.91 | 0.999 ± 0.005 | 0.979 ± 0.007 | 1.051 ± 0.056 | – | 1.016 |

### Host spectra against scale and between bins

P_F/P_P of the hosts' auto power at z = 0, Poisson noise removed, in the four k bands of `halo_pk_bins.py`
(h/Mpc):

| bin | k < 0.1 | 0.1–0.3 | 0.3–0.6 | 0.6–1 |
|---|---|---|---|---|
| 10.0–10.5 | 0.957 ± 0.007 | 0.972 ± 0.005 | 1.007 ± 0.007 | 1.062 ± 0.012 |
| 10.5–11.0 | 0.985 ± 0.012 | 0.985 ± 0.009 | 0.989 ± 0.014 | 1.011 ± 0.012 |
| 11.0–11.5 | 1.033 ± 0.004 | 1.034 ± 0.007 | 1.046 ± 0.006 | 1.060 ± 0.004 |
| 11.5–12.0 | 1.094 ± 0.007 | 1.083 ± 0.007 | 1.102 ± 0.005 | 1.117 ± 0.008 |
| 12.0–12.5 | 1.104 ± 0.010 | 1.087 ± 0.010 | 1.109 ± 0.016 | 1.121 ± 0.020 |
| 12.5–13.0 | 1.094 ± 0.033 | 1.075 ± 0.020 | 1.076 ± 0.014 | 1.086 ± 0.021 |
| 13.0–13.5 | 1.053 ± 0.022 | 1.086 ± 0.016 | 1.107 ± 0.018 | 1.157 ± 0.030 |

- **Scale:** at z = 0, from k < 0.1 to 0.6 < k < 1 the ratio changes by −1 to +3 points for the bins from 10¹⁰·⁵ to
  10¹³. It rises by 10 points for 10¹⁰–10¹⁰·⁵ and for 10¹³–10¹³·⁵.
- **Redshift:** the pattern turns over with z. At z = 1.8–2.8 the 10¹⁰–10¹⁰·⁵ hosts have 13–14% more power than
  pkdgrav3's at k < 0.1, and at z = 2.8 those of 10¹²–10¹³ have 5–9% less (`r3pk_v50_auto.pdf`).
- **Between bins:** the cross spectrum of two bins follows from their auto spectra, R_ij ≈ √(R_ii R_jj), where R is
  the F/P ratio. Over the 10 outputs and the bins up to 10¹³, R_ij/√(R_ii R_jj) − 1 has a median size of 0.002 at
  k < 0.1, and 0.006 at 0.1 ≤ k < 0.3 (90% within 0.010 and 0.029) (`r3pk_v50_cross.pdf`).
- **Correlation:** at z = 0, for the bins up to 10¹³·⁵, the two codes' host fields of one bin correlate with
  r = 0.99–0.999 at k < 0.1 and 0.95–0.96 at 0.6 < k < 1 (noise included).

### Galaxies: BGS box mocks

Both codes' r3 boxes at snapshot 82 (z = 0.2013) were populated with the `sahyadri_mocks` HOD tool (branch
`phase0-1-box-mocks`), using the production r3 box-mock configuration: the Smith et al. BGS HOD with parameter files
v5 and v0.1 spectroscopic, M_r < −18, seed 1, NFW satellites. Full report: `pkdcompare/report/fastpm_v50_report.pdf`.

How the FastPM mocks were made (`pkdcompare/tools/fpm_hod_halos.py`):
- **Mass:** FastPM's M200b is not calibrated, so it is set to the calibrated Mvir times the median M200b/Mvir of
  pkdgrav3 r4 hosts at the same Mvir and concentration.
- **Shared random numbers:** FastPM hosts matched to a pkdgrav3 host take its id, so they draw the same random numbers
  in the tool.
- **Control:** pkdgrav3's own hosts with the same M200b recipe show what the recipe alone changes.

With the production HOD parameters, at M_r < −18 to −21:
- **Numbers:** FastPM has 1.1–1.9% more galaxies. Its satellite fraction is 1.4–4.7% higher (v5) and 4.8–7.9%
  higher (v0.1).
- **Two-point:** the galaxies are 3–6% more biased. Real-space P0 is 7–11% high at k < 0.1 and 15–16% high at
  0.6 < k < 1 (v5; 11–12% and 25–26% for v0.1). wp is 14–16% high at r_p = 0.5–2 Mpc/h (v5). The M200b recipe accounts
  for 0.5–3% of this; the rest is the host bias excess at 10¹¹·⁵–10¹³.
- **Redshift space:** P0 is 6–9% high at all k. The quadrupole is more negative by 9–10% of P0 at 0.2 < k < 0.4 (more
  pairs in fingers of god).
- **Higher order:** Q is 4–9% high over all triangles, S3 4–9% and S4 8–23% (v5). Most of this comes from the M200b
  recipe, which removes a positive tail of Rockstar's M200b at fixed Mvir and c, in hosts that are more biased.
- **Response:** the galaxies' response to a long mode is 4–8% high (v5). The matter response is 0.6% low at k < 0.3.
- **Mode by mode:** the two codes' galaxies are nearly the same field. At M_r < −18 they correlate with r = 0.9994 at
  k < 0.1 and 0.993 at 0.6 < k < 1 (noise included).

With each code's HOD refitted to pkdgrav3's n and wp, as one would fit data (the tool's `fit_hod.py`, nine thresholds
−22 to −18):
- **Two-point:** FastPM now matches pkdgrav3 to about 3.5% (v0.1 form) or 5% (v5 form), in real and redshift space up to
  k = 1 h/Mpc. P0 at k < 0.1 is within −0.3 to +2.5% (v0.1). ΔP2/P0 at 0.2 < k < 0.4 is within ±0.03.
- **Not fitted, v0.1 form** (satellite concentration and truncation free): Q, S3 and the response agree within errors
  of a few percent. Q is 1.00–1.06, the response 0.97–1.01.
- **Not fitted, v5 form:** Q is 0.86–0.89, S3 0.89–0.92 and the response 0.88–0.93 at M_r < −18 to −20. The fit buys
  its wp by moving satellites into lighter hosts (f_sat 0.381 against 0.337).
- **For covariance mocks:** refit the HOD on FastPM, with a form whose satellite profile is free. Then check the
  bispectrum and the response, not only n and wp.
- **Covariance itself:** it still needs matched pairs. Nine FastPM partners of the existing pkdgrav3 boxes would measure
  its diagonal to 3.5–12% per band up to k = 1.

Jobs 2540294 (same HOD) and 2540296 (refit), on node4, 32 cores, 14 and 24 min. Results: `pkdcompare/results/galtests/`.
Tools: `fpm_hod_halos.py`, `gal_stats.py`, `gal_tests.py`, `gal_hosts.py`, `m200b_env.py`, `plot_galtests.py`,
`plot_galhosts.py`, `galtests_tables.py`.

### What this shows

- **Abundance and masses:** with the calibrated mass, the host mass function matches pkdgrav3's within 1.7% from
  10¹⁰ to 10¹³ at z = 0. It stays within 3.5% below 10¹²·⁵ at every z ≤ 2.8. FastPM's own masses would undercount the
  10¹⁰ hosts by 38%.
  - Matched pairs agree in mass within 0.011 dex at z = 0.
  - They are within 0.019 dex below 10¹²·⁵ and 0.030 dex above, at every z ≤ 2.8.
- **Halo by halo:** 71% of pkdgrav3's 10¹⁰·⁵ hosts have a FastPM counterpart, 88% at 10¹¹, 95% at 10¹¹·⁵ and 98–99%
  above 10¹².
- **Clustering:** at z = 0 the large-scale bias is within 2.5% of pkdgrav3's from 10¹⁰ to 10¹¹·⁵.
  - **Known excess:** at z ≤ 0.6, hosts of 10¹¹·⁵–10¹²·⁵ are 5–7% too biased, and those of 10¹²·⁵–10¹³ 3–6%
    (`sec:r3cmp`, `sec:r3cam`). The excess is in hosts near bigger halos.
  - **The lowest bin** is 5–7% too biased at z = 1.2–2.8.
  - **One factor per bin:** the cross spectra between mass bins follow from the bins' own auto spectra. At z = 0
    and k < 0.3 h/Mpc, R_ij/√(R_ii R_jj) is within about 1% of 1 for bins below 10¹³. So on large scales each bin
    differs from pkdgrav3 by a single bias factor.
- **Not usable from FastPM:**
  - Its own concentrations are 0.17–0.79 dex low at z = 0, so rs and c are painted (next section).
  - Vmax is 0.04–0.16 dex low and the velocity dispersion 0.04–0.24 dex low (both FastPM's own, not calibrated).

## How the calibration works

FastPM's particle-mesh force does not resolve the inner structure of halos at this particle spacing. The tables
therefore carry three calibrated quantities, all fitted on pkdgrav3 (`sec:paint`, `sec:r3cam`, `sec:r3hc`,
`pkdcompare/calib/README.md`):

1. a mass map, giving Mvir;
2. Rockstar's host rule, applied at the calibrated radius;
3. painted concentrations, giving rs.

The production file is `pkdcompare/calib/cpaint_L200N2048_ysl15v24jr105_hc.json`.
`otf_to_parquet.py --cal <file>` applies all three to the in-run halos. They are deterministic, so converting the
same run twice gives the same tables.

### 1. Mass map: Mvir

FastPM's SO masses of small halos are low: the cores are too diffuse at this force resolution. The map is a
per-output correction Δ = log10 M_pkdgrav3 − log10 M_FastPM, a function of log10 Mvir on 0.1-dex knots.

- **How it is fitted:** by abundance matching, ranking hosts by Mvir in FastPM and in pkdgrav3 and pairing equal
  ranks.
- **The fit sample:** FastPM 512³ twins in a 50 Mpc/h box, against their pkdgrav3 twins from the same initial
  conditions. The twins have the production particle spacing, build options, step schedule and halo finder, and two
  seeds (63048, 114160). The twin jobs are `pkdcompare/jobs/prod2048/job_twin512_ysl15.pbs` and the refit
  `job_cpysl15v24jr105.pbs`.
- **The values:** at z = 0 the map adds 0.195 dex at 10¹⁰, 0.061 at 10¹¹, 0.018 at 10¹² and 0.035–0.049 dex above
  10¹³. At z = 0.79 it adds 0.142, 0.051, 0.029 and 0.059–0.067 dex.
- **Which mass keeps what:** the table's Mvir and Rvir are the mapped values. FastPM's own are kept as
  `Mvir_fastpm` and `Rvir_fastpm`.
- **What depends on the map:** the map depends on the step schedule and the halo finder, so changing either needs
  new twins and a refit. The schedule matters strongly: at z = 1.24 and 10¹², the map is 0.10 dex with a 61-step
  schedule and 0.03 dex with the 67-step ramp.
- **An independent check:** the map is fitted on the small boxes alone, so the 2048³ r3 comparison above is out of
  sample for it.

### 2. Host rule: pid and upid

A halo is a host unless its centre lies inside the calibrated Rvir of a more massive halo. That is Rockstar's rule, as
in pkdgrav3's tables.

- **Where it is applied:** the converter applies it again with the mapped masses and radii, so no host lies inside a
  bigger halo's Rvir in the tables. The rule's code is `cpaint.host_parents`, the same as `halo_otf.c`.
- **Refitting the map under the rule:** the map is refitted on the hosts of this rule
  (`pkdcompare/tools/cpaint_remap.py`), in 2–5 iterations until the hosts stop changing. The `_hc` in the file name
  marks this.
- **The in-run rule:** `--host-rule otf` keeps the run's own rule instead.

### 3. Concentrations: rs

FastPM's concentrations are unusable, but it resolves mass and the large-scale tidal environment well. On matched
halos, the tidal eigenvalues at fixed smoothing scales and b1 agree with pkdgrav3's to < 0.002 dex, with correlation
1.000. These carry the
concentration-dependent clustering (assembly bias). So c is drawn for each FastPM host from P(log c | M, environment),
fitted on the pkdgrav3 Rockstar hosts (`pkdcompare/tools/cpaint.py`):

- **Fit sample:** the pkdgrav3 production runs r3, r4 and r5 (L200N2048: seeds 63048, 114160, 200936), all 101
  outputs, hosts with Mvir > 10¹⁰.
- **Environment:**
  - the tidal anisotropy log α at 2, 4 and 8 R200b (Paranjape et al. 2018);
  - the overdensity log(1 + δ) at 2, 4 and 8 R200b;
  - the per-halo bias b1.

  All of these come from the run's own value-added fields, which use production's grid and smoothing.
- **Model:** a normal-score model (a Gaussian copula):
  1. Each environment variable becomes its normal score at fixed mass: its rank among hosts within ±0.1 dex.
  2. The normal score of c is linear in these scores, with coefficients smooth in mass (22 centres, 0.25 dex apart),
     plus a Gaussian residual.
  3. log c is read from pkdgrav3's quantile function of log c at that mass. So the one-point distribution of log c
     at fixed mass is pkdgrav3's by construction.
- **Draws:** each draw is fixed by the seed, the output and the halo ID. It does not depend on rank count or row
  order. rs = Rvir/c, and FastPM's own value is kept as `rs_fastpm`.
- **Accuracy:** measured by painting pkdgrav3's own hosts, with 20 draws, at 11 outputs from z = 0 to 2.8 and in 5
  mass bins.
  - **Median log c:** the mean offset is ≤ 0.001 dex, with an rms of 0.003–0.005 dex. This holds also out of sample,
    painting each box with the fit of the other two.
  - **Spread:** the ratio of painted to true rms of log c is 1.00–1.02.
  - **c-dependent bias:** the b1 difference between the top and bottom quartiles of c is +0.3 to +0.7 below 10¹² at
    z ≤ 1.
    The painted offset is +0.033, +0.034 and +0.003 in sample, and +0.037, +0.040 and −0.007 out of sample (r3, r4,
    r5).
  - **On the FastPM r3 tables:** at z = 0 the matched hosts' median painted log c is within 0.010 dex of pkdgrav3's.
  - **Per halo:** painted c is right in distribution and in clustering, but it is a draw. Its rank correlation with
    the true c of the matched halo is only 0.04–0.07, so do not use it halo by halo.

### Where a calibration holds

- **Grid and spacing:** the same particle spacing (L/N ≈ 0.098 Mpc/h) and the same value-added grid spacing (L/1024
  for L = 200).
- **Cosmology:** the Sahyadri default only.
- **Configuration:** the step schedule and halo finder of its twins. The files list what they were fitted on.
- **Older files:** `pkdcompare/calib/README.md` describes every file, its JSON layout, and the older calibrations.

## Running a production box

The script `pkdcompare/jobs/prod2048/job_fpm2048_r3_v50.pbs` is the job of 2026-12-31, with every option.

- **Build** on pawna (`source env_pawna.sh`):
  - add `-DFASTPM_POS_PRECISION=32` to `CPPFLAGS` in `Makefile.local`;
  - link the optimised FFTW/PFFT;
  - run `make`.
  
  `pkdcompare/jobs/threads/job_build.pbs` does this in a PBS job and checks the new binary's files against the last
  build's.
- **Parameter file:** `pkdcompare/tools/make_fastpm_lua.py` with `--pkc --steps 40 --scheme outramp --ramp 1.05
  --a-switch 0.3333334 --B 2 --np-alloc 3.0`, plus the production vahc constants from
  `pkdcompare/tools/otf_tables.py`. The options it adds are listed in the job script.
- **Resources:** one node with 128 MPI ranks (`mpirun --map-by numa --bind-to numa`) and `OMP_NUM_THREADS=1`. The halo
  finder and the readout start their own threads, up to `halo_otf_fof_cores` and `force_readout_cores`. The job asks
  for `place=excl` and `mem=750gb`.
- **Disk:** pawna's NFS is slow, so the job writes to node-local disk, copies the outputs to NFS every 20 minutes and
  at the end, and checks the copy file by file.
- **After the run**, in the same job:
  - `otf_to_parquet.py` with the calibration writes the Parquet tables;
  - the comparisons with pkdgrav3 r3 run (`cmp_pkc_subsample.py`, `halo_cmp_pq.py`, `halo_pk_bins.py`).

## Where to read more

- `pkdcompare/notes/notes.pdf`: everything, with the measurements behind each number here and a dated log.
- `pkdcompare/report/fastpm_v50_report.pdf`: the v50 validation report (matter, halos, galaxies, covariance, scaling).
- `pkdcompare/notes/fastpm_outputs.md` and `fastpm_halo_data_model.md`: the outputs and every table column.
- `pkdcompare/calib/README.md`: the calibration files and their accuracy.
- `pkdcompare/notes/cpaint_problem.md`: how the concentration model was developed.
