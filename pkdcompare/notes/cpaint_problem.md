# Open problem: painting NFW concentrations so the c-dependent halo bias comes out right

> **Status, 2026-12-19: largely solved by a normal-score (Gaussian-copula) model.** It is now the packaged
> calibration. See notes.tex, sec:paint, paragraphs "Normal-score model" and "Packaged calibration"; results are in
> `results/cpdiag2`, `results/cpns`, `results/cpns2` and `results/cpns3` (the packaged version).
>
> - **Model.** Environment variables and log c become normal scores at fixed mass. The c score is linear in them,
>   with coefficients smooth in mass and a Gaussian residual. log c is read from pkdgrav3's quantile function of log c
>   at that mass.
> - **Results** (20 draws, 44 values, mean weighted by 1/draw variance):
>   - FastPM split overshoot: +0.108 / +0.085 (seed 1 / 2) becomes +0.060 / +0.001.
>   - Predictive χ²: 143 / 146 becomes 62 / 43.
>   - Median log c offset: within 0.006 dex.
> - **Seed 1.** FastPM matches the model's own ceiling on that box. The rest is box-to-box variance: fitted on one
>   box and applied to the other, χ² is 95–130.
> - **Production calibration (2026-12-19).** `calib/cpaint_L200N2048.json`, fitted on the pkdgrav3 production runs
>   L200N2048 r3, r4, r5 (`results/cpprod`). Out of sample (fit on two boxes, test on the third), the weighted
>   split offset is +0.037 / +0.040 / −0.007 and the median is within 0.005 dex (rms). The split itself is +0.3 to
>   +0.7, and the coefficients of the three leave-one-out fits agree to 0.005. What remains is variation of the
>   relation between 200 Mpc/h boxes (a few hundredths) and a small average overshoot (+0.02). On the L50N512
>   FastPM runs it gives +0.046 / +0.008 (χ² 87 / 46), close to the L50 calibration fitted on those boxes.
>
> The text below is the brief as written before this work.

This note is a self-contained brief for a fresh session. Read it, then the files it points to, before proposing
anything. The full log of the project is `pkdcompare/notes/notes.tex`: section "What FastPM can and cannot give:
painting c from the environment", sec:paint.

## Setting

- **The two codes.** We run FastPM (particle mesh) from exactly the same initial conditions as pkdgrav3 (tree code,
  the reference).
  - Test boxes: L = 50 Mpc/h, N = 512³, two IC seeds (63048 and 114160), 101 outputs from z ≈ 12 to 0.
  - Production target: L = 200 Mpc/h, N = 2048³, the same particle spacing.
- **What FastPM cannot resolve.** With a force mesh of 0.049 Mpc/h, FastPM does not resolve the NFW scale radius rs
  of any halo at this spacing. Its own concentrations are useless.
- **What FastPM does resolve.** It resolves halo mass and the large-scale tidal field. On matched halos, the tidal
  eigenvalues at fixed smoothing scales and the per-halo bias b1 agree with pkdgrav3 to < 0.002 dex, with
  correlation 1.000.
- **So we paint c.** We draw c_NFW for FastPM halos from P(log c | M, environment), fitted on pkdgrav3 Rockstar
  hosts (pid = −1, c = rvir/rs).

## Goal

For FastPM hosts, painted c must reproduce, per output and mass bin:
1. the one-point distribution of log c of pkdgrav3 hosts (median, rms, shape);
2. the **c-dependent halo bias**, measured as
   `split = mean b1(top quartile of c) − mean b1(bottom quartile of c)` within Mvir bins
   [10.5, 11), [11, 11.5), [11.5, 12), [12, 13) (log Msun/h).
   - This is the assembly-bias signal: at z = 0 in pkdgrav3 it is about +0.7, +0.66, +0.42, +0.35.

## Current model (`pkdcompare/tools/cpaint.py`)

**Mean model, per output.** Ordinary least squares on pkdgrav3 hosts with Mvir > 1e10:

```
log10 c = w · f + sigma(M) * z
f = 1, m, m², ENV, m × ENV      m = log10(Mvir / 1e11)
ENV = log α and log(1+δ) at 2, 4, 8 R200b, plus b1
```

- **α (tidal anisotropy), Paranjape et al. 2018.** α = q / (1+δ).
  - q² = ½ Σ(λi − λj)², from the tidal-tensor eigenvalues λ in the `.vahc` files.
  - δ = trace of the tidal tensor.
  - Gaussian smoothing with R_G = n R200b / √5.
- **b1** is the per-halo linear bias from the `.vahc`.

**Scatter.**
- sigma is the rms residual per 0.25-dex mass bin.
- z is either Gaussian, or drawn from the empirical quantiles of residual/sigma, pooled over three mass ranges.
  Either way the scatter is **independent of environment**.

**FastPM-specific parts.**
- FastPM Mvir is low at low mass. This is real, not a binning artifact: pkdgrav3 mass is higher by +0.17 dex at
  1e10 and +0.08 dex at 10^10.6, whichever code's mass the pairs are binned by. The fix is a mass map per output,
  built by abundance matching of the two host mass functions.
- A per-mass-bin mean shift, derived from FastPM/pkdgrav3 twin runs.

**Draw.** Each halo's random number is deterministic: splitmix64 of the haloID XOR a key built from the seed and
output.

**Calibration file.** `pkdcompare/calib/cpaint_L50N512.json`; its format is described in `pkdcompare/calib/README.md`.

## The problem

The transfer from pkdgrav3 to FastPM is solved; the **model itself** is the limit. These tests average 20 draws over
11 outputs (z = 0–2.8) and 4 mass bins, 44 split values in all. They are in `pkdcompare/results/cpdraws`.

| Painted set | split overshoot (mean) | χ²/44 | median log c offset |
|---|---|---|---|
| pkdgrav3 hosts painted by their own model, seed 1 / seed 2 (Gaussian z) | +0.14 / +0.06 | 35 / 30 | −0.04 / −0.04 |
| same, empirical z | +0.17 / +0.08 | 54 / 24 | −0.01 / −0.02 |
| FastPM, final calibration, seed 1 / seed 2 (empirical z) | +0.18 / +0.09 | 65 / 55 | 0.00 / −0.01 |

- **The model ties c to b1 more tightly than nature.** Painting pkdgrav3 hosts with their own model overshoots the
  true split. The overshoot is largest where the true split is small, above 10^11.5: for seed 1 at z = 0 the true
  split is +0.42 and +0.35, against painted +0.68 and +0.76.
- **The two residual models trade one fit for the other.** Gaussian z gets the split closer but leaves the median of
  log c 0.03–0.04 dex low, because the true distribution has a low-c tail. Empirical z fixes the median and makes
  the split slightly worse.
- **The aim:** a model that gets the split and the one-point distribution right on pkdgrav3 hosts painted by their
  own model, and then transfers to FastPM.
- **The constraint:** the model may use only quantities FastPM measures well:
  - mapped mass;
  - tidal field at any scale (fixed Mpc/h scales are unbiased between codes; n·R200b scales inherit the small mass
    bias);
  - b1;
  - neighbour distances;
  - the FOF/merger-link history of the in-run halo finder. This is less trusted; it was not tried as a predictor on
    FastPM.

## Already tried (do not repeat without a new idea)

- **More environment variables.** None added information on log c beyond M + α, δ:
  - the traceless determinant U, from Nikakhtar et al. arXiv:2509.07153 eq. 8;
  - μ3 = (9/2)(U/q)³;
  - U/(1+δ)^p;
  - fixed-scale α, δ.
  Cross-validated rms changed by ≤ 0.001 dex. Fixed scales are weaker predictors (r = 0.41 vs 0.45).
- **Distance to a bigger neighbour** (as a predictor, and the Rockstar host rule pid = −1). The host rule is
  required: without it the split is +1.6 at the low-mass end. The distance as a predictor is in `ab_ceiling.py`.
- **History predictors on pkdgrav3** (a_half, Mpeak/M, accretion rate). See `ab_ceiling.py`; the ceiling test is
  `results/ceiling`.
- **One slope vs mass-dependent slopes (m × ENV).** Mass-dependent slopes are needed.
- **Environment taken at the radius of the mapped mass.** No gain.

## Ideas not yet tried (suggestions, not conclusions)

- **Heteroscedastic scatter:** sigma(M, ENV), or quantiles of the residual conditional on environment (for example
  on b1 and α), fitted so that painting pkdgrav3 hosts with their own model reproduces the true split.
- **Conditional-quantile or distributional regression of log c** (quantile regression, normalizing flows, Gaussian
  copula with an environment-dependent correlation), so the joint distribution of (c, b1) is matched and not only
  E[c | env].
- **Constrain the split directly:** for example, shrink the environment part of the mean prediction by a factor
  κ(M, z) chosen so the split painted onto pkdgrav3's own hosts matches the truth, then check that the one-point
  distribution holds.
- **Check whether the overshoot is a linear-model artifact:** compare against a nonparametric conditional (k-NN or
  binned) on the same predictors.
- **Overfitting check:** fit on seed 1 only and test on seed 2's own hosts, to see whether the overshoot is overfit.

## How to test

- **Data on pawna.** Cluster access is `ssh shadab@pawna.theory.tifr.res.in`; it runs PBS. Login node: read-only
  probes only. Every computation goes through `qsub`.
  - Python: `/user/shadab/sahyadri_prod/codes/venv/bin/python`.
  - Reader module: `PP=/user/shadab/sahyadri_prod/sahyadri-sandbox/scripts/post-process` (`halo_table_io`,
    `readers.py`).
  - pkdgrav3 hosts: `/storage/shadab/fastpm_dev/pipe/halos/fastpm_cmp/{pkd512,pkd512s2}/r1/out_<snap>.{trees,vahc}`.
    The `.trees` files are ctrees ASCII; read the column names via `cpaint.rockstar_names`.
  - FastPM hosts: `/storage/shadab/fastpm_dev/host512/sp10r/halos` (seed 1, has a `pid` column) and
    `/storage/shadab/fastpm_dev/seed2s/sp10s2/halos` (seed 2), with `out_<snap>.{fofso,vahc}`.
  - Output scale factors: `/user/shadab/sahyadri_scratch/sims/Sahyadri_L200N2048/default2048/outputs_a.txt`.
  - Tools live in `/storage/shadab/fastpm_dev/tools/`. They are copies of `pkdcompare/tools/` from this repo;
    rsync after editing.
- **Fit:** `cpaint_fit.py` (see its usage line). The example jobs are `pkdcompare/jobs/otf512/job_cpfinal.pbs` and
  `job_cpmap.pbs`.
- **Test:** `cpaint_test.py --cal CAL --draws 20 [--self] [--bin map] [--resid gauss|emp]`. The example job is
  `job_cpdraws.pbs`.
  - `--self` paints the pkdgrav3 hosts with their own model. **This is the test the new model must pass first.**
  - Then run without `--self` on both FastPM runs, and once with a calibration from seed 1 only, applied to seed 2
    (out of sample).
- **Pass criteria:**
  - mean split offset within about ±0.03;
  - χ²/44 ≈ 44;
  - median log c offset within ±0.01 dex, and rms log c matched per bin.

## Rules (from the project owner)

- Work on branch `pkdgrav3-ic` of the `fastpm_pkd` fork; commit and push as you go.
- Jobs only through PBS. No simulation above 512³ without approval. No new simulation should be needed here: all
  inputs exist.
- Other users' files and production directories are read-only. Do not touch other sessions' jobs.
- State how every number was measured, and how many draws it averages.
- Keep the calibration file small, ideally under 1 MB. It ships in the repo and must stay a per-output table that
  `cpaint.paint()` can apply with numpy alone.
