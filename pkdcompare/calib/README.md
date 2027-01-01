# Concentration painting calibrations

FastPM halos at the production particle spacing (L/N ≈ 0.1 Mpc/h, force mesh B = 2) do not resolve their NFW scale
radius, so their measured concentrations are not usable. They do resolve mass and tidal environment, which carry the
concentration-dependent clustering of the pkdgrav3 hosts. `c_NFW` is therefore drawn per halo from
P(log c | Mvir, alpha and delta at 2, 4 and 8 R200b, b1), fitted per output on pkdgrav3 Rockstar hosts of
matched-IC runs (notes, section "What FastPM can and cannot give").

## Files

- `cpaint_L200N2048.json`: calibration for the production box, L = 200 Mpc/h, N = 2048³ (`"model": "ns"`). The
  vahc grid is 1024³ (production `PP_GRID`; 0.195 Mpc/h cells), and b1 uses kmax = 0.1 h/Mpc.
  - Fitted on the pkdgrav3 production runs Sahyadri_L200N2048/default2048 r3, r4 and r5 (seeds 63048, 114160 and
    200936), all 101 outputs.
  - Hosts have Mvir > 1e10 Msun/h: 3,634 at output 0, 6.8 million at z = 0.8 and 5.9 million at z = 0.
  - Read from the archived Parquet tables (`cpaint.read_hosts`). Job `jobs/prod2048/job_cpprod.pbs`; results in
    `results/cpprod`.
  - Normal scores are ranks within each box (`"rank": "box"`), as on application.
  - The mass map of every output is copied from `cpaint_L50N512.json` (`mmap_from`): FastPM twins at the same
    particle spacing.
  - The JSON layout is the same as for `cpaint_L50N512.json` below.
- `cpaint_L50N512.json`: calibration for L = 50 Mpc/h, N = 512³, vahc grid 512³ (`"model": "ns"`).
  - Fitted on pkdgrav3 seeds 63048 and 114160, all 101 sahyadri outputs.
  - Outputs 0 to 2 have fewer than 1000 hosts and use output 3.
  - FastPM -> pkdgrav3 mass map per output, by abundance matching of host Mvir functions of the FastPM runs of both
    seeds (current halo_otf defaults: split, host rule) against their pkdgrav3 twins. The model is evaluated at the
    mapped mass (+0.17 dex at 1e10, +0.08 at 10^10.6, +0.02 at 1e12, z = 0).
  - Normal-score (Gaussian-copula) model, cpaint.py docstring and notes, section "What FastPM can and cannot give":
    each environment variable is turned into its normal score at fixed mass (rank among the hosts within ±0.1 dex),
    the normal score of c is linear in them with coefficients smooth in mass plus a Gaussian residual, and log c is
    read from the pkdgrav3 quantile function of log c at that mass. The one-point distribution of log c at fixed
    mass is pkdgrav3's by construction; no mean shift.
  - JSON per output:
    - `ns.beta`: coefficients of (1, z_E) per mass centre (22 centres of the 0.25-dex bins in `medges`; z_E =
      normal scores of log alpha at 2, 4, 8 R200b, log(1 + delta) at 2, 4, 8 R200b, b1, in that order).
    - `ns.s2`: residual variance of the normal score of c per centre, 1 - <zbar^2 | M> (`ns.s2mode` = `unit`), so
      the painted score has unit variance at fixed mass.
    - `ns.q`, `ns.t`: quantiles of log10 c at probabilities `UQB` (cpaint.py) per centre, after removing the linear
      trend `t` (dex per dex) inside the window; `ns.n`: hosts per bin; `ns.lam`: smoothing penalty.
    - `mmap.dm`: log10 M_pkd - log10 M_FastPM on the 0.1-dex knots `MKNOTS` (cpaint.py).
    - `use`: if present, the output whose fit is used.
  - The previous OLS calibration (`"model": "ols"`, version 2) is in git history (commit ada8b73); cpaint.py still
    applies it.
- `cpaint_L200N2048_hc.json` and `cpaint_L50N512_hc.json` (2026-12-23): the two
  calibrations above with Rockstar's host rule at the calibrated radius (`"host_rule": "cal"`). A halo is a host
  unless its centre lies inside the calibrated Rvir of a more massive halo, as in pkdgrav3's tables.
  - The mass map of every output is refitted on the hosts of that rule (`tools/cpaint_remap.py`, on the L50N512
    twins; 2-5 iterations until the hosts no longer change; `mmap_host_rule`). The L200 file copies the L50 maps
    (`mmap_from`). The concentration model is unchanged.
  - The maps move by at most 0.012 dex (z = 0, 10^10.5: +0.096 -> +0.102).
  - `otf_to_parquet.py` takes the calibration's `host_rule` unless `--host-rule` is given.
  - r3 tables (`prod2048/r3/pq_hc`): 8,664,179 hosts at z = 0 against 8,709,008 with the in-run rule. One host lies
    inside a bigger halo's table Rvir, against 41,589 with the in-run rule (z = 0.79: 0 against 93,185).
- `cpaint_L200N2048_ysl15v24jr105_hc.json` and `cpaint_L50N512_ysl15v24jr105_hc.json` (2026-12-29; **the production
  calibration**, used for the 2048^3 r3 runs 2540159 and 2540271): `_hc` files as above, with the mass map refitted for
  the current configuration.
  - The configuration: halo finder ysl15 (`halo_otf_so_excl`, `split_rout` 1.5, `split_rsym`, `split_so` 1,
    `split_ll2` 0.07), the 67-step ramp (`make_fastpm_lua.py --scheme outramp --ramp 1.05 --steps 40 --a-switch
    0.3333334`), bin/v24j and every later build (their halos agree at the rounding noise floor).
  - The concentration model is that of `cpaint_L200N2048_hc.json` (pkdgrav3 r3, r4, r5). Only the map changes:
    FastPM's masses depend on the schedule (at 10^12 and z = 1.24 the map is 0.103 dex for 61 steps, 0.027 for the
    ramp).
  - Fitted on the L50N512 twins of both seeds (`jobs/prod2048/job_twin512_ysl15.pbs` with VER=v24j, TAG=r105,
    SCHEME=outramp, ASW=0.3333334, RAMP=1.05, GRAD=1, COARSE=2), then `jobs/prod2048/job_cpysl15v24jr105.pbs` (fit,
    the map copied into the L200 file, remap with host rule `cal`, tests). Records and md5s:
    `results/steps512/ramp/cpysl15v24jr105`.
  - Map at z = 0: +0.195 dex at 10^10, +0.061 at 10^11, +0.018 at 10^12, +0.035 to +0.049 above 10^13.

- `cpaint_L200N2048_ysl15v24jr105_hc_md1.json` (2027-01-01; **in test**, for converter 1.2): the production
  calibration above, unchanged, with an `mdelta` block added (5.3 MB). The block paints M200b, M200c, M500c and M2500c
  from the calibrated Mvir, the painted c and the environment (`tools/mdpaint.py`).
  - The model: the chained log ratios y1 = log M200b/Mvir, y2 = log M200c/M200b, y3 = log M500c/M200c,
    y4 = log M2500c/M500c, as a Gaussian copula at fixed Mvir on the normal scores of c and the environment. M2500c = 0
    keeps pkdgrav3's fraction.
  - Fitted on pkdgrav3 r3, r4 and r5 hosts above 10^10 (`tools/mdelta_fit.py`, job 2540331, `jobs/mdelta`).
  - Checked on FastPM r3 against pkdgrav3 r3 at outputs 100, 82, 52, 30 (`tools/mdelta_val.py`, job 2540333): the
    abundance above 10^11 and 10^12 is 1.002-1.023 of pkdgrav3's, against 0.27-1.00 for FastPM's own masses.
  - Converter 1.2 writes the painted masses under the production names, and FastPM's own as `<name>_fastpm`.

## Use

```
python pkdcompare/tools/cpaint_apply.py --pp <sahyadri post-process dir> --cal pkdcompare/calib/cpaint_L50N512.json \
    --otf <run>/halos [--snaps all] [--seed 12345]
```

For a FastPM run of the production box in the current configuration, use `cpaint_L200N2048_ysl15v24jr105_hc.json`. The run's in-run vahc must match production.
The defaults at N = 2048 already do: `halo_otf_pp_grid` = min(Nc, 1024) and `halo_otf_kmax_b1` = 0.1.

This writes `out_<snap>.cpaint` next to each `out_<snap>.fofso`, in the sahyadri binary table format. The columns
are:

- `haloID`
- `c_paint`
- `rs_paint` (kpc/h comoving, Rvir / c_paint)
- `logc_mean` (the conditional median of log10 c)
- `model` (1 = environment model, 0 = mass only)
- `Mvir_map` (Mvir mapped to the pkdgrav3-equivalent mass; its host mass function matches pkdgrav3 to ~2% out of
  sample)

Each draw is fixed by (seed, output, haloID), so it does not depend on row order or rank count. The environment
ranks are taken among the hosts of the catalogue (`pid == -1`, or, without `pid`, centre outside Rvir of every more
massive halo), so paint a whole output at once. Select hosts with `pid == -1`.

## Validity

- **Grid spacing:** the environment fields are smoothed on the vahc grid, so a calibration holds for runs with the
  same L / pp_grid and particle spacing.
  - A box with a different grid needs its own fit.
  - The normal-score model takes from FastPM twins only the mass map, which depends on the particle spacing. The
    c|environment part is fitted on pkdgrav3 runs of the target box alone, as for `cpaint_L200N2048.json`.
- **Cosmology:** one cosmology (sahyadri default). Other cosmologies are untested.
- **Accuracy of `cpaint_L200N2048.json`** (20 draws, 11 outputs z = 0-2.8, 5 mass bins from 10^10.5 to 10^15;
  `results/cpprod`; notes, "Production calibration"):
  - Median log c: mean offset ≤ 0.001 dex, rms 0.003-0.005 over outputs and bins. This also holds out of sample,
    for each box painted with the fit of the other two.
  - The painted/true rms of log c is 1.00-1.02.
  - b1 split, weighted by 1/draw variance (r3 / r4 / r5):
    - in sample: +0.033 / +0.034 / +0.003 (χ²_pred 160 / 135 / 50 for 54-55 values);
    - out of sample: +0.037 / +0.040 / −0.007 (χ²_pred 218 / 193 / 83).
  - The split itself is +0.3 to +0.7 below 10^12 at z ≤ 1. The excess χ² is at z < 1.3, where the halo
    bootstrap errors are 0.01-0.02.
  - Below 10^12 the leave-one-out coefficients agree with the pooled fit within 0.014 (typically 0.004), so this
    is not fit noise. The relation varies between 200 Mpc/h boxes by a few hundredths, and the linear copula
    overshoots by +0.02 on average.
  - On the L50N512 FastPM runs, out of sample in box size and vahc settings: +0.046 / +0.008 (χ² 87 / 46 for 44).
    The L50 calibration fitted on those boxes gives +0.060 / +0.001 (χ² 62 / 43).
- **Accuracy of `cpaint_L50N512.json`** (20 draws, 11 outputs z = 0-2.8, 4 mass bins; `results/cpns3`; notes,
  "Packaged calibration"):
  - Median log c of painted FastPM hosts is within 0.006 dex of pkdgrav3 (rms 0.007-0.011 over outputs and mass
    bins).
  - The painted/true rms of log c is 0.97-1.02 in the four bins from 10^10.5 to 10^13. Above that it is 0.90-1.10,
    with at most 65 hosts per bin.
  - The c-split of b1 (top minus bottom quartile of c), weighted by 1/draw variance, is +0.060 (seed 63048) and
    +0.001 (seed 114160). The OLS v2 calibration gave +0.108 and +0.085.
  - The predictive chi2 is 62 and 43 for 44 values.
  - pkdgrav3 hosts painted with their own model give the same seed-63048 offset (+0.058). What remains is
    box-to-box variance of the relation between the two 50 Mpc/h boxes, not the transfer to FastPM.
- **Testing:** `cpaint_test.py` compares painted FastPM hosts with pkdgrav3 hosts (median and rms of log c, b1 split
  by c quartile). With `--cal C --draws 20` it paints internally and adds the predictive check. `--self` paints the
  pkdgrav3 hosts with their own model. `--pkd` may be a production halo directory (Parquet archive); `--mmin`
  restricts the pkdgrav3 hosts (keep it 0.2 dex below the lowest bin). `cpaint_sumlog.py` summarises the logs, and
  `cpaint_cmp.py` compares calibrations: coefficients, explained variance and log c quantiles.
