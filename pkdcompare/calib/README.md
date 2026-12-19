# Concentration painting calibrations

FastPM halos at the production particle spacing (L/N ≈ 0.1 Mpc/h, force mesh B = 2) do not resolve their NFW scale
radius, so their measured concentrations are not usable. They do resolve mass and tidal environment, which carry the
concentration-dependent clustering of the pkdgrav3 hosts. `c_NFW` is therefore drawn per halo from
P(log c | Mvir, alpha and delta at 2, 4 and 8 R200b, b1), fitted per output on pkdgrav3 Rockstar hosts of
matched-IC runs (notes, section "What FastPM can and cannot give").

## Files

- `cpaint_L50N512.json`: calibration for L = 50 Mpc/h, N = 512³, vahc grid 512³.
  - Fitted on pkdgrav3 seeds 63048 and 114160, all 101 sahyadri outputs.
  - Outputs 0 to 2 have fewer than 1000 hosts and use output 3.
  - FastPM -> pkdgrav3 mass map per output, by abundance matching of host Mvir functions of the FastPM runs of both
    seeds (current halo_otf defaults: split, host rule) against their pkdgrav3 twins. The model is evaluated at the
    mapped mass (+0.17 dex at 1e10, +0.08 at 10^10.6, +0.02 at 1e12, z = 0).
  - Residuals drawn from their empirical quantiles (skewed, low-c tail), not a Gaussian.
  - Mean offset per output and mass bin, from the same FastPM runs, after the map.
  - JSON per output:
    - `full`: mass + environment model, with `cols`, `w`, and `sigma` per 0.25-dex mass bin in `medges`.
    - `monly`: mass-only model, for halos without vahc.
    - `lo`/`hi`: feature clip ranges.
    - `full.zq`: quantiles of residual / sigma at probabilities `UQ` (cpaint.py), per mass range <1e11, 1e11-1e12, >1e12.
    - `mmap.dm`: log10 M_pkd - log10 M_FastPM on the 0.1-dex knots `MKNOTS` (cpaint.py).
    - `shift`: FastPM mean offset per mass bin.
    - `use`: if present, the output whose fit is used.

## Use

```
python pkdcompare/tools/cpaint_apply.py --pp <sahyadri post-process dir> --cal pkdcompare/calib/cpaint_L50N512.json \
    --otf <run>/halos [--snaps all] [--seed 12345]
```

This writes `out_<snap>.cpaint` next to each `out_<snap>.fofso`, in the sahyadri binary table format. The columns
are:

- `haloID`
- `c_paint`
- `rs_paint` (kpc/h comoving, Rvir / c_paint)
- `logc_mean`
- `model` (1 = environment model, 0 = mass only)
- `Mvir_map` (Mvir mapped to the pkdgrav3-equivalent mass; its host mass function matches pkdgrav3 to ~2% out of
  sample)

Each draw is fixed by (seed, output, haloID), so it does not depend on row order or rank count. Select hosts with
`pid == -1`.

## Validity

- **Grid spacing:** the environment fields are smoothed on the vahc grid, so a calibration holds for runs with the
  same L / pp_grid and particle spacing. A box with different spacing (for example L200N2048 with its production
  pp_grid) needs its own fit: run `cpaint_fit.py` on its pkdgrav3 reference and FastPM twin.
- **Cosmology:** one cosmology (sahyadri default). Other cosmologies are untested.
- **Accuracy** (20 draws, `results/cpdraws`): median log c of painted FastPM hosts within 0.01 dex of pkdgrav3
  (rms 0.02 over outputs and mass bins). The c-split of b1 overshoots pkdgrav3 by 0.08-0.18. pkdgrav3 hosts painted
  with their own model overshoot by about the same amount, so this is a limit of the model, not of FastPM.
  `cpaint_apply.py --resid gauss` uses a Gaussian residual instead: the split overshoot drops by 0.02-0.04, and the
  median falls to 0.03 dex low.
- **Testing:** `cpaint_test.py` compares painted FastPM hosts with pkdgrav3 hosts (median and rms of log c, b1 split
  by c quartile). Results are in `pkdcompare/results/cpaint`.
