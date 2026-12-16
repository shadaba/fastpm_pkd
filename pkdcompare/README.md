# pkdcompare: FastPM vs pkdgrav3 (Sahyadri L200N2048)

Tools, PBS job scripts and notes for running FastPM from the same initial conditions as the
Sahyadri pkdgrav3 production runs and comparing them.

- `notes/notes.tex` (`notes.pdf`): full working notes: matched ICs, validation, sweeps, memory model, log.
- `tools/`: `make_fastpm_lua.py` (matched FastPM parameter files), `compare_ic.py`, `pkc_to_bigfile.py`,
  `compare_snap.py` (P(k), r(k), halo counts), `bigfile_np.py`, `memmon.sh` (PSS memory monitor).
- `jobs/`: PBS scripts as run on pawna (`ictest/`, `ref/`, `sweep256/`).
- `config/L200N2048/`: production files (r3 `p.par`, `outputs_a.txt`, CLASS P(k) at z=49, transfer).

Matched IC option in FastPM: `pkdgrav3_seed = <iSeed>` with `kernel_type = "1_4_DIFF0"`,
`read_powerspectrum` = CLASS P(k) at z=49, `linear_density_redshift = 49`, `T_cmb = 0`.
