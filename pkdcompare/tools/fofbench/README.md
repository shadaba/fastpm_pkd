# FOF kernel benchmark (fastpm_kd_fof against kdcount's kd_fof)

`libfastpm/fof_kdfast.c` finds the groups of kdcount's `kd_fof` with less work in dense regions; `fof_slabs.c` uses it
(`FASTPM_FOF_KERNEL=kdcount` switches back, for comparisons).

- `gen.py`: synthetic float32 sets (A: a cored NFW cluster of 1.3e7 particles at the 2048^3 run's particle mass, 300
  smaller halos and mean-density background in a 10 Mpc/h cube; B: z~12-like, uniform with small clumps).
- `gen_tests.py`: correctness sets (W: clusters across the periodic boundary of a 20 Mpc/h box and duplicates;
  E: pairs at exactly the linking length; T<n>: tiny sets).
- `fofbench.c`: builds kdcount's tree (float input with the cast, leaf size FB_THRESH, box FB_BOX, FB_DOUBLE for
  double input), runs `kd_fof` and `fastpm_kd_fof` with the given options, compares the groups (canonical roots).

Build (laptop): `gcc-16 -O2 -ffp-contract=off -std=gnu99 -I depends -I libfastpm -o fofbench fofbench.c
libfastpm/fof_kdfast.c depends/kdcount/{kdtree,kd_enum,kd_fof}.c -lm`; run `./fofbench setA.f32 1 7 15`.

`check64_kernels.sh`: the in-run check at 64^3 (`pkdcompare/jobs/soexcl/check64.lua` + the ysl15 split options, FOF
on 2-3 threads, 4 ranks, `OMP_NUM_THREADS=1`): halo and link files of kdcount and the new kernel (leaf 32 and 8,
2 and 3 threads) compared byte for byte.
