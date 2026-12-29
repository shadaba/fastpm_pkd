#!/bin/bash
cd /private/tmp/claude-502/s/761686426039/scratchpad/kdfast64
B=/Users/shadab/Documents/Projects/claude_code/fastpm_dev/fastpm_pkd/src/fastpm
export OMP_NUM_THREADS=1
for r in A A2; do t0=$SECONDS; FASTPM_FOF_KERNEL=kdcount mpirun -x OMP_NUM_THREADS -x FASTPM_FOF_KERNEL -np 4 $B $r.lua > $r.log 2>&1; echo "$r (kdcount) rc=$? $((SECONDS-t0)) s"; done
for r in B C D; do t0=$SECONDS; mpirun -x OMP_NUM_THREADS -np 4 $B $r.lua > $r.log 2>&1; echo "$r rc=$? $((SECONDS-t0)) s"; done
for r in A2 B C D; do n=0; d=0; for f in A/halos/*; do n=$((n+1)); cmp -s $f $r/halos/$(basename $f) || { d=$((d+1)); echo "  $r differs: $(basename $f)"; }; done; echo "$r: $n files compared with A, $d differ"; done
