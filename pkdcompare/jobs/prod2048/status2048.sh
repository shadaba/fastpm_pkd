#!/bin/bash
# Read-only status of the 2048^3 FastPM run (login node; reads the node-local files over ssh):
# progress, the last halo_otf timings, node memory (minimum MemAvailable, swap used by the run).
# usage: bash status2048.sh [jobid, default 2539704] [node, default node3]
J=${1:-2539704}; N=${2:-node3}
W=/storage/shadab/fastpm_dev/prod2048; R=$W/r3
LOC=/var/tmp/shadab_fpm2048_$J
echo "== $(date)"
tail -2 $W/job.log
grep -E "fastpm rc=|swap guard|failed|stop" $R/summary.txt 2>/dev/null | tail -3
ssh -o BatchMode=yes $N "cd $LOC 2>/dev/null || { echo 'no $LOC'; exit 0; }
  t=\$(grep -a -E 'Action|halo_otf' run.log | tail -1 | sed 's/^\[ *\([0-9.]*\).*/\1/')
  echo outputs_done \$(grep -a -c 'halo_otf snap .*total' run.log) of 101, forces \$(grep -a -c 'Action = FORCE' run.log) of 41, run time \${t%.*} s
  grep -a 'halo_otf snap .*total' run.log | tail -3 | sed 's/.*halo_otf snap/snap/' | cut -c1-170
  awk '!/^#/ {n++; if(n==1) s0=\$3; if(m==\"\" || \$2<m) m=\$2; sw=s0-\$3; if(sw>ms) ms=sw; last=\$2} END {printf \"MemAvailable min %.1f now %.1f e6 kB; swapped out by the run max %.2f e6 kB\n\", m/1e6, last/1e6, ms/1e6}' meminfo.tsv
  grep 'swap guard' meminfo.tsv
  echo local outputs \$(du -sh run | cut -f1)"
