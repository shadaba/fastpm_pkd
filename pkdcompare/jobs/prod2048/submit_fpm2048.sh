#!/bin/bash
# Submit a 2048^3 FastPM realisation as three jobs: the run (job_fpm2048_run.pbs, whole node), the Parquet tables
# after it (job_tables2048.pbs, 16 cores) and, with 'cmp' (realisations with a production pkdgrav3 partner), the
# comparisons after the tables (job_cmp2048_pair.pbs, 32 cores). Dependent jobs wait in state H and PBS deletes them
# if the job before fails. Nothing is held or moved ahead of other jobs.
#   submit_fpm2048.sh <RR> <SEED> [cmp]        e.g. submit_fpm2048.sh 6 177528 cmp
# Every 2048^3 run needs the user's approval for that run.
set -eu
RR=$1; SEED=$2; CMP=${3:-}
cd "$(dirname "$0")"
a=$(qsub -N fpm2048r$RR -v RR=$RR,SEED=$SEED job_fpm2048_run.pbs)
b=$(qsub -N tab2048r$RR -W depend=afterok:$a -v RR=$RR job_tables2048.pbs)
echo "run $a  tables $b (after $a)"
if [ "$CMP" = cmp ]; then
    c=$(qsub -N cmp2048r$RR -W depend=afterok:$b -v RR=$RR job_cmp2048_pair.pbs)
    echo "comparisons $c (after $b)"
fi
