#!/bin/bash
# Cleanup of 2026-12-25 on pawna (approved by the user: "delete the old fastpm run and clean all things not needed
# anymore"). Through PBS (job_cleanup.pbs), or: bash cleanup_20261225.sh --dry-run
# Deletes, under /storage/shadab/fastpm_dev only:
#   1. the old FastPM 2048^3 r3 run (job 2539704, old halo finder), after archiving its files under 20 MB outside
#      run/, pq/, pq_hc/ (its records are also in pkdcompare/results/prod2048); its cancelled attempts; val/
#   2. the neural-correction test's corrections (emu/cor) and corrected particles (emu/rs; its links into ref/ are
#      removed as links, the targets stay) and the pipeline's Rockstar runs on them (pipe/*/fastpm_cmp/emu_*)
#   3. the bulky data (subdirectories over 100 MB: particles, halo catalogues) of superseded test runs whose results
#      are in the notes and pkdcompare/results: sweep256, f512, f512b, seed2, split512*, otf512b, links512, save512.
#      Their logs, Lua files and small analysis files (sweep256/ana, f512b/ana, diag npz, ...) stay.
# Kept: the pkdgrav3 references (ref/, pipe/*/fastpm_cmp/pkd512*), FastPM 512^3 with full particles (otf512) and
# its Rockstar run (pipe/*/fastpm_cmp/fpm512), steps512, the calibration twins of the current map (host512, seed2s),
# the emulator's grid, snapshots, linear field, models and env (emu/grid, emu/fpm_s114160, emu/lin_s63048, ...),
# calib, tools, bin, the source, the new run (prod2048/r3_ysl15) and its twins (twin512).
set -u
F=/storage/shadab/fastpm_dev
L=$F/disk/cleanup_20261225.log
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
del() {
    local p s n
    for p in "$@"; do
        case "$p" in
            $F/*) ;;
            *) echo "REFUSED (outside $F) $p" | tee -a $L; continue;;
        esac
        case "$p" in
            $F/ref|$F/ref/*|*/fastpm_cmp/pkd512*|*/fastpm_cmp/fpm512*|$F/otf512|$F/otf512/*|$F/steps512*|$F/calib*|\
            $F/prod2048/r3_ysl15*|$F/twin512*|$F/host512*|$F/seed2s*|$F/emu/grid*|$F/emu/fpm_s114160*|$F/emu/lin_s63048*|\
            $F/emu/models*|$F/emu/env*|$F/emu/code*|$F/emu/results*|$F/bin*|$F/tools*|$F/fastpm_pkd*|$F/save512/save512)
                echo "REFUSED (kept) $p" | tee -a $L; continue;;
        esac
        [ -e "$p" ] || [ -L "$p" ] || { echo "missing $p" | tee -a $L; continue; }
        s=$(du -sb --apparent-size "$p" 2>/dev/null | cut -f1); n=$(find "$p" 2>/dev/null | wc -l)
        if [ $DRY = 1 ]; then echo "would delete $p $s bytes $n entries"; continue; fi
        if rm -rf --one-file-system "$p"; then echo "deleted $p $s bytes $n entries $(date)" >> $L
        else echo "FAILED $p $(date)" >> $L; fi
    done
}
# subdirectories of $1 over 100 MB
bulk() {
    local d
    for d in "$1"/*/; do
        d=${d%/}
        [ -d "$d" ] && [ ! -L "$d" ] || continue
        [ "$(du -sb --apparent-size "$d" | cut -f1)" -gt 100000000 ] && del "$d"
    done
}
[ $DRY = 0 ] && echo "cleanup start $(hostname) $(date)" >> $L

# 1. the old 2048^3 r3 run
A=$F/prod2048/r3_old_records.tar.gz
if [ $DRY = 0 ] && [ -d $F/prod2048/r3 ] && [ ! -s $A ]; then
    ( cd $F/prod2048/r3 && find . \( -path ./run -o -path ./pq -o -path ./pq_hc -o -path ./pkc_hdr_backup \) -prune \
        -o -type f -size -20M -print | tar czf $A -T - ) && echo "archived $(tar tzf $A | wc -l) files, $(du -b $A | cut -f1) bytes in $A" >> $L \
        || { echo "archive failed: r3 not deleted" >> $L; exit 1; }
fi
del $F/prod2048/r3 $F/prod2048/r3_cancelled_2539699 $F/prod2048/r3_cancelled_2539702 $F/prod2048/val

# 2. neural-correction test: corrections, corrected particles (links into ref/ removed as links first), Rockstar runs
if [ $DRY = 0 ] && [ -d $F/emu/rs ]; then
    nl=$(find $F/emu/rs -type l | wc -l)
    find $F/emu/rs -type l -delete
    echo "emu/rs: $nl links removed; ref/L50N512_s114160/compressed: $(ls $F/ref/L50N512_s114160/compressed | wc -l) files" >> $L
fi
del $F/emu/cor $F/emu/rs
del $F/pipe/halos/fastpm_cmp/emu_* $F/pipe/sims/fastpm_cmp/emu_* $F/pipe/state/fastpm_cmp/emu_* $F/pipe/logs/emu_* \
    $F/pipe/rs_emu_*.o*

# 3. bulky data of superseded test runs (save512/save512 first, so that its small records stay)
bulk $F/save512/save512
for d in sweep256 f512 f512b seed2 split512 split512h split512l split512o split512t split512x otf512b links512 save512; do
    bulk $F/$d
done

if [ $DRY = 0 ]; then
    tot=$(awk '/^deleted/ {s += $3} END {printf "%.1f", s / 1e9}' $L)
    echo "cleanup done $(date): $tot GB deleted; $(du -sh $F 2>/dev/null | cut -f1) left in $F" >> $L
fi
