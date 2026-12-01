#!/bin/bash
# After the pre-processing run (Beast, tmux afterrun): everything for the full 6,940-slide cohort, in stages.
# Each stage writes $D/<stage>.done; a rerun skips finished stages. Juan asked for it on 2026-11-28.
#
#   bash after_run.sh               the real run (waits for the pre-processing and the hospital share first)
#   REHEARSAL=1 bash after_run.sh   dress rehearsal on the slides done so far: 1 round, 1 epoch, CPU, its own output
#                                   folders, tiny check settings; no waiting, pulling, labelling, cells or curve.
#
# Stages: wait, pull_share, labels (labels, bags, tissue features), train_a (the two strongest models that passed
# check I on 1,853 slides: the paper's model with region weights at 1e-2 and experts_cal), checks_a (check I,
# bootstrap, check R; the frozen tissue family of check E), cells (cell tier, model by the frozen rule), train_b (the
# paper's setting, ABMIL, experts_calpair), checks_b, curve (events curve, paper's model at 1e-2, 5 rounds per point),
# planted (stroma-only planted signal, learnability first). The pathomic (texture) family of check E stays at the
# 1,789 patients already done (it carried nothing; its slides would need re-reading).
set -u
cd /home/users/juan/tissue
export HF_HOME=/data/scratch/juan/cache/huggingface TMPDIR=/data/scratch/juan/tmp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PAN=/data/processed/juan/pancan
PY=/home/users/juan/envs/audit/bin/python
PILOT=/home/users/juan/envs/pilot/bin/python
REHEARSAL=${REHEARSAL:-0}
if [ "$REHEARSAL" = "1" ]; then
  S=rehearsal; OUT_A=$PAN/runs_rehearsal; OUT_F=$PAN/runs_rehearsal; D=$PAN/logs/after_run_rehearsal
  EPOCHS=1; SPLITS="0:1"; DEVICE=cpu; WORKERS=2; B=20; CHECKR="--runs 2 --quantiles 0.5 --n-null 2 --n-null-med3pa 0"
else
  S=full; OUT_A=$PAN/runs_audit; OUT_F=$PAN/runs_fusion; D=$PAN/logs/after_run
  EPOCHS=30; SPLITS="0:10 10:20"; DEVICE=cuda; WORKERS=4; B=1000; CHECKR=""
fi
RW="--rw-lr 1e-2"
MIN_BAGS=${MIN_BAGS:-6937}   # 5,438 Beast slides + 1,499 hospital slides (6,940 minus 3 that failed)
mkdir -p $D
exec 9>$D/after_run.lock
flock -n 9 || { echo "after_run already running"; exit 0; }
log() { echo "$(date '+%F %T') $*" | tee -a $D/after_run.log; }
done_() { touch $D/$1.done; log "stage $1 done"; }
is_done() { [ -f $D/$1.done ]; }
real() { [ "$REHEARSAL" != "1" ]; }
mem_free_gb() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
wait_mem() { until [ "$(mem_free_gb)" -gt "$1" ]; do sleep 300; done; }

rounds_done() {  # $1 run dir, $2 split a:b -> number of rounds of the split with oob.npz
  local d=$1 a=${2%:*} b=${2#*:} n=0 r
  for ((r=a; r<b; r++)); do [ -f $d/$(printf round_%03d $r)/oob.npz ] && n=$((n+1)); done
  echo $n
}

run_split() {  # $1 model, $2 out root, $3 tag, $4 split, rest: extra args. Detached from this script (setsid), so a
  # crash or restart of after_run never kills it; a lock per split stops a restarted after_run from starting a
  # duplicate; up to 3 attempts (train.py skips finished rounds, so a retry only redoes the round that crashed).
  local m=$1 out=$2 tag=$3 sp=$4; shift 4
  local dir=$out/stroma/$m/$tag want=$(( ${sp#*:} - ${sp%:*} )) lock=$D/lock_${m}_${tag}_${sp/:/-} a
  for a in 1 2 3; do
    [ "$(rounds_done $dir $sp)" -ge "$want" ] && return 0
    wait_mem 60
    setsid nohup flock -n $lock $PY -I analysis/pancan/train.py --model $m --variant stroma --rounds $sp       --epochs $EPOCHS --device $DEVICE --workers $WORKERS --out $out --tag $tag "$@"       >> $D/train_${m}_${tag}_${sp/:/-}.log 2>&1 < /dev/null 9>&- &
    sleep 60
    until flock -n $lock true; do sleep 120; done
    log "train $m $tag $sp attempt $a: $(rounds_done $dir $sp)/$want rounds"
  done
  [ "$(rounds_done $dir $sp)" -ge "$want" ]
}

train() {  # $1 model, $2 out root, $3 tag, $4 splits, rest: extra args; all splits in parallel; fails if any split fails
  local m=$1 out=$2 tag=$3 splits=$4; shift 4
  local P=() rc=0 sp
  for sp in $splits; do run_split $m $out $tag $sp "$@" & P+=($!); done
  for p in "${P[@]}"; do wait $p || rc=1; done
  [ $rc = 0 ] || log "TRAINING FAILED: $m $tag (see $D/train_${m}_${tag}_*.log)"
  return $rc
}

checks() {  # $1 run dir, $2 name: check I + bootstrap on the device, then check R on the CPU
  $PY -I analysis/pancan/check_i.py $1 --device $DEVICE > $D/check_i_$2.log 2>&1; echo "EXIT $?" >> $D/check_i_$2.log
  $PY -I analysis/pancan/check_i_bootstrap.py $1/shapley --B $B > $D/check_i_boot_$2.log 2>&1
  echo "EXIT $?" >> $D/check_i_boot_$2.log
  wait_mem 45
  OMP_NUM_THREADS=4 $PY -I analysis/pancan/check_r.py $1 $CHECKR > $D/check_r_$2.log 2>&1; echo "EXIT $?" >> $D/check_r_$2.log
}

# ---- wait: the Beast's own slides done, and the hospital share uploaded (share/DONE.txt on HF)
if real && ! is_done wait; then
  log "waiting for the pre-processing run and the hospital share"
  until [ "$($PILOT -c "
import sqlite3; c = sqlite3.connect('file:$PAN/ledger.sqlite?mode=ro', uri=True)
print(c.execute(\"select count(*) from slides where state in ('pending','downloading','downloaded','processing')\").fetchone()[0])")" = "0" ]; do sleep 900; done
  log "Beast slides done"
  until $PILOT -c "
import sys
from huggingface_hub import HfApi
sys.exit(0 if 'share/DONE.txt' in HfApi().list_repo_files('Sorkwos/pancan-bags-stroma', repo_type='dataset') else 1)" 2>/dev/null
  do sleep 900; done
  done_ wait
fi

# ---- pull_share: the hospital share from HF, file by file under the rate limit; stops unless every file arrived
if real && ! is_done pull_share; then
  $PILOT -I preprocessing/beast_runner/pull_share.py >> $D/pull_share.log 2>&1 || { log "stopping: share pull incomplete"; exit 1; }
  done_ pull_share
fi

# ---- labels: stroma-kept labels, plain bags and tissue features for every Beast slide (share slides came by HF)
if real && ! is_done labels; then
  nice -n 5 $PILOT -I analysis/tissue/label_run.py stroma > $D/labels.log 2>&1
  nice -n 5 $PILOT -I -c 'import sys; sys.path.insert(0, "."); from analysis.pancan.bags import main; main("stroma", workers=8)' >> $D/labels.log 2>&1
  OMP_NUM_THREADS=2 nice -n 5 $PY -I -c 'import sys; sys.path.insert(0, "."); from analysis.pancan.info_kinds import features; features("stroma", workers=8)' >> $D/labels.log 2>&1
  nb=$(find $PAN/bags_stroma -name '*.pt' | wc -l); ni=$(find $PAN/info_kinds_stroma -name '*.npz' | wc -l)
  log "bags: $nb; tissue features: $ni"
  [ "$nb" -ge "$MIN_BAGS" ] || { log "stopping: $nb bags, expected at least $MIN_BAGS"; exit 1; }
  done_ labels
fi

# ---- train_a: the two strongest models that passed check I on 1,853 slides
if ! is_done train_a; then
  train ours $OUT_A ${S}_rw1e-2 "$SPLITS" $RW & p1=$!
  train experts_cal $OUT_F ${S}_rw1e-2 "$SPLITS" $RW & p2=$!
  wait $p1 && wait $p2 || { log "stopping: train_a incomplete"; exit 1; }
  done_ train_a
fi

# ---- checks_a: checks I and R on both; the frozen tissue family of check E (does not depend on a model)
if ! is_done checks_a; then
  checks $OUT_A/stroma/ours/${S}_rw1e-2 ours_${S}_rw &
  checks $OUT_F/stroma/experts_cal/${S}_rw1e-2 experts_cal_${S} &
  if real; then
    $PY -I analysis/pancan/check_e_interp.py stroma > $D/check_e_tissue.log 2>&1; echo "EXIT $?" >> $D/check_e_tissue.log
  fi
  wait
  done_ checks_a
fi

# ---- cells: the cell tier, model chosen by the frozen rule (cells_model_choice.txt is written at Nov 30 23:59)
if real && ! is_done cells; then
  M=$(cat $PAN/cells_model_choice.txt 2>/dev/null || echo hovernet)
  if [ "$M" = "histoplus" ]; then ENV=/home/users/juan/envs/cells; else ENV=/home/users/juan/envs/cellsfb; fi
  log "cell model: $M"
  OMP_NUM_THREADS=2 $ENV/bin/python -I analysis/pancan/cells_run.py $M 12 > $D/cells_run.log 2>&1; echo "EXIT $?" >> $D/cells_run.log
  $PY -I analysis/pancan/check_e_cell.py prognostic $M > $D/check_e_cell.log 2>&1
  $PY -I analysis/pancan/check_e_cell.py explains $M $OUT_A/stroma/ours/${S}_rw1e-2 $OUT_F/stroma/experts_cal/${S}_rw1e-2 \
    >> $D/check_e_cell.log 2>&1
  echo "EXIT $?" >> $D/check_e_cell.log
  done_ cells
fi

# ---- train_b + checks_b: the paper's setting (the model that failed check I), ABMIL, the second calibrated model
if real && ! is_done train_b; then
  train ours $OUT_A $S "$SPLITS" & p1=$!
  train abmil $OUT_A $S "$SPLITS" & p2=$!
  wait $p1 && wait $p2 || { log "stopping: train_b incomplete"; exit 1; }
  train experts_calpair $OUT_F ${S}_rw1e-2 "$SPLITS" $RW || { log "stopping: train_b incomplete"; exit 1; }
  done_ train_b
fi
if real && ! is_done checks_b; then
  checks $OUT_A/stroma/ours/$S ours_$S &
  (wait_mem 45; OMP_NUM_THREADS=4 $PY -I analysis/pancan/check_r.py $OUT_A/stroma/abmil/$S > $D/check_r_abmil_$S.log 2>&1;
   echo "EXIT $?" >> $D/check_r_abmil_$S.log) &
  checks $OUT_F/stroma/experts_calpair/${S}_rw1e-2 experts_calpair_$S &
  wait
  done_ checks_b
fi

# ---- curve: the paper's model at 1e-2 on the frozen event-count subsets, 5 rounds per point, then its checks
if real && ! is_done curve; then
  for sub in e150_r0 e150_r1 e150_r2 e300_r0 e300_r1 e300_r2 e600_r0 e600_r1 e600_r2 e1200_r0 e1200_r1 e1200_r2; do
    train ours $OUT_A curve_${sub}_rw1e-2 "0:5" --subset $sub $RW || { log "stopping: curve $sub incomplete"; exit 1; }
  done
  for sub in e150_r0 e150_r1 e150_r2 e300_r0 e300_r1 e300_r2 e600_r0 e600_r1 e600_r2 e1200_r0 e1200_r1 e1200_r2; do
    checks $OUT_A/stroma/ours/curve_${sub}_rw1e-2 curve_$sub &
    while [ "$(jobs -r | wc -l)" -ge 3 ]; do sleep 120; done
  done
  wait
  done_ curve
fi

# ---- planted: stroma-only planted signal on the full cohort (learnability is printed before training)
if real && ! is_done planted; then
  $PY -I analysis/pancan/planted.py make stroma stroma 0.75 --specific > $D/planted.log 2>&1
  train ours $OUT_A planted_stroma_c75_specific_rw1e-2 "$SPLITS" $RW \
    --outcome $PAN/planted/stroma_stroma_c75_specific.csv
  R=$OUT_A/stroma/ours/planted_stroma_c75_specific_rw1e-2
  $PY -I analysis/pancan/check_i.py $R --device $DEVICE >> $D/planted.log 2>&1
  $PY -I analysis/pancan/check_i_bootstrap.py $R/shapley --B $B >> $D/planted.log 2>&1
  $PY -I analysis/pancan/planted.py report $R/shapley/region_shapley.json stroma >> $D/planted.log 2>&1
  done_ planted
fi

log "after_run: all stages given are done"
