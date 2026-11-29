#!/bin/bash
# HistoAtlas family of check E (spec docs/superpowers/specs/2026-11-29-check-e-histoatlas.md), next to after_run.sh
# (which is already running and must not be edited in place). Beast, tmux afterha.
cd /home/users/juan/tissue
export HF_HOME=/data/scratch/juan/cache/huggingface TMPDIR=/data/scratch/juan/tmp OMP_NUM_THREADS=4
PAN=/data/processed/juan/pancan; D=$PAN/logs/after_run; PY=/home/users/juan/envs/audit/bin/python
mkdir -p $D
until [ -f $D/checks_a.done ]; do sleep 900; done
$PY -I analysis/pancan/check_e_histoatlas.py prognostic > $D/check_e_histoatlas.log 2>&1
$PY -I analysis/pancan/check_e_histoatlas.py explains $PAN/runs_audit/stroma/ours/full_rw1e-2 \
  $PAN/runs_fusion/stroma/experts_cal/full_rw1e-2 >> $D/check_e_histoatlas.log 2>&1
echo "EXIT $?" >> $D/check_e_histoatlas.log
until [ -f $D/cells.done ]; do sleep 900; done
M=$(cat $PAN/cells_model_choice.txt 2>/dev/null || echo hovernet)
$PY -I analysis/pancan/check_e_histoatlas.py agreement $M >> $D/check_e_histoatlas.log 2>&1
echo "$(date '+%F %T') stage histoatlas done" | tee -a $D/after_run.log
touch $D/histoatlas.done
