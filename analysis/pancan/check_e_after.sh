#!/usr/bin/env bash
# Runs check E by itself once the pathomic extraction ends (2026-11-26, Juan: it must finish even if Claude stops).
export HF_HOME=/data/scratch/juan/cache/huggingface TMPDIR=/data/scratch/juan/tmp OMP_NUM_THREADS=4
cd /home/users/juan/tissue
L=/data/processed/juan/pancan/logs; PY=/home/users/juan/envs/audit/bin/python
until grep -q "^EXIT" $L/pathomics_run.log 2>/dev/null; do sleep 300; done
$PY -I analysis/pancan/check_e.py table > $L/check_e_table.log 2>&1; echo "EXIT $?" >> $L/check_e_table.log
for r in runs_audit/stroma/ours/n1853_rw1e-2 runs_fusion/stroma/experts_cal/n1853_rw1e-2 runs_fusion/stroma/experts_calpair/n1853_rw1e-2 runs_audit/stroma/ours/n1853 runs_audit/stroma/abmil/n1853; do
  n=$(echo $r | cut -d/ -f3-4 | tr / _)
  $PY -I analysis/pancan/check_e.py /data/processed/juan/pancan/$r > $L/check_e_$n.log 2>&1; echo "EXIT $?" >> $L/check_e_$n.log
done
echo "$(date) ALL_DONE" >> $L/check_e_done.txt
