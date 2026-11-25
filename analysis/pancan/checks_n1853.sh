#!/usr/bin/env bash
# Audit checks on the 1,853-slide runs, each as soon as its model has all 20 rounds (2026-11-24 night).
export HF_HOME=/data/scratch/juan/cache/huggingface TMPDIR=/data/scratch/juan/tmp OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd /home/users/juan/tissue
L=/data/processed/juan/pancan/logs; R=/data/processed/juan/pancan/runs_audit/stroma; PY=/home/users/juan/envs/audit/bin/python
n() { ls $R/$1/n1853/round_*/oob.npz 2>/dev/null | wc -l; }
until [ "$(n abmil)" -ge 20 ]; do sleep 120; done
echo "$(date) abmil 20 rounds" >> $L/n1853_checks.txt
($PY -I analysis/pancan/check_r.py $R/abmil/n1853 > $L/n1853_check_r_abmil.log 2>&1; echo "EXIT $?" >> $L/n1853_check_r_abmil.log) &
until [ "$(n ours)" -ge 20 ]; do sleep 120; done
echo "$(date) ours 20 rounds" >> $L/n1853_checks.txt
($PY -I analysis/pancan/check_r.py $R/ours/n1853 > $L/n1853_check_r_ours.log 2>&1; echo "EXIT $?" >> $L/n1853_check_r_ours.log) &
$PY -I analysis/pancan/check_i.py $R/ours/n1853 --device cuda > $L/n1853_check_i.log 2>&1; echo "EXIT $?" >> $L/n1853_check_i.log
$PY -I analysis/pancan/check_i_bootstrap.py $R/ours/n1853/shapley --B 1000 > $L/n1853_check_i_boot.log 2>&1; echo "EXIT $?" >> $L/n1853_check_i_boot.log
wait
echo "$(date) CHECKS_DONE" >> $L/n1853_checks.txt
