#!/usr/bin/env bash
# The paper's model with free region weights (--rw-lr 1e-2, 10x), 1,853 slides, 20 rounds; then checks I and R.
export HF_HOME=/data/scratch/juan/cache/huggingface TMPDIR=/data/scratch/juan/tmp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /home/users/juan/tissue
L=/data/processed/juan/pancan/logs; PY=/home/users/juan/envs/audit/bin/python
R=/data/processed/juan/pancan/runs_audit/stroma/ours/n1853_rw1e-2
for r in 0:10 10:20; do
  $PY -I analysis/pancan/train.py --model ours --variant stroma --rounds $r --epochs 30 --device cuda --workers 4 --out /data/processed/juan/pancan/runs_audit --tag n1853_rw1e-2 --rw-lr 1e-2 > $L/rw1853_${r/:/-}.log 2>&1 &
done
wait
echo "$(date) training done" >> $L/rw1853_done.txt
$PY -I analysis/pancan/check_i.py $R --device cuda > $L/rw1853_check_i.log 2>&1; echo "EXIT $?" >> $L/rw1853_check_i.log
$PY -I analysis/pancan/check_i_bootstrap.py $R/shapley --B 1000 > $L/rw1853_check_i_boot.log 2>&1; echo "EXIT $?" >> $L/rw1853_check_i_boot.log
echo "$(date) check I done" >> $L/rw1853_done.txt
OMP_NUM_THREADS=4 $PY -I analysis/pancan/check_r.py $R > $L/rw1853_check_r.log 2>&1; echo "EXIT $?" >> $L/rw1853_check_r.log
echo "$(date) ALL_DONE" >> $L/rw1853_done.txt
