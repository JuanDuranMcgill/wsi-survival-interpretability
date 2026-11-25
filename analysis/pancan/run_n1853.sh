#!/usr/bin/env bash
export HF_HOME=/data/scratch/juan/cache/huggingface TMPDIR=/data/scratch/juan/tmp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /home/users/juan/tissue
L=/data/processed/juan/pancan/logs
for m in ours abmil; do for r in 0:10 10:20; do
  /home/users/juan/envs/audit/bin/python -I analysis/pancan/train.py --model $m --variant stroma --rounds $r --epochs 30 --device cuda --workers 4 --out /data/processed/juan/pancan/runs_audit --tag n1853 > $L/n1853_${m}_${r/:/-}.log 2>&1 &
done; done
wait
echo ALL_DONE >> $L/n1853_done.txt
