#!/usr/bin/env bash
# Graph part of the graph/context test, 1,853 slides, with the hop weights free (--beta-lr 1e-2; the paper kept them
# at 3e-5 where they never moved). Region weights as in ours and ours_ctx of the same test (1e-3).
export HF_HOME=/data/scratch/juan/cache/huggingface TMPDIR=/data/scratch/juan/tmp OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
cd /home/users/juan/tissue
L=/data/processed/juan/pancan/logs
for r in 0:10 10:20; do
  /home/users/juan/envs/audit/bin/python -I analysis/pancan/train.py --model ours_graph --variant stroma --bags _ctx --rounds $r --epochs 30 --device cpu --workers 2 --out /data/processed/juan/pancan/runs_arrangement --tag n1853 --beta-lr 1e-2 > $L/arr1853b_ours_graph_${r/:/-}.log 2>&1 &
done
wait
echo ALL_DONE >> $L/arr1853b_done.txt
