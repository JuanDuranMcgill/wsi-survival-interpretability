#!/usr/bin/env bash
# Graph/context test on the 1,853-slide cohort (CPU; the GPU stays with pre-processing). Rounds 0-9 of the 1,052-slide
# run (runs_arrangement/.../all_ctx) stay as they are; this is a separate 20-round set, tag n1853.
export HF_HOME=/data/scratch/juan/cache/huggingface TMPDIR=/data/scratch/juan/tmp OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
cd /home/users/juan/tissue
L=/data/processed/juan/pancan/logs
for m in ours ours_graph ours_ctx; do for r in 0:10 10:20; do
  /home/users/juan/envs/audit/bin/python -I analysis/pancan/train.py --model $m --variant stroma --bags _ctx --rounds $r --epochs 30 --device cpu --workers 2 --out /data/processed/juan/pancan/runs_arrangement --tag n1853 > $L/arr1853_${m}_${r/:/-}.log 2>&1 &
done; done
wait
echo ALL_DONE >> $L/arr1853_done.txt
