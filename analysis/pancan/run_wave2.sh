#!/usr/bin/env bash
# Wave 2 (2026-11-26 night). experts_pen passed check I faithful on the screen (rounds 0-4, rho 0.9), so: its full
# 20-round run (rounds 0-4 copied from the screen, same settings), then checks I (+bootstrap) and R. Next to it two
# screens: experts_nomix (purely additive tissues) and experts_pen with compartment dropout 0.2.
export HF_HOME=/data/scratch/juan/cache/huggingface TMPDIR=/data/scratch/juan/tmp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /home/users/juan/tissue
L=/data/processed/juan/pancan/logs; PY=/home/users/juan/envs/audit/bin/python
F=/data/processed/juan/pancan/runs_fusion/stroma
R=$F/experts_pen/n1853_rw1e-2
mkdir -p $R
cp -a $F/experts_pen/s5_rw1e-2/meta.json $F/experts_pen/s5_rw1e-2/round_00[0-4] $R/
/home/users/juan/run_screen.sh experts_nomix s5_rw1e-2 --rw-lr 1e-2 &
/home/users/juan/run_screen.sh experts_pen s5_rw1e-2_cd0.2 --rw-lr 1e-2 --comp-drop 0.2 &
for r in 5:10 10:15 15:20; do
  $PY -I analysis/pancan/train.py --model experts_pen --variant stroma --rounds $r --epochs 30 --device cuda --workers 4 --out /data/processed/juan/pancan/runs_fusion --tag n1853_rw1e-2 --rw-lr 1e-2 > $L/pen1853_${r/:/-}.log 2>&1 &
done
wait %3 %4 %5
echo "$(date) training done" >> $L/pen1853_done.txt
$PY -I analysis/pancan/check_i.py $R --device cuda > $L/pen1853_check_i.log 2>&1; echo "EXIT $?" >> $L/pen1853_check_i.log
$PY -I analysis/pancan/check_i_bootstrap.py $R/shapley --B 1000 > $L/pen1853_check_i_boot.log 2>&1; echo "EXIT $?" >> $L/pen1853_check_i_boot.log
echo "$(date) check I done" >> $L/pen1853_done.txt
OMP_NUM_THREADS=4 $PY -I analysis/pancan/check_r.py $R > $L/pen1853_check_r.log 2>&1; echo "EXIT $?" >> $L/pen1853_check_r.log
echo "$(date) ALL_DONE" >> $L/pen1853_done.txt
wait
