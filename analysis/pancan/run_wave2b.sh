#!/usr/bin/env bash
# Wave 2b (2026-11-26 06:50). systemd-oomd killed wave 2 at 06:07 (RAM and swap full; 48 processes). Resumed with 2
# loader workers (the loader has no randomness, so the results do not change; finished rounds are skipped). To free
# RAM, the graph test (arrgraph) and rw1853's check R were stopped at 06:45; they restart when the training here ends.
export HF_HOME=/data/scratch/juan/cache/huggingface TMPDIR=/data/scratch/juan/tmp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /home/users/juan/tissue
L=/data/processed/juan/pancan/logs; PY=/home/users/juan/envs/audit/bin/python
F=/data/processed/juan/pancan/runs_fusion/stroma; R=$F/experts_pen/n1853_rw1e-2
RW=/data/processed/juan/pancan/runs_audit/stroma/ours/n1853_rw1e-2
for f in screen_experts_nomix_s5_rw1e-2 screen_experts_pen_s5_rw1e-2_cd0.2; do cp $L/$f.log $L/$f.killed0607.log; done
/home/users/juan/run_screen.sh experts_nomix s5_rw1e-2 --rw-lr 1e-2 --workers 2 &
/home/users/juan/run_screen.sh experts_pen s5_rw1e-2_cd0.2 --rw-lr 1e-2 --comp-drop 0.2 --workers 2 &
P=()
for r in 5:10 10:15 15:20; do
  echo "=== resumed $(date) after the 06:07 oomd kill, 2 workers" >> $L/pen1853_${r/:/-}.log
  $PY -I analysis/pancan/train.py --model experts_pen --variant stroma --rounds $r --epochs 30 --device cuda --workers 2 --out /data/processed/juan/pancan/runs_fusion --tag n1853_rw1e-2 --rw-lr 1e-2 >> $L/pen1853_${r/:/-}.log 2>&1 &
  P+=($!)
done
wait "${P[@]}"
echo "$(date) training done" >> $L/pen1853_done.txt
# the two jobs stopped at 06:45 come back now (rounds with oob.npz are skipped)
for f in arr1853b_ours_graph_0-10 arr1853b_ours_graph_10-20; do cp $L/$f.log $L/$f.killed0645.log; done
tmux new-session -d -s arrgraph "bash /home/users/juan/run_arr1853_graph.sh"
mkdir -p $RW/old_killed_0645; mv $RW/med3pa_clinical_q50 $RW/old_killed_0645/ 2>/dev/null
tmux new-session -d -s rw1853r "cd /home/users/juan/tissue; OMP_NUM_THREADS=4 TMPDIR=$TMPDIR HF_HOME=$HF_HOME $PY -I analysis/pancan/check_r.py $RW > $L/rw1853_check_r.log 2>&1; echo EXIT \$? >> $L/rw1853_check_r.log; echo \"\$(date) ALL_DONE\" >> $L/rw1853_done.txt"
$PY -I analysis/pancan/check_i.py $R --device cuda > $L/pen1853_check_i.log 2>&1; echo "EXIT $?" >> $L/pen1853_check_i.log
$PY -I analysis/pancan/check_i_bootstrap.py $R/shapley --B 1000 > $L/pen1853_check_i_boot.log 2>&1; echo "EXIT $?" >> $L/pen1853_check_i_boot.log
echo "$(date) check I done" >> $L/pen1853_done.txt
OMP_NUM_THREADS=4 $PY -I analysis/pancan/check_r.py $R > $L/pen1853_check_r.log 2>&1; echo "EXIT $?" >> $L/pen1853_check_r.log
echo "$(date) ALL_DONE" >> $L/pen1853_done.txt
wait
