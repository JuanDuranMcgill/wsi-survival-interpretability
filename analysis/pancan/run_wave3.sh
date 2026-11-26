#!/usr/bin/env bash
# Wave 3 (2026-11-26 08:55). The calibrated experts passed check I on rounds 0-4 with rho 1.0 (faithful by
# construction), so both go to all 20 rounds: rounds 0-4 copied from the screens (same settings), rounds 5-19 in
# three chunks each, 2 loader workers (RAM; loading has no randomness, so results are unchanged). Then check I and
# its bootstrap; check R once RAM allows (each takes about 16 GB and about 11 h).
export HF_HOME=/data/scratch/juan/cache/huggingface TMPDIR=/data/scratch/juan/tmp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /home/users/juan/tissue
L=/data/processed/juan/pancan/logs; PY=/home/users/juan/envs/audit/bin/python
F=/data/processed/juan/pancan/runs_fusion/stroma
P=()
for k in experts_calpair experts_cal; do
  R=$F/$k/n1853_rw1e-2; mkdir -p $R
  cp -a $F/$k/s5_rw1e-2/meta.json $F/$k/s5_rw1e-2/round_00[0-4] $R/
  for r in 5:10 10:15 15:20; do
    $PY -I analysis/pancan/train.py --model $k --variant stroma --rounds $r --epochs 30 --device cuda --workers 2 --out /data/processed/juan/pancan/runs_fusion --tag n1853_rw1e-2 --rw-lr 1e-2 > $L/${k}1853_${r/:/-}.log 2>&1 &
    P+=($!)
  done
done
wait "${P[@]}"
echo "$(date) training done" >> $L/cal1853_done.txt
for k in experts_calpair experts_cal; do
  R=$F/$k/n1853_rw1e-2
  $PY -I analysis/pancan/check_i.py $R --device cuda > $L/${k}1853_check_i.log 2>&1; echo "EXIT $?" >> $L/${k}1853_check_i.log
  $PY -I analysis/pancan/check_i_bootstrap.py $R/shapley --B 1000 > $L/${k}1853_check_i_boot.log 2>&1; echo "EXIT $?" >> $L/${k}1853_check_i_boot.log
done
echo "$(date) check I done" >> $L/cal1853_done.txt
for k in experts_calpair experts_cal; do
  until [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -gt 45 ]; do sleep 300; done
  (OMP_NUM_THREADS=4 $PY -I analysis/pancan/check_r.py $F/$k/n1853_rw1e-2 > $L/${k}1853_check_r.log 2>&1; echo "EXIT $?" >> $L/${k}1853_check_r.log) &
  sleep 1800
done
wait
echo "$(date) ALL_DONE" >> $L/cal1853_done.txt
