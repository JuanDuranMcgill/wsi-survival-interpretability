#!/usr/bin/env bash
# Checks I and R again on the n1853 runs after the 2026-11-25 fixes (one epoch for both checks; check R pools rounds on
# one scale). The old outputs are kept in old_before_fix/.
export HF_HOME=/data/scratch/juan/cache/huggingface TMPDIR=/data/scratch/juan/tmp OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd /home/users/juan/tissue
L=/data/processed/juan/pancan/logs; PY=/home/users/juan/envs/audit/bin/python
R=/data/processed/juan/pancan/runs_audit/stroma
for m in ours abmil; do
  mkdir -p $R/$m/n1853/old_before_fix
  mv $R/$m/n1853/check_r_clinical.json $R/$m/n1853/med3pa_clinical_* $R/$m/n1853/old_before_fix/ 2>/dev/null
done
mv $R/ours/n1853/shapley $R/ours/n1853/old_before_fix/shapley
($PY -I analysis/pancan/check_r.py $R/abmil/n1853 > $L/fix_check_r_abmil.log 2>&1; echo "EXIT $?" >> $L/fix_check_r_abmil.log) &
($PY -I analysis/pancan/check_r.py $R/ours/n1853 > $L/fix_check_r_ours.log 2>&1; echo "EXIT $?" >> $L/fix_check_r_ours.log) &
$PY -I analysis/pancan/check_i.py $R/ours/n1853 --device cuda > $L/fix_check_i.log 2>&1; echo "EXIT $?" >> $L/fix_check_i.log
$PY -I analysis/pancan/check_i_bootstrap.py $R/ours/n1853/shapley --B 1000 > $L/fix_check_i_boot.log 2>&1; echo "EXIT $?" >> $L/fix_check_i_boot.log
wait
echo "$(date) RECHECK_DONE" >> $L/fix_checks.txt
