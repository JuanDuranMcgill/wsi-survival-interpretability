#!/usr/bin/env bash
# Screen of a fusion model: 1,853 slides, rounds 0-4, 30 epochs, then check I on those rounds.
#   run_screen.sh <kind> <tag> [extra train.py args...]
export HF_HOME=/data/scratch/juan/cache/huggingface TMPDIR=/data/scratch/juan/tmp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
kind=$1; tag=$2; shift 2
cd ${TISSUE:-/home/users/juan/tissue}
L=/data/processed/juan/pancan/logs; PY=${PY:-/home/users/juan/envs/audit/bin/python}
OUT=/data/processed/juan/pancan/runs_fusion
$PY -I analysis/pancan/train.py --model $kind --variant stroma --rounds 0:5 --epochs 30 --device cuda --workers 4 --out $OUT --tag $tag "$@" > $L/screen_${kind}_${tag}.log 2>&1
echo "EXIT $?" >> $L/screen_${kind}_${tag}.log
$PY -I analysis/pancan/check_i.py $OUT/stroma/$kind/$tag --device cuda > $L/screen_${kind}_${tag}_check_i.log 2>&1
echo "EXIT $?" >> $L/screen_${kind}_${tag}_check_i.log
echo "$(date) $kind $tag DONE" >> $L/screen_done.txt
