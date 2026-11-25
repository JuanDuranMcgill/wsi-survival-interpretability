#!/usr/bin/env bash
# medomics-juan's share of the pan-carcinoma pre-processing. Run once in tmux (session hstart).
# Downloads start at once (no login needed); the GPU service starts when Juan's Hugging Face login exists
# (CONCH and UNI-2 are gated). Log: /data/processed/juan/pancan/logs/hospital_start.log
set -u
export PATH="$HOME/.local/bin:$PATH"
H=$HOME/hospital_runner; P=/data/processed/juan/pancan; L=$P/logs
PY=$HOME/envs/pilot/bin/python; HF=$HOME/envs/pilot/bin/hf
SHARE_FROM=5440   # the last 1,500 of 6,940 slides in manifest_order.csv
mkdir -p "$L"
log() { echo "$(date '+%F %T') $*" >> "$L/hospital_start.log"; }

awk -F, -v s=$SHARE_FROM 'NR==1 || $1+0>=s' "$H/manifest_order.csv" > "$P/manifest_order_share.csv"
log "share: $(($(wc -l < "$P/manifest_order_share.csv") - 1)) slides from order $SHARE_FROM"
ssh -o BatchMode=yes -o ConnectTimeout=60 jduran@100.111.31.6 \
  "/home/users/juan/envs/pilot/bin/python -I /home/users/juan/mark_remote.py $SHARE_FROM" >> "$L/hospital_start.log" 2>&1 \
  || { log "could not mark the share on the Beast: NOT starting (the Beast would process the same slides)"; exit 1; }

tmux new-session -d -s hdl "cd $H; while true; do $PY -I hospital_runner.py download >> $L/download.log 2>&1; sleep 30; done"
log "download service started (tmux hdl); waiting for the Hugging Face login"

until [ -s "$HOME/.cache/huggingface/token" ] && ! "$HF" auth whoami 2>&1 | grep -qi "not logged"; do sleep 60; done
log "login found"
for i in 1 2 3; do "$HF" download MahmoodLab/conch >> "$L/hospital_start.log" 2>&1 && break; sleep 60; done
for i in 1 2 3; do "$HF" download MahmoodLab/UNI2-h pytorch_model.bin >> "$L/hospital_start.log" 2>&1 && break; sleep 60; done
log "models cached"

tmux new-session -d -s hproc "cd $H; while true; do $PY -I hospital_runner.py process >> $L/process.log 2>&1; sleep 30; done"
log "process service started (tmux hproc)"

for repo in pancan-bags-stroma pancan-bags-stroma-ctx; do
  d=$P/bags_${repo#pancan-bags-}; d=${d//-/_}
  "$HF" download "Sorkwos/$repo" --repo-type dataset --local-dir "$d" >> "$L/hospital_start.log" 2>&1
  log "bags $repo -> $d: $(find "$d" -name '*.pt' | wc -l) files"
done
log "done"
