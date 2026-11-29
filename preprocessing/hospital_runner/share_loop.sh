#!/bin/bash
# Hospital PC (WSL, tmux shareloop): every 2 hours, for its share of the slides: stroma-kept labels, plain stroma
# bags, tissue features (info_kinds), tile coordinates + labels, then upload to the private HF dataset (share/).
# Stops when every share slide that finished has all four outputs uploaded and the share's run is complete.
cd ~/tissue
P=/data/processed/juan/pancan
L=$P/logs
final=0
while true; do
  left=$(~/envs/pilot/bin/python -c "
import sqlite3; c = sqlite3.connect('file:$P/ledger.sqlite?mode=ro', uri=True)
print(c.execute(\"select count(*) from slides where state not in ('done','failed_download','failed_process')\").fetchone()[0])")
  [ "$left" = "0" ] && final=1
  {
    echo "=== $(date)"
    nice -n 10 ~/envs/pilot/bin/python -I -c 'import sys; sys.path.insert(0, "."); from analysis.tissue import label_run; label_run.main("stroma", workers=4)'
    nice -n 10 ~/envs/pilot/bin/python -I -c 'import sys; sys.path.insert(0, "."); from analysis.pancan.bags import main; main("stroma", workers=4)'
    OMP_NUM_THREADS=2 nice -n 10 ~/envs/audit/bin/python -I -c 'import sys; sys.path.insert(0, "."); from analysis.pancan.info_kinds import features; features("stroma", workers=4)'
    nice -n 10 ~/envs/pilot/bin/python -I preprocessing/hospital_runner/share_upload.py coords
    ~/envs/audit/bin/python -I preprocessing/hospital_runner/share_upload.py upload
    ~/envs/audit/bin/python -I preprocessing/hospital_runner/share_upload.py status
  } >> $L/share_loop.log 2>&1
  if [ "$final" = "1" ]; then
    ~/envs/audit/bin/python -I preprocessing/hospital_runner/share_upload.py done >> $L/share_loop.log 2>&1
    echo "$(date) share run complete; last pass done" >> $L/share_loop.log; break
  fi
  sleep 7200
done
echo 0 > $L/share_loop.status
