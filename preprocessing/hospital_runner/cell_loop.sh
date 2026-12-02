#!/bin/bash
# medomics-juan cell loop (tmux ccell): HoVer-Net pass, HistoPLUS pass, janitor, until the GDC service is finished.
P=/data/processed/juan/pancan; L=$P/logs; H=$HOME/hospital_runner; LED=$P/cells_ledger.sqlite
cd $HOME/tissue
until grep -q 'all slides finished' $L/cells_download.log 2>/dev/null; do
  $HOME/envs/cellsfb/bin/python -I analysis/pancan/cells_run.py hovernet 12 --ledger $LED --state downloaded >> $L/cells_hovernet.log 2>&1
  $HOME/envs/cells/bin/python -I analysis/pancan/cells_run.py histoplus --ledger $LED --state downloaded >> $L/cells_histoplus.log 2>&1
  $HOME/envs/pilot/bin/python -I $H/cells_hospital.py janitor >> $L/cells_janitor.log 2>&1
  sleep 60
done
$HOME/envs/cellsfb/bin/python -I analysis/pancan/cells_run.py hovernet 12 --ledger $LED --state downloaded >> $L/cells_hovernet.log 2>&1
$HOME/envs/cells/bin/python -I analysis/pancan/cells_run.py histoplus --ledger $LED --state downloaded >> $L/cells_histoplus.log 2>&1
$HOME/envs/pilot/bin/python -I $H/cells_hospital.py janitor >> $L/cells_janitor.log 2>&1
echo "$(date '+%F %T') CELL LOOP FINISHED" >> $L/cells_janitor.log
