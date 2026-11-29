#!/bin/bash
# The cell tier's frozen model rule (spec docs/superpowers/specs/2026-11-27-check-e-cell-tier-design.md, "Frozen"):
# HistoPLUS if Owkin has granted access by 2026-11-30 23:59 Montreal time, otherwise HoVer-Net. Beast, tmux cellrule.
# Sleeps until that time, tries to download a HistoPLUS file with Juan's Hugging Face login, writes the choice.
PAN=/data/processed/juan/pancan
until [ "$(TZ=America/Montreal date +%Y%m%d%H%M)" -ge 202611302359 ]; do sleep 300; done
if HF_HOME=/data/scratch/juan/cache/huggingface /home/users/juan/envs/cells/bin/python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('Owkin-Bioptimus/histoplus', 'config.json', cache_dir='/data/scratch/juan/cache/hp_rule')" 2>/dev/null; then
  CHOICE=histoplus
else
  CHOICE=hovernet
fi
rm -rf /data/scratch/juan/cache/hp_rule
echo $CHOICE > $PAN/cells_model_choice.txt
echo "$(TZ=America/Montreal date '+%F %T %Z') cell model by the frozen rule: $CHOICE" >> $PAN/logs/cells_model_choice.log
