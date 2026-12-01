#!/bin/bash
# Watchdog for after_run.sh (Beast, tmux afterwatch): starts it detached, and restarts it if it dies before logging
# "all stages given are done". after_run.sh is idempotent (stage markers, rounds already trained are skipped, one lock
# per training split, a lock for itself), so a restart picks up where it stopped. Gives up after 5 restarts.
D=/data/processed/juan/pancan/logs/after_run
S=/home/users/juan/tissue/preprocessing/beast_runner/after_run.sh
n=0
mkdir -p $D
until grep -q "all stages given are done" $D/after_run.log 2>/dev/null; do
  if ! pgrep -f "bash $S" > /dev/null; then
    if [ $n -ge 5 ]; then
      echo "$(date '+%F %T') watchdog: after_run died 5 times; stopped, needs attention" >> $D/after_run.log
      exit 1
    fi
    [ $n -gt 0 ] && echo "$(date '+%F %T') watchdog: after_run not running; restart $n" >> $D/after_run.log
    setsid nohup bash $S >> $D/after_run_console.log 2>&1 < /dev/null &
    n=$((n + 1))
  fi
  sleep 600
done
echo "$(date '+%F %T') watchdog: after_run finished" >> $D/after_run.log
