#!/usr/bin/env bash
# Restart the graph test (stopped at 08:50 for RAM) when the CPU ours/ours_ctx runs of the same test finish.
until grep -q ALL_DONE /data/processed/juan/pancan/logs/arr1853_done.txt 2>/dev/null; do sleep 300; done
bash /home/users/juan/run_arr1853_graph.sh
