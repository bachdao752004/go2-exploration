#!/usr/bin/env bash
# Memory guard for an unattended campaign on a laptop: every 15 s log MemAvailable to results/logs/mem_guard.log;
# if it stays below MIN_MB (default 1200) for 2 samples in a row, stop the campaign (its process group) and the
# running ./run.sh (SIGINT: it cleans up), so the machine does not freeze. Exits when the campaign is gone.
#   deployment/gazebo/mem_guard.sh <campaign pid file> [MIN_MB]
PIDFILE=$1; MIN_MB=${2:-1200}
LOG="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/results/logs/mem_guard.log"
low=0
while true; do
    PG=$(cat "$PIDFILE" 2>/dev/null) || exit 0
    kill -0 -- -"$PG" 2>/dev/null || { echo "$(date '+%F %T') campaign $PG gone, guard exits" >> "$LOG"; exit 0; }
    avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    echo "$(date '+%F %T') avail ${avail} MB" >> "$LOG"
    if (( avail < MIN_MB )); then low=$((low + 1)); else low=0; fi
    if (( low >= 2 )); then
        echo "$(date '+%F %T') LOW MEMORY (${avail} MB): stopping campaign $PG" >> "$LOG"
        kill -TERM -- -"$PG" 2>/dev/null
        sleep 3
        for pid in $(ps -eo pid=,args= | awk '$2 == "bash" && $3 == "./run.sh" && $4 == "gazebo" {print $1}'); do kill -INT "$pid"; done
        exit 0
    fi
    sleep 15
done
