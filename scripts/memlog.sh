#!/usr/bin/env bash
# Log Ubuntu RAM and GPU memory every 30 s while training runs.
#   bash scripts/memlog.sh >> runs/mem.log &
while true; do
  ram=$(free -m | awk '/^Mem:/ {print $3 "/" $2 " MB used, " $7 " MB available"}')
  gpu=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '{print $1 "/" $2 " MB"}')
  load=$(cut -d' ' -f1 /proc/loadavg)
  echo "$(date +%H:%M:%S) RAM $ram | GPU $gpu | load $load"
  sleep 30
done
