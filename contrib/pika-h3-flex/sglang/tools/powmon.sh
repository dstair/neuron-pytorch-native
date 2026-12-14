#!/bin/bash
# powmon.sh LOG [SECONDS]: every SECONDS (10), one line per Neuron device: epoch, device, the
# driver's power utilization (status,ts,min,max,avg % over its window) and temperature.
LOG=$1 P=${2:-10}
while :; do
  t=$(date +%s)
  for d in /sys/devices/virtual/neuron_device/neuron*; do
    n=${d##*/}
    echo "$t $n $(cat $d/stats/hardware/power/utilization 2>/dev/null) T=$(tr '\n' ' ' < $d/stats/hardware/temperature 2>/dev/null)"
  done >> "$LOG"
  sleep "$P"
done
