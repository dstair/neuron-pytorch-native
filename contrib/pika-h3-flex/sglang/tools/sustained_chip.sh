#!/bin/bash
# sustained_chip.sh KIND SECONDS [ROWS] [CORES]: tools/sustained_rate.py on every core of one chip at once
# (default cores 0-3: the chip's power limit is what is being measured), with tools/powmon.sh
# sampling the device's power. Logs: /data/logs/sustained_<TAG>_c<core>.log, power_sustained_<TAG>.log,
# TAG = $TAG or KIND (":" -> "_"). EXTRA_ENV: more docker run flags (e.g. "-e PIKA_FP8_N_TILE=256").
KIND=$1 SECONDS_=$2 ROWS=${3:-37735} CORES=${4:-0 1 2 3}
TAG=${TAG:-${KIND//:/_}}
export IMAGE=${IMAGE:-sglang-neuron-pika:v0.1.0}
pkill -f powmon.sh; rm -f /data/logs/power_sustained_"$TAG".log
setsid nohup /data/bench/powmon.sh /data/logs/power_sustained_"$TAG".log 5 >/dev/null 2>&1 < /dev/null &
DEVICES=$(for d in /dev/neuron*; do printf -- '--device %s ' "$d"; done)
run() {  # run CORE SECONDS
  sudo docker rm -f "sus_$1" >/dev/null 2>&1
  # shellcheck disable=SC2086
  sudo docker run -d --name "sus_$1" --ipc=host $DEVICES -e NEURON_RT_VISIBLE_CORES=$1 \
    -v /data/sglang-neuron/sglang_neuron:/usr/local/lib/python3.14/site-packages/sglang_neuron:ro \
    -v /data/bench:/bench -v ${CACHE:-/data/cache}:/cache -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e TORCH_NEURONX_NEFF_CACHE_DIR=/cache/neff -e TORCH_NEURONX_HLO_CACHE_DIR=/cache/hlo -e NKI_COMPILE_CACHE_URL=/cache/nki $EXTRA_ENV \
    --entrypoint python3 "$IMAGE" /bench/tools/sustained_rate.py "$KIND" "$2" "$ROWS" >/dev/null
}
# Compile once on one core (concurrent compiles of one graph would race on the cache), then all at once.
first=${CORES%% *}; run "$first" 1; sudo docker wait "sus_$first" >/dev/null
sudo docker logs "sus_$first" 2>&1 | grep -E "SUMMARY|Error" | tail -2
for c in $CORES; do run "$c" "$SECONDS_"; done
for c in $CORES; do sudo docker wait "sus_$c" >/dev/null; sudo docker logs "sus_$c" > /data/logs/sustained_"$TAG"_c"$c".log 2>&1; done
pkill -f powmon.sh
grep -h SUMMARY /data/logs/sustained_"$TAG"_c*.log
