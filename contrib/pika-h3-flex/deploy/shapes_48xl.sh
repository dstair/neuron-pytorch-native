#!/bin/bash
# shapes_48xl.sh TAG TP CP N [K]: cost-per-request sweep on a trn2.48xlarge (64 logical cores, LNC2).
# N replicas of one TP x CP shape run side by side, replica r on cores r*W .. r*W+W-1 (W = TP*CP;
# chips 2i/2i+1 and 4i..4i+3 are NeuronLink neighbours). Each replica: one warm-up request (the
# process's first: NEFF loads, traces, compiles on a cold cache), then a barrier so every replica's
# K timed requests overlap (the whole box hot, as in production), then K timed 5 s t2va requests.
# Summary: tools/shapes_summary.py (box cost per request = 16 chips x window / requests).
# CORE_BASE: first core (default 0), to run a shape beside another. CACHE_ROOT: the compile cache (default /data/cache). PC: the pipeline config JSON (required). Run the shape once with N=1 first to fill the cache:
# concurrent cold compiles of the same graphs would race on the shared cache.
set -uo pipefail
TAG=$1 TP=$2 CP=$3 N=$4 K=${5:-3}
W=$((TP * CP))
: "${PC:?set PC to the pipeline config JSON}"
B=${CORE_BASE:-0}
[ $((B + N * W)) -le 64 ] || { echo "N*TP*CP = $((N * W)) > 64 cores"; exit 1; }
cd /data/bench
C=${CACHE_ROOT:-/data/cache}; mkdir -p $C/neff $C/hlo $C/nki /data/bench/out /data/logs
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron PORT=0
GO=/data/bench/out/$TAG.go
rm -f "$GO"
RUNS=5:6 OPTS=superfast+paths
for _ in $(seq "$K"); do RUNS+=,5:6; OPTS+=,superfast+paths; done
names=()
for r in $(seq 0 $((N - 1))); do
  name=${TAG}_r$r lo=$((B + r * W)) hi=$((B + r * W + W - 1))
  names+=("$name")
  sudo rm -f /dev/shm/pika-"$name"-*
  ./run_container.sh "$name" -e NEURON_RT_VISIBLE_CORES=$lo-$hi -e PIKA_SHM_TAG="$name" \
    -e NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1 ${EXTRA_ENV:-} -- \
    python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --num-gpus $W --tp-size $TP \
    --runs "$RUNS" --run-opts "$OPTS" --seed 42 --tag "${name}_" --barrier "/bench/out/$TAG.go" \
    --pipeline-config "$PC" >/dev/null
  echo "$(date -u +%T) started $name on cores $lo-$hi"
done
# Release the barrier once every live replica has finished its warm-up request.
while :; do
  ready=0 dead=0
  for n in "${names[@]}"; do
    if sudo docker logs "$n" 2>&1 | grep -q '^BENCH barrier wait'; then ready=$((ready + 1))
    elif [ "$(sudo docker inspect -f '{{.State.Running}}' "$n" 2>/dev/null)" != true ]; then dead=$((dead + 1)); fi
  done
  [ $((ready + dead)) -ge "$N" ] && break
  sleep 10
done
echo "$(date -u +%T) barrier: $ready ready, $dead dead"
touch "$GO"
for n in "${names[@]}"; do sudo docker wait "$n" >/dev/null; sudo docker logs "$n" > /data/logs/"$n".log 2>&1; done
echo "$(date -u +%T) all done"
python3 /data/bench/tools/shapes_summary.py "$TAG" /data/logs/"${TAG}"_r*.log | tee /data/logs/"$TAG".summary
