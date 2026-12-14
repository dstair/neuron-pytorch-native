#!/bin/bash
# prof_neff.sh NEFF_PREFIX TAG WORKERS [CORES]: capture one cached NEFF (found by its hash prefix in
# /data/cache/neff) with collective replay (WORKERS workers, profile worker 0) on CORES (default
# 0-(WORKERS-1)), then its engine summary JSON and the parquet (neuron-model-profiling workflow).
# Capture-replay uses synthetic inputs; these per-block graphs have no data-dependent loops.
set -uo pipefail
PFX=$1 TAG=$2 WK=$3 CORES=${4:-0-$(($3 - 1))}
W=/data/prof; mkdir -p $W/data
NEFF=$(sudo find /data/cache/neff -name "$PFX*.neff" | head -1)
[ -n "$NEFF" ] || { echo "no NEFF $PFX"; exit 1; }
sudo cp "$NEFF" $W/$TAG.neff && sudo chown ubuntu:ubuntu $W/$TAG.neff
IMAGE=${IMAGE:-sglang-neuron-pika:v0.1.0}
DEVICES=$(for d in /dev/neuron*; do printf -- '--device %s ' "$d"; done)
echo "START $(date -u +%T) capture $TAG <- $NEFF on cores $CORES"
sudo docker run --rm --privileged $DEVICES -e NEURON_RT_VISIBLE_CORES=$CORES -v $W:/work -w /work --entrypoint bash $IMAGE -c "
  neuron-explorer capture -n /work/$TAG.neff -s /work/$TAG.ntff \
    --collectives-worker-count $WK -r $WK -i 0 --single-io --profile-nth-exec=2 --ignore-exec-errors
" > $W/cap_$TAG.log 2>&1
echo "capture exit=$? $(date -u +%T)"; ls -la $W/${TAG}*ntff* 2>&1 | head -3
sudo docker run --rm -v $W:/work -w /work --entrypoint bash $IMAGE -c "
  neuron-explorer view --output-format summary-json -n /work/$TAG.neff -s /work/${TAG}_rank_0_exec_2.ntff
" > $W/summ_$TAG.json 2> $W/summ_$TAG.err
echo "summary exit=$? $(wc -c < $W/summ_$TAG.json) bytes $(date -u +%T)"
sudo docker run --rm -v $W:/work -w /work --entrypoint bash $IMAGE -c "
  neuron-explorer view --ingest-only --data-path /work/data --display-name $TAG \
    -n /work/$TAG.neff -s /work/${TAG}_rank_0_exec_2.ntff
" > $W/ing_$TAG.log 2>&1
echo "ingest exit=$? $(date -u +%T)"; ls $W/data/profiles/global/$TAG@latest/ 2>/dev/null | head -3
