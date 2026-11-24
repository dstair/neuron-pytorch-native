#!/bin/bash
# prof_block_3xl.sh [NEFF] [TAG]: capture one DiT block NEFF of the trn2.3xl TP4 run with
# collective replay (4 workers at LNC2, profile worker 0), then its engine summary and parquet.
# The block graph has no data-dependent loops, so capture-replay's synthetic inputs run the real
# instruction stream (reconcile: block x 50 x 6 steps ~ the warm denoise). Needs the cores free.
# Default NEFF: the largest in the compile cache (the FP8 block, ~144 MB).
set -uo pipefail
W=/data/prof; mkdir -p $W/data
NEFF=${1:-$(sudo find /data/cache/neff -name '*.neff' -printf '%s %p\n' | sort -rn | head -1 | cut -d' ' -f2)}
TAG=${2:-block}
sudo cp "$NEFF" $W/$TAG.neff && sudo chown ubuntu:ubuntu $W/$TAG.neff
IMAGE=${IMAGE:-sglang-neuron-pika:v0.1.0}
DEVICES=$(for d in /dev/neuron*; do printf -- '--device %s ' "$d"; done)
echo "START $(date -u +%T) capture $TAG <- $NEFF"
sudo docker run --rm --privileged $DEVICES -v $W:/work -w /work --entrypoint bash $IMAGE -c "
  neuron-explorer capture -n /work/$TAG.neff -s /work/$TAG.ntff \
    --collectives-worker-count 4 -r 4 -i 0 --single-io --profile-nth-exec=2 --ignore-exec-errors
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
echo "ingest exit=$? $(date -u +%T)"; ls $W/data/profiles/global/$TAG@latest/ 2>/dev/null | head
