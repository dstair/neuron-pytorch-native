#!/bin/bash
# ab4_3xl.sh [K]: the trn2.3xl's full-stack test, after ab_fp8pv_3xl.sh (AB3_DONE): swaps in the plugin tree and
# cache staged in /data/xfer (built on the 48xl, scratch 20aedf3 + PIKA_VAE_TILE_OVERLAP; KERNEL_SOURCES
# matches /data/cache_fp8qk), then arms at the sup18 config, each a warm-up + K (default 10) timed 5 s t2va:
#   qkv  FP8 QK + PV attention, FP8 VAE, VAE tile overlap 32
#   pvv  FP8 PV attention, FP8 VAE, VAE tile overlap 32
K=${1:-10}
until grep -q AB3_DONE /data/logs/ab3.log; do sleep 30; done
cd /data
[ -d /data/sglang-neuron.bak-1212b ] || sudo mv /data/sglang-neuron /data/sglang-neuron.bak-1212b
[ -d /data/sglang-neuron ] || sudo mv /data/xfer/sglang-neuron /data/sglang-neuron
[ -d /data/cache_fp8qk ] || sudo mv /data/xfer/cache_fp8qk /data/cache_fp8qk
cd /data/bench
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron PORT=0 CACHE_ROOT=/data/cache_fp8qk
PC='{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true, "compile_per_block": true, "attention_heads_per_call": 2}, "text_encoder_fp8": true, "residency": {"park_vae_above_rows": 0, "park_text_encoder_above_rows": 0}}'
RUNS=5:6 OPTS=superfast+paths
for _ in $(seq "$K"); do RUNS+=,5:6; OPTS+=,superfast+paths; done
VAE="-e PIKA_VAE_FP8=1 -e PIKA_VAE_TILE_OVERLAP=32"
for arm in qkv pvv; do
  name=ab4_$arm; qk=0; [ $arm = qkv ] && qk=1
  sudo docker rm -f $name >/dev/null 2>&1; sudo rm -f /dev/shm/pika-* /dev/shm/sem.mp-*
  echo "$(date -u +%T) $name start (PIKA_ATTN_FP8QK=$qk, FP8 PV, FP8 VAE, overlap 32)"
  ./run_container.sh $name -e PIKA_ATTN_FP8PV=1 -e PIKA_ATTN_FP8QK=$qk $VAE -e NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1 -- \
    python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --num-gpus 4 --tp-size 4 \
    --runs "$RUNS" --run-opts "$OPTS" --seed 42 --tag ${name}_ --pipeline-config "$PC" >/dev/null
  sudo docker wait $name >/dev/null; sudo docker logs $name > /data/logs/$name.log 2>&1
  python3 /data/bench/tools/shapes_summary.py $name /data/logs/$name.log | grep -v "box cost"
  sleep 300
done
echo AB4_DONE
