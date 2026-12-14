#!/bin/bash
# ab5b_3xl.sh [K]: rerun of ab5_3xl.sh pvv2 only (FP8 PV + FP8 VAE + overlap 32, drift check) after the first try swap-thrashed at load; drops the page cache first.
#   pvv2  FP8 PV attention, FP8 VAE, VAE tile overlap 32
# Same tree and cache as ab4_3xl.sh (/data/cache_fp8qk holds both attention variants and the FP8 VAE at TP4).
K=${1:-10}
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
for arm in pvv2; do
  sync; echo 1 | sudo tee /proc/sys/vm/drop_caches >/dev/null
  name=ab5_$arm; pv=1; [ $arm = bfv ] && pv=0
  sudo docker rm -f $name >/dev/null 2>&1; sudo rm -f /dev/shm/pika-* /dev/shm/sem.mp-*
  echo "$(date -u +%T) $name start (PIKA_ATTN_FP8PV=$pv, FP8 VAE, overlap 32)"
  ./run_container.sh $name -e PIKA_ATTN_FP8PV=$pv -e PIKA_ATTN_FP8QK=0 $VAE -e NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1 -- \
    python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --num-gpus 4 --tp-size 4 \
    --runs "$RUNS" --run-opts "$OPTS" --seed 42 --tag ${name}_ --pipeline-config "$PC" >/dev/null
  sudo docker wait $name >/dev/null; sudo docker logs $name > /data/logs/$name.log 2>&1
  python3 /data/bench/tools/shapes_summary.py $name /data/logs/$name.log | grep -v "box cost"
  true
done
echo AB5B_DONE
