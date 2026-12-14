#!/bin/bash
# ab_fp8pv_3xl.sh [K]: FP8-PV attention A/B on the trn2.3xl's one chip, sustained: arms FP8 PV, BF16, FP8 PV
# (ABA, for drift), each one process with a warm-up request then K (default 10) timed 5 s t2va requests
# back to back, at the best config (sup18: TP4, FP8 linears, 2-head attention calls, parking). Cache:
# /data/cache_fp8pv (built on the 48xl for this plugin tree). Summary: tools/shapes_summary.py.
K=${1:-10}
cd /data/bench
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron PORT=0 CACHE_ROOT=/data/cache_fp8pv
PC='{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true, "compile_per_block": true, "attention_heads_per_call": 2}, "text_encoder_fp8": true, "residency": {"park_vae_above_rows": 0, "park_text_encoder_above_rows": 0}}'
RUNS=5:6 OPTS=superfast+paths
for _ in $(seq "$K"); do RUNS+=,5:6; OPTS+=,superfast+paths; done
mkdir -p /data/logs
i=0
for arm in 1 0 1; do
  i=$((i + 1)); name=ab3_$([ $arm = 1 ] && echo pv || echo bf)$i
  sudo docker rm -f $name >/dev/null 2>&1; sudo rm -f /dev/shm/pika-* /dev/shm/sem.mp-*
  echo "$(date -u +%T) $name start (PIKA_ATTN_FP8PV=$arm)"
  ./run_container.sh $name -e PIKA_ATTN_FP8PV=$arm -e NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1 -- \
    python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --num-gpus 4 --tp-size 4 \
    --runs "$RUNS" --run-opts "$OPTS" --seed 42 --tag ${name}_ --pipeline-config "$PC" >/dev/null
  sudo docker wait $name >/dev/null; sudo docker logs $name > /data/logs/$name.log 2>&1
  python3 /data/bench/tools/shapes_summary.py $name /data/logs/$name.log | grep -v "box cost"
  sleep 300  # let the chip cool before the next arm
done
echo AB3_DONE
