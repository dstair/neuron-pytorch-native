#!/bin/bash
# dump_pos.sh: QKV + position dumps of DiT forwards 0 and 4 (seed 42, 5 s t2va, production FP8 linears), TP8.
cd /data/bench; mkdir -p /data/bench/out/dump2
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron PORT=0 CACHE_ROOT=/data/cache_fp8pv
PC='{"transformer_overrides": {"adaln_table": true, "compile_per_block": true, "attention_heads_per_call": 1, "fp8_ffn": true, "fp8_attn": true}}'
declare -A CORES=([0]=8-15 [4]=16-23)
for c in 0 4; do t=dpos$c; sudo docker rm -f $t >/dev/null 2>&1; sudo rm -f /dev/shm/pika-$t-*
  ./run_container.sh $t -e NEURON_RT_VISIBLE_CORES=${CORES[$c]} -e PIKA_SHM_TAG=$t -e PIKA_DUMP_DIT=/bench/out/dump2/c$c \
    -e PIKA_DUMP_DIT_BLOCKS=0,12,25,37,49 -e PIKA_DUMP_QKV=1 -e PIKA_DUMP_DIT_CALL=$c -- \
    python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --num-gpus 8 --tp-size 8 --runs 5:6 --seeds 42 \
    --tag $t --run-opts superfast+paths --pipeline-config "$PC" >/dev/null; done
for c in 0 4; do sudo docker wait dpos$c; sudo docker logs dpos$c > /data/logs/dpos$c.log 2>&1; done
ls -la /data/bench/out/dump2 | grep qkv; echo DPOS_DONE
