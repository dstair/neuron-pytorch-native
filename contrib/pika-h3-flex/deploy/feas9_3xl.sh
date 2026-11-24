#!/bin/bash
# feas9.sh: feas8 with every component resident (no parking): the split attention NEFFs hold ~3 GB of
# HBM a core rather than the 7.4 GB block NEFF, which may leave room for text encoder + DiT + VAE.
cd /data/bench
mkdir -p /data/cache/neff /data/cache/hlo /data/cache/nki /data/bench/out /data/logs
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron
PC='{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true, "compile_per_block": true, "attention_heads_per_call": 2}, "text_encoder_fp8": true}'
# A killed run leaves its host copies behind (its atexit never ran).
sudo docker rm -f feas9 >/dev/null 2>&1; sudo rm -f /dev/shm/pika-* /dev/shm/sem.mp-*
pkill -f memmon.sh; nohup /data/bench/memmon.sh /data/logs/feas9_mem.log >/dev/null 2>&1 &
./run_container.sh feas9 -e NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1 -e PIKA_PARK_TIMING=1 -- \
  python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --num-gpus 4 --tp-size 4 \
  --runs 5:6,5:6,5:6 --seed 42 --tag feas9 --run-opts superfast+paths,superfast+paths,superfast+paths --pipeline-config "$PC"
