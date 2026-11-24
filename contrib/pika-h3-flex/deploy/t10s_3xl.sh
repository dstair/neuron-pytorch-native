#!/bin/bash
# t10s_3xl.sh: 10 s t2va (768x1344x243 + audio, ~75k packed rows) on the trn2.3xl at the feas8 config
# (FP8, AdaLN table, per-block compile, 2-head attention graphs): two requests (cold, warm).
cd /data/bench
mkdir -p /data/cache/neff /data/cache/hlo /data/cache/nki /data/bench/out /data/logs
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron
PC='{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true, "compile_per_block": true, "attention_heads_per_call": 2}, "text_encoder_fp8": true, "residency": {"park_vae_above_rows": 0, "park_text_encoder_above_rows": 0}}'
# A killed run leaves its host copies behind (its atexit never ran).
sudo docker rm -f t10s >/dev/null 2>&1; sudo rm -f /dev/shm/pika-* /dev/shm/sem.mp-*
pkill -f memmon.sh; nohup /data/bench/memmon.sh /data/logs/t10s_mem.log >/dev/null 2>&1 &
./run_container.sh t10s -e NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1 -e PIKA_PARK_TIMING=1 -- \
  python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --num-gpus 4 --tp-size 4 \
  --runs 10:6,10:6 --seed 42 --tag t10s --run-opts superfast+paths,superfast+paths --pipeline-config "$PC"
