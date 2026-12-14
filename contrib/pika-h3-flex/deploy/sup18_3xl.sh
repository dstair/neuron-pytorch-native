#!/bin/bash
# sup18_3xl.sh: blkt_3xl + PIKA_FP8_SUPER_TILES=18 (fp8_linear_v2 runtime row loop, now the default), 3
# requests; gate: MP4 md5 equal to feas8/blkt at seed 42 (2b1d554b...).
cd /data/bench
mkdir -p /data/cache/neff /data/cache/hlo /data/cache/nki /data/bench/out /data/logs
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron
PC='{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true, "compile_per_block": true, "attention_heads_per_call": 2}, "text_encoder_fp8": true, "residency": {"park_vae_above_rows": 0, "park_text_encoder_above_rows": 0}}'
# A killed run leaves its host copies behind (its atexit never ran).
sudo docker rm -f sup18 >/dev/null 2>&1; sudo rm -f /dev/shm/pika-* /dev/shm/sem.mp-*
pkill -f memmon.sh; nohup /data/bench/memmon.sh /data/logs/sup18_mem.log >/dev/null 2>&1 &
./run_container.sh sup18 -e NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1 -e PIKA_PARK_TIMING=1 -e PIKA_BLOCK_TIMING=1 -e PIKA_FP8_SUPER_TILES=18 -- \
  python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --num-gpus 4 --tp-size 4 \
  --runs 5:6,5:6,5:6 --seed 42 --tag sup18 --run-opts superfast+paths,superfast+paths,superfast+paths --pipeline-config "$PC"
