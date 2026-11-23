#!/bin/bash
# feas1.sh: trn2.3xl feasibility run 1 (TP4, FP8 FFN + attention, AdaLN table, BF16 text encoder
# parked during the DiT, VAE parked during the text encode). 5 s t2va, 6 steps, seed 42, twice.
cd /data/bench
mkdir -p /data/cache/neff /data/cache/hlo /data/cache/nki /data/bench/out /data/logs
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron
PC='{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true}, "residency": {"park_vae_at_load": true, "park_text_encoder_above_rows": 0}}'
# A killed run leaves its host copies behind (its atexit never ran).
sudo docker rm -f feas1 >/dev/null 2>&1; sudo rm -f /dev/shm/pika-* /dev/shm/sem.mp-*
pkill -f memmon.sh; nohup /data/bench/memmon.sh /data/logs/feas1_mem.log >/dev/null 2>&1 &
./run_container.sh feas1 -e NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1 -- \
  python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --num-gpus 4 --tp-size 4 \
  --runs 5:6,5:6 --seed 42 --tag feas1 --run-opts superfast+paths,superfast+paths --pipeline-config "$PC"
