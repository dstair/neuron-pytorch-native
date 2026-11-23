#!/bin/bash
# feas2.sh: trn2.3xl feasibility run 2 (TP4, FP8 DiT FFN + attention, AdaLN table, FP8 text-encoder
# MLPs), everything resident: no host copies, which the DiT compile (one 53 GB walrus_driver) needs.
cd /data/bench
mkdir -p /data/cache/neff /data/cache/hlo /data/cache/nki /data/bench/out /data/logs
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron
PC='{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true}, "text_encoder_fp8": true}'
# A killed run leaves its host copies behind (its atexit never ran).
sudo docker rm -f feas2 >/dev/null 2>&1; sudo rm -f /dev/shm/pika-* /dev/shm/sem.mp-*
pkill -f memmon.sh; nohup /data/bench/memmon.sh /data/logs/feas2_mem.log >/dev/null 2>&1 &
./run_container.sh feas2 -e NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1 -- \
  python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --num-gpus 4 --tp-size 4 \
  --runs 5:6,5:6 --seed 42 --tag feas2 --run-opts superfast+paths,superfast+paths --pipeline-config "$PC"
