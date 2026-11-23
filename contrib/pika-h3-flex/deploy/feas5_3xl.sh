#!/bin/bash
# feas5.sh: trn2.3xl feasibility run 5 = feas4 + the text encoder on the host during the DiT: the
# per-block DiT NEFF holds 7.4 GB of HBM (spill rings 4.9 + scratchpad 2.5), so the DiT runs alone.
cd /data/bench
mkdir -p /data/cache/neff /data/cache/hlo /data/cache/nki /data/bench/out /data/logs
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron
PC='{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true, "compile_per_block": true}, "text_encoder_fp8": true, "residency": {"park_vae_above_rows": 0, "park_above_rows": 0, "park_text_encoder_above_rows": 0}}'
# A killed run leaves its host copies behind (its atexit never ran).
sudo docker rm -f feas5 >/dev/null 2>&1; sudo rm -f /dev/shm/pika-* /dev/shm/sem.mp-*
pkill -f memmon.sh; nohup /data/bench/memmon.sh /data/logs/feas5_mem.log >/dev/null 2>&1 &
./run_container.sh feas5 -e NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1 -- \
  python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --num-gpus 4 --tp-size 4 \
  --runs 5:6,5:6 --seed 42 --tag feas5 --run-opts superfast+paths,superfast+paths --pipeline-config "$PC"
