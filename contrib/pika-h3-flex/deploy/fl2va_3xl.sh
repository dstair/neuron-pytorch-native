#!/bin/bash
# fl2va_3xl.sh: Pika fl2va (first + last keyframe, 5 s) on the trn2.3xl at the feas8 config: two
# requests. Keyframes: frames 0 and 123 of a BF16 t2va sample (quality/qrefrun2, seed 2).
cd /data/bench
mkdir -p /data/cache/neff /data/cache/hlo /data/cache/nki /data/bench/out /data/logs
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron
PC='{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true, "compile_per_block": true, "attention_heads_per_call": 2}, "text_encoder_fp8": true, "residency": {"park_vae_above_rows": 0, "park_text_encoder_above_rows": 0}}'
# A killed run leaves its host copies behind (its atexit never ran).
sudo docker rm -f fl2va >/dev/null 2>&1; sudo rm -f /dev/shm/pika-* /dev/shm/sem.mp-*
pkill -f memmon.sh; nohup /data/bench/memmon.sh /data/logs/fl2va_mem.log >/dev/null 2>&1 &
./run_container.sh fl2va -e NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1 -e PIKA_PARK_TIMING=1 -- \
  python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --num-gpus 4 --tp-size 4 \
  --task fl2va --keyframe file:///bench/kf_first.png --last-keyframe file:///bench/kf_last.png --runs 5:6,5:6 --seed 42 --tag fl2va --run-opts superfast+paths,superfast+paths --pipeline-config "$PC"
