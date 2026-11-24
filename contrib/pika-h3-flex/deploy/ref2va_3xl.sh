#!/bin/bash
# ref2va_3xl.sh: Pika ref2va with a 5 s video reference (transformer_ref + the ref2va adapter, ~81.6k rows) on
# the trn2.3xl at the feas8 config: two requests. Reference: a BF16 t2va sample (quality/qrefrun0, seed 42).
cd /data/bench
mkdir -p /data/cache/neff /data/cache/hlo /data/cache/nki /data/bench/out /data/logs
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron
PC='{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true, "compile_per_block": true, "attention_heads_per_call": 2, "attention_kv_rows_per_call": 40960}, "text_encoder_fp8": true, "residency": {"park_vae_above_rows": 0, "park_text_encoder_above_rows": 0, "park_transformer_during_encode": true, "encode_references_first": true, "unload_neffs_above_rows": 0}}'
# A killed run leaves its host copies behind (its atexit never ran).
sudo docker rm -f ref2va >/dev/null 2>&1; sudo rm -f /dev/shm/pika-* /dev/shm/sem.mp-*
pkill -f memmon.sh; nohup /data/bench/memmon.sh /data/logs/ref2va_mem.log >/dev/null 2>&1 &
./run_container.sh ref2va -e NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1 -e PIKA_VAE_ENCODE_TILE=${PIKA_VAE_ENCODE_TILE:-128} -e PIKA_PARK_TIMING=1 -- \
  python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Ref2VA-Neuron --num-gpus 4 --tp-size 4 \
  --task ref2va --ref video=file:///bench/refs/motion.mp4 --prompt "A golden retriever runs along a beach at sunset following the motion of @Video1, waves crashing, the dog barks happily as seagulls cry overhead" --runs 5:6,5:6 --seed 42 --tag ref2va --run-opts superfast+paths,superfast+paths --pipeline-config "$PC"
