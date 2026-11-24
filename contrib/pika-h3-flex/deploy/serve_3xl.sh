#!/bin/bash
# serve_3xl.sh: `sglang serve` on the trn2.3xl at the feas8 config (TP4), bound to the box's
# localhost (run_container.sh publishes 127.0.0.1:30000 only); then two 5 s t2va jobs through the
# OpenAI-style /v1/videos API, timed (cold start, then warm). Logs: /data/logs/serve_3xl*.log.
set -u
cd /data/bench
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron
cat > /data/bench/pc_feas8.json <<'JSON'
{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true, "compile_per_block": true, "attention_heads_per_call": 2}, "text_encoder_fp8": true, "residency": {"park_vae_above_rows": 0, "park_text_encoder_above_rows": 0}}
JSON
sudo docker rm -f pika_srv >/dev/null 2>&1; sudo rm -f /dev/shm/pika-* /dev/shm/sem.mp-*
T0=$(date +%s)
./run_container.sh pika_srv -- sglang serve --model-type diffusion --model-path /models/Pika-H3-Flex-Neuron \
  --num-gpus 4 --tp-size 4 --pipeline-config-path /bench/pc_feas8.json --warmup-mode off --host 0.0.0.0 --port 30000 >/dev/null
until curl -sf http://127.0.0.1:30000/health >/dev/null; do
  sudo docker ps -q -f name=pika_srv | grep -q . || { echo "server exited"; exit 1; }; sleep 10; done
echo "server healthy after $(( $(date +%s) - T0 )) s"
for i in 1 2; do
  t=$(date +%s.%N)
  id=$(curl -s -X POST http://127.0.0.1:30000/v1/videos -H 'Content-Type: application/json' -d '{"prompt": "A golden retriever runs along a beach at sunset, waves crashing, the dog barks happily as seagulls cry overhead", "seconds": 5, "size": "1344x768", "num_inference_steps": 6, "seed": 42}' | python3 -c 'import sys, json; print(json.load(sys.stdin)["id"])')
  while true; do
    st=$(curl -s http://127.0.0.1:30000/v1/videos/$id | python3 -c 'import sys, json; d=json.load(sys.stdin); print(d.get("status"), d.get("file_path") or (d.get("error") or {}).get("message", ""))')
    case "$st" in completed*|failed*) break;; esac; sleep 2
  done
  echo "request $i: $st in $(python3 -c "import time; print(round(time.time() - $t, 1))") s"
done
sudo docker logs pika_srv > /data/logs/serve_3xl.log 2>&1
grep -E "MiniMax-H3 t2va" /data/logs/serve_3xl.log | cut -c1-200
sudo docker rm -f pika_srv >/dev/null
echo SERVE_DONE
