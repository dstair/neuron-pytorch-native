#!/bin/bash
# quality_48xl.sh: the FP8-PV attention quality study on the trn2.48xl. Three TP8 configs side by side
# (cores 0-7, 8-15, 16-23), 4 seeds (42 1 2 3) of 5 s t2va at 6 steps each, then tools/video_compare.py
# per seed and a 3x2 frame grid per video. Results in /data/bench/quality48/. Unattended: nohup it.
#   qref   BF16 DiT (the reference)
#   qbase  FP8 FFN + attention linears, BF16 attention (production)
#   qpv    qbase + PIKA_ATTN_FP8PV=1 (PV matmul in FP8)
# All take the BF16 text encoder (TP8). Cache: /data/cache_fp8pv (this plugin tree's KERNEL_SOURCES).
set -u
cd /data/bench
Q=/data/bench/quality48; mkdir -p $Q
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron PORT=0 CACHE_ROOT=/data/cache_fp8pv
BASE='"adaln_table": true, "compile_per_block": true, "attention_heads_per_call": 1'
declare -A PC=(
  [qref]="{\"transformer_overrides\": {$BASE}}"
  [qbase]="{\"transformer_overrides\": {$BASE, \"fp8_ffn\": true, \"fp8_attn\": true}}"
  [qpv]="{\"transformer_overrides\": {$BASE, \"fp8_ffn\": true, \"fp8_attn\": true}}"
)
declare -A ENV=([qref]=0 [qbase]=0 [qpv]=1)
declare -A CORES=([qref]=16-23 [qbase]=8-15 [qpv]=0-7)
for tag in qref qbase qpv; do
  sudo docker rm -f $tag >/dev/null 2>&1; sudo rm -f /dev/shm/pika-$tag-*
  echo "$(date -u +%T) $tag: start PIKA_ATTN_FP8PV=${ENV[$tag]} ${PC[$tag]}"
  ./run_container.sh $tag -e NEURON_RT_VISIBLE_CORES=${CORES[$tag]} -e PIKA_SHM_TAG=$tag \
    -e PIKA_ATTN_FP8PV=${ENV[$tag]} -e NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1 -v $Q:/quality -- \
    python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --num-gpus 8 --tp-size 8 \
    --runs 5:6,5:6,5:6,5:6 --seeds 42,1,2,3 --tag $tag --out /quality \
    --run-opts superfast+paths,superfast+paths,superfast+paths,superfast+paths --pipeline-config "${PC[$tag]}" >/dev/null
done
for tag in qref qbase qpv; do
  rc=$(sudo docker wait $tag); sudo docker logs $tag > $Q/$tag.log 2>&1
  echo "$(date -u +%T) $tag: exit $rc; $(grep -c '"run":' $Q/$tag.log) runs"
done
# Compare and grid, in the image (PyAV, torch, ffmpeg).
sudo docker run --rm -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -v $Q:/quality -v /data/bench:/bench --entrypoint bash $IMAGE -c '
  cd /quality; : > compare.jsonl; : > compare_pv_vs_base.jsonl
  for f in q*run*_s*.mp4; do
    ffmpeg -v error -y -i $f -vf "select=not(mod(n\,24)),scale=448:256,tile=3x2" -frames:v 1 ${f%.mp4}_grid.jpg
    seed=${f##*_s}; seed=${seed%.mp4}; ref=$(ls qrefrun*_s$seed.mp4 2>/dev/null | head -1)
    [ -n "$ref" ] && [ "$f" != "$ref" ] && python3 /bench/tools/video_compare.py $ref $f >> compare.jsonl
  done
  for seed in 42 1 2 3; do
    python3 /bench/tools/video_compare.py $(ls qbaserun*_s$seed.mp4) $(ls qpvrun*_s$seed.mp4) >> compare_pv_vs_base.jsonl
  done
  # Seed-to-seed spread of the reference itself (what a different sample looks like).
  python3 /bench/tools/video_compare.py qrefrun0_t2va_5s_6st_s42.mp4 qrefrun1_t2va_5s_6st_s1.mp4 | sed "s/^{/{\"note\": \"ref seed42 vs seed1\", /" >> compare.jsonl
  python3 /bench/tools/quality_summary.py compare.jsonl; echo "--- qpv vs qbase"; python3 /bench/tools/quality_summary.py compare_pv_vs_base.jsonl
'
echo "$(date -u +%T) QUALITY_DONE"
