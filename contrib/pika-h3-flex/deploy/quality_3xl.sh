#!/bin/bash
# quality_3xl.sh: the trn2.3xl quality study. Five configs, one process each, 4 seeds (42 1 2 3) of
# 5 s t2va at 6 steps; then every video vs the BF16 reference (qref): tools/video_compare.py,
# and a 3x2 frame grid per video. Results in /data/bench/quality/. Unattended: nohup it.
#   qref      BF16 DiT, BF16 text encoder          (the reference)
#   qfp8      FP8 FFN + attention, FP8 text-encoder MLPs (the feas5 config)
#   qtebf16   FP8 FFN + attention, BF16 text encoder (isolates the text-encoder FP8)
#   qattnbf16 FP8 FFN only, FP8 text encoder       (isolates the attention FP8)
#   qrot      qfp8 + ConvRot rotation              (fp8_rotation)
set -u
cd /data/bench
Q=/data/bench/quality; mkdir -p $Q /data/hostcopies
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron
RES='"residency": {"park_vae_above_rows": 0, "park_above_rows": 0, "park_text_encoder_above_rows": 0}'
BASE='"adaln_table": true, "compile_per_block": true'
# BF16 text encoder: a core holds one component a phase (text encoder, DiT, VAE).
RES1='"residency": {"park_vae_above_rows": 0, "park_above_rows": 0, "park_text_encoder_above_rows": 0, "park_at_load": ["vae", "text_encoder"], "park_transformer_during_encode": true}'
declare -A PC=(
  [qref]="{\"transformer_overrides\": {$BASE}, $RES1}"
  [qfp8]="{\"transformer_overrides\": {$BASE, \"fp8_ffn\": true, \"fp8_attn\": true}, \"text_encoder_fp8\": true, $RES}"
  [qtebf16]="{\"transformer_overrides\": {$BASE, \"fp8_ffn\": true, \"fp8_attn\": true}, $RES1}"
  [qattnbf16]="{\"transformer_overrides\": {$BASE, \"fp8_ffn\": true}, \"text_encoder_fp8\": true, $RES}"
  [qrot]="{\"transformer_overrides\": {$BASE, \"fp8_ffn\": true, \"fp8_attn\": true, \"fp8_rotation\": true}, \"text_encoder_fp8\": true, $RES}"
)
for tag in ${CONFIGS:-qfp8 qref qtebf16 qattnbf16 qrot}; do
  if ls $Q/${tag}run3_*.mp4 >/dev/null 2>&1; then echo "$(date -u +%T) $tag: done already"; continue; fi
  if sudo docker ps -q -f "name=^${tag}$" | grep -q .; then
    echo "$(date -u +%T) $tag: already running, waiting"
  else
  sudo docker rm -f $tag >/dev/null 2>&1; sudo rm -f /dev/shm/pika-* /dev/shm/sem.mp-* /data/hostcopies/pika-*
  echo "$(date -u +%T) $tag: start ${PC[$tag]}"
  ./run_container.sh $tag -e NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1 -e PIKA_HOST_COPY_DIR=/hostcopies \
    -v /data/hostcopies:/hostcopies -v $Q:/quality -- \
    python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --num-gpus 4 --tp-size 4 \
    --runs 5:6,5:6,5:6,5:6 --seeds 42,1,2,3 --tag $tag --out /quality \
    --run-opts superfast+paths,superfast+paths,superfast+paths,superfast+paths --pipeline-config "${PC[$tag]}" >/dev/null
  fi
  rc=$(sudo docker wait $tag); sudo docker logs $tag > $Q/$tag.log 2>&1
  echo "$(date -u +%T) $tag: exit $rc; $(grep -c '"run":' $Q/$tag.log) runs; $(grep -o 'total [0-9.]*s' $Q/$tag.log | tr '\n' ' ')"
done
sudo rm -f /dev/shm/pika-* /dev/shm/sem.mp-* /data/hostcopies/pika-*
# Compare and grid, in the image (PyAV, torch, ffmpeg).
sudo docker run --rm -v $Q:/quality -v /data/bench:/bench --entrypoint bash $IMAGE -c '
  cd /quality; : > compare.jsonl
  for f in q*run*_s*.mp4; do
    ffmpeg -v error -y -i $f -vf "select=not(mod(n\,24)),scale=448:256,tile=3x2" -frames:v 1 ${f%.mp4}_grid.jpg
    seed=${f##*_s}; seed=${seed%.mp4}; ref=$(ls qrefrun*_s$seed.mp4 2>/dev/null | head -1)
    [ -n "$ref" ] && [ "$f" != "$ref" ] && python3 /bench/video_compare.py $ref $f >> compare.jsonl
  done
  # Seed-to-seed spread of the reference itself (what a different sample looks like).
  python3 /bench/video_compare.py qrefrun0_t2va_5s_6st_s42.mp4 qrefrun1_t2va_5s_6st_s1.mp4 | sed "s/^{/{\"note\": \"ref seed42 vs seed1\", /" >> compare.jsonl
'
echo "$(date -u +%T) QUALITY_DONE"; cat $Q/compare.jsonl
