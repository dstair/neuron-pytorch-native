#!/bin/bash
# qrun.sh TAG BASE "ENV..." [CORES]: quality_48xl.sh qbase config plus ENV (docker -e flags), 4 seeds, into
# quality48/; then per seed vs BASE (isolates ENV) and vs qref.
TAG=$1 BASE=$2 ENVS=$3 CORES=${4:-8-15}
cd /data/bench; Q=/data/bench/quality48
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron PORT=0 CACHE_ROOT=${CACHE_ROOT:-/data/cache_fp8pv}
PC="{\"transformer_overrides\": {\"adaln_table\": true, \"compile_per_block\": true, \"attention_heads_per_call\": 1, \"fp8_ffn\": true, \"fp8_attn\": true}}"
sudo docker rm -f $TAG >/dev/null 2>&1; sudo rm -f /dev/shm/pika-$TAG-*
./run_container.sh $TAG -e NEURON_RT_VISIBLE_CORES=$CORES -e PIKA_SHM_TAG=$TAG -e PIKA_VAE_TIMING=1 $ENVS -v $Q:/quality -- \
  python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --num-gpus 8 --tp-size 8 --runs 5:6,5:6,5:6,5:6 --seeds 42,1,2,3 \
  --tag $TAG --out /quality --run-opts superfast+paths,superfast+paths,superfast+paths,superfast+paths --pipeline-config "$PC" >/dev/null
sudo docker wait $TAG; sudo docker logs $TAG > $Q/$TAG.log 2>&1
sudo docker run --rm -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -v $Q:/quality -v /data/bench:/bench --entrypoint bash $IMAGE -c "
  cd /quality; : > cmp_${TAG}_base.jsonl; : > cmp_${TAG}_ref.jsonl
  for s in 42 1 2 3; do python3 /bench/tools/video_compare.py \$(ls ${BASE}run*_s\$s.mp4) \$(ls ${TAG}run*_s\$s.mp4) >> cmp_${TAG}_base.jsonl
    python3 /bench/tools/video_compare.py \$(ls qrefrun*_s\$s.mp4) \$(ls ${TAG}run*_s\$s.mp4) >> cmp_${TAG}_ref.jsonl
    ffmpeg -v error -y -i \$(ls ${TAG}run*_s\$s.mp4) -vf \"select=not(mod(n\\,24)),scale=448:256,tile=3x2\" -frames:v 1 ${TAG}_s\${s}_grid.jpg; done
  echo $TAG vs $BASE; python3 /bench/tools/quality_summary.py cmp_${TAG}_base.jsonl; echo $TAG vs qref; python3 /bench/tools/quality_summary.py cmp_${TAG}_ref.jsonl"
grep -h "VAE decode\|PIKA_VAE_TIMING" $Q/$TAG.log | tail -6 | cut -c1-220
echo QRUN_DONE
