#!/bin/bash
# bootstrap_48xl_sg.sh: one-time trn2 (48xl or 3xl) bring-up for the SGLang-Neuron Pika port (image,
# weights from Hugging Face, patched plugin tree, Pika checkpoint tree). Expects /data/bench to hold
# Dockerfile, run_container.sh, bench_h3.py, memmon.sh and sglang-neuron-pika-h3-flex.patch.
# Run detached: setsid nohup bash /data/bench/bootstrap_48xl_sg.sh > /data/logs/bootstrap.log 2>&1 &
set -euo pipefail
mkdir -p /data/{models,cache/neff,cache/hlo,cache/nki,bench/out,logs}
HF=/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/hf
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_XET_HIGH_PERFORMANCE=1
BASE=public.ecr.aws/neuron/pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04
IMAGE=sglang-neuron-pika:v0.1.0
( sudo docker pull -q $BASE && sudo docker build -q -t $IMAGE -f /data/bench/Dockerfile /data/bench \
  && echo IMAGE_DONE ) > /data/logs/image.log 2>&1 &
# One --include per pattern: `hf download REPO a b` reads b as a file name, not a second pattern.
inc() { for p in "$@"; do printf -- '--include\0%s\0' "$p"; done; }
( inc modular_model_index.json model_index.json "scheduler/*" "audio_scheduler/*" "fl2va/*" LICENSE NOTICE \
    README.md THIRD_PARTY_NOTICES.md SHA256SUMS | xargs -0 $HF download Pika-Labs/Pika-H3-Flex --local-dir /data/models/Pika-H3-Flex \
  && echo PIKA_DONE ) > /data/logs/hf_pika.log 2>&1 &
# MiniMax-H3: the t2va/fl2va components only (~150 GB of the repo's ~377 GB).
inc model_index.json modular_model_index.json "transformer/*" "text_encoder/*" "vae/*" "audio_vae/*" \
    "tokenizer/*" "processor/*" "scheduler/*" "audio_scheduler/*" \
  | xargs -0 $HF download MiniMaxAI/MiniMax-H3 --local-dir /data/models/MiniMax-H3 > /data/logs/hf_minimax.log 2>&1 && echo MINIMAX_DONE
wait
grep -q IMAGE_DONE /data/logs/image.log && grep -q PIKA_DONE /data/logs/hf_pika.log
# Patched plugin: the image's own sglang_neuron + the patch (scratch bbee832 over base 2e1961f).
if [ ! -d /data/sglang-neuron/sglang_neuron ]; then
  mkdir -p /data/sglang-neuron && C=$(sudo docker create $IMAGE)
  sudo docker cp $C:/opt/sglang-neuron/sglang_neuron /data/sglang-neuron/ && sudo docker rm $C >/dev/null
  sudo chown -R ubuntu:ubuntu /data/sglang-neuron
  git -C /data/sglang-neuron init -q && git -C /data/sglang-neuron apply /data/bench/sglang-neuron-pika-h3-flex.patch
fi
python3 /data/sglang-neuron/tools/pika_h3_flex_tree.py --minimax-h3 /data/models/MiniMax-H3 \
  --pika /data/models/Pika-H3-Flex --out /data/models/Pika-H3-Flex-Neuron
du -sh /data/models/*; df -h / /data; echo BOOTSTRAP_DONE
