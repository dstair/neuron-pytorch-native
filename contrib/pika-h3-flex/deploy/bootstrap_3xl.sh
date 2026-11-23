#!/bin/bash
# bootstrap_3xl.sh: one-time trn2.3xl bring-up (image + weights). Logs to /data/logs/bootstrap.log
set -euo pipefail
export AWS_REGION=ap-southeast-4
B=s3://dstair-neuron-models-ap-southeast-4
mkdir -p /data/{models,cache,bench,logs,sglang-neuron}
if ! command -v s5cmd >/dev/null; then
  cd /tmp && curl -sSL -o s5cmd.tgz https://github.com/peak/s5cmd/releases/download/v2.3.0/s5cmd_2.3.0_Linux-64bit.tar.gz
  tar xzf s5cmd.tgz s5cmd && sudo install -m 755 s5cmd /usr/local/bin/s5cmd && rm -f s5cmd s5cmd.tgz
fi
( BASE=public.ecr.aws/neuron/pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04
  sudo docker pull -q $BASE && cd /data/bench && sudo docker build -q -t sglang-neuron-pika:v0.1.0 -f /data/bench/Dockerfile /data/bench \
  && echo IMAGE_DONE ) > /data/logs/image.log 2>&1 &
s5cmd --numworkers 32 sync --exclude "transformer_ref/*" "$B/MiniMax-H3/*" /data/models/MiniMax-H3/ > /data/logs/s5_minimax.log 2>&1 && echo MINIMAX_DONE
s5cmd --numworkers 32 sync "$B/Pika-H3-Flex/*" /data/models/Pika-H3-Flex/ > /data/logs/s5_pika.log 2>&1 && echo PIKA_DONE
wait; cat /data/logs/image.log; du -sh /data/models/*; echo BOOTSTRAP_DONE
