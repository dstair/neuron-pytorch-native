#!/bin/bash
# attn_ceiling.sh S HEADS MODE...: run attn_ceiling.py for each MODE sequentially (one container each).
cd /data/bench; S=$1; H=$2; shift 2
export IMAGE=sglang-neuron-pika:v0.1.0 PLUGIN_SRC=/data/sglang-neuron
for M in "$@"; do
  ./run_container.sh attnc -e NKI_ENABLE_TRACE_CACHE=0 -- python3 /bench/attn_ceiling.py $M $S $H >/dev/null
  sudo docker wait attnc >/dev/null
  sudo docker logs attnc 2>&1 | grep -v "WARN\|UserWarning\|_warn_trace" > /data/logs/attnc_${M}_${S}_${H}.log
  grep -h "RESULT\|rel L2\|first call\|Error\|error:" /data/logs/attnc_${M}_${S}_${H}.log | tail -5
done
