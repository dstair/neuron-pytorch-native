#!/bin/bash
# Whole-box FP8-QK test: the side-by-side A/B traded speed between arms (a shared power budget), so here each
# config runs alone on all 8 TP8 replicas, K = 16, ABA: FP8 PV, FP8 QK+PV, FP8 PV, 300 s cooldown between.
until grep -q FILL2_DONE /data/logs/tp4_fill2.log; do sleep 20; done
cd /data/bench && . ./pcs.sh
export CACHE_ROOT=/data/cache_fp8qk PC="$PC_TP8"
QK="-e PIKA_ATTN_FP8PV=1 -e PIKA_ATTN_FP8QK=1" PV="-e PIKA_ATTN_FP8PV=1 -e PIKA_ATTN_FP8QK=0"
i=0
for arm in pv qk pv; do i=$((i + 1)); env=$PV; [ $arm = qk ] && env=$QK
  echo "== box_${arm}$i $(date -u +%T)"
  CORE_BASE=0 EXTRA_ENV="$env" ./shapes_48xl.sh box_${arm}$i 8 1 8 16 > /data/logs/box_${arm}$i.driver 2>&1
  grep -E "median|window" /data/logs/box_${arm}$i.driver; sleep 300
done; echo BOX_DONE
