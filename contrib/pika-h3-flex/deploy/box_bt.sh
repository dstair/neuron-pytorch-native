#!/bin/bash
# box_bt.sh: why whole-box FP8 QK+PV TP8 requests are slower than FP8 PV (50 vs 43 s) while the QK kernel alone
# sustains +16% box-wide: both configs on all 8 replicas, K = 4, with PIKA_BLOCK_TIMING=1 (per-forward breakdown).
until grep -q BOXK_DONE /data/logs/box_kern.log; do sleep 20; done
cd /data/bench && . ./pcs.sh
export CACHE_ROOT=/data/cache_fp8qk PC="$PC_TP8"
for arm in qk pv; do qk=1; [ $arm = pv ] && qk=0
  echo "== bt_$arm $(date -u +%T)"
  CORE_BASE=0 EXTRA_ENV="-e PIKA_ATTN_FP8PV=1 -e PIKA_ATTN_FP8QK=$qk -e PIKA_BLOCK_TIMING=1" ./shapes_48xl.sh bt_$arm 8 1 8 4 > /data/logs/bt_$arm.driver 2>&1
  grep -E "median" /data/logs/bt_$arm.driver; sleep 240
done; echo BT_DONE
