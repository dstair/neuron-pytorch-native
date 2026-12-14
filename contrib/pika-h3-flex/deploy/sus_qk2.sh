#!/bin/bash
# real FP8 QK sustained on chip 0: QK+PV, then PV only (same kernel module, PIKA_ATTN_FP8QK=0), fresh caches
until grep -q QKCHK_DONE /data/logs/qk_check2.log; do sleep 20; done
for arm in qkpv pv; do qk=1; [ $arm = pv ] && qk=0; sudo rm -rf /data/cache_s2_$arm; mkdir -p /data/cache_s2_$arm/{neff,hlo,nki}
  echo "== $arm $(date -u +%T)"; CACHE=/data/cache_s2_$arm EXTRA_ENV="-e NKI_ENABLE_TRACE_CACHE=0 -e PIKA_ATTN_FP8QK=$qk -e PIKA_ATTN_FP8PV=1" TAG=s2_$arm \
    bash /data/bench/tools/sustained_chip.sh attn_fp8 360; sleep 120; done; echo SUSQK2_DONE
