#!/bin/bash
# qk_check.sh: tools/attn_fp8pv_check.py for FP8 QK alone, then FP8 QK + PV, on core 8, fresh caches
cd /data/bench
for arm in qk qkpv; do sudo rm -rf /data/cache_chk2_$arm; mkdir -p /data/cache_chk2_$arm/{neff,hlo,nki}
  pv=0; [ $arm = qkpv ] && pv=1
  echo "== $arm $(date -u +%T)"
  CACHE=/data/cache_chk2_$arm EXTRA_ENV="-e PIKA_ATTN_FP8QK=1 -e PIKA_ATTN_FP8PV=$pv" ./micro2.sh /bench/tools/attn_fp8pv_check.py ${1:-1x3000,1x13159,2x37735} 2>&1 | grep -E "H=|Error|error:|assert|Traceback" | head -20
done; echo QKCHK_DONE
