#!/bin/bash
# FP8 QK ceiling: make_attn_fp8pv.py's kernel with QK_FP8_FAKE (fake E4M3 QK, speed only), sustained on chip 0.
mkdir -p /data/bench/attn_gen && cd /data/bench && python3 tools/make_attn_fp8pv.py attention_cte_image.py attn_gen/attention_cte_gen.py || exit 1
for m in rowtile dr none; do q=$m; [ $m = none ] && q=; sudo rm -rf /data/cache_qk_$m; mkdir -p /data/cache_qk_$m/{neff,hlo,nki}
  echo "== qk $m $(date -u +%T)"; CACHE=/data/cache_qk_$m EXTRA_ENV="-e NKI_ENABLE_TRACE_CACHE=0 -e PV_FP8_CAST=gpsimd -e QK_FP8_FAKE=$q" TAG=qk_$m \
    bash /data/bench/tools/sustained_chip.sh attn_gen:pv8 360; sleep 120; done; echo SUSQK_DONE
