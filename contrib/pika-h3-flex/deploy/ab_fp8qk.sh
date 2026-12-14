#!/bin/bash
# FP8-QK model study, cache root /data/cache_fp8qk (attention_fp8pv.py changed KERNEL_SOURCES): 4-seed quality of
# FP8 QK+PV (qqk, cores 8-15; also fills its TP8 graphs), fill the FP8-PV arm, then 4 TP8 replicas a arm side by
# side, K = 8 timed each, twice with the arms swapped. Each stage waits for the cores it needs and stops the chain on failure.
cd /data/bench && . ./pcs.sh
export CACHE_ROOT=/data/cache_fp8qk PC="$PC_TP8"
QK="-e PIKA_ATTN_FP8PV=1 -e PIKA_ATTN_FP8QK=1" PV="-e PIKA_ATTN_FP8PV=1 -e PIKA_ATTN_FP8QK=0"
until grep -q QKCHK_DONE /data/logs/qk_check2.log; do sleep 20; done  # core 8 free
./qrun2.sh qqk qpv "$QK" 8-15
grep -q '"run": 3' /data/bench/quality48/qqk.log || { echo QUALITY_FAILED; exit 1; }
CORE_BASE=8 EXTRA_ENV="$PV" ./shapes_48xl.sh pv2_fill 8 1 1 1 > /data/logs/pv2_fill.driver 2>&1
cat /data/logs/pv2_fill.driver; grep -q ERR /data/logs/pv2_fill.driver && { echo FILL_FAILED; exit 1; }
until grep -q SUSQK2_DONE /data/logs/sus_qk2.log; do sleep 20; done  # chip 0 free
CORE_BASE=0 EXTRA_ENV="$QK" ./shapes_48xl.sh abq_qk 8 1 4 8 > /data/logs/abq_qk.driver 2>&1 &
CORE_BASE=32 EXTRA_ENV="$PV" ./shapes_48xl.sh abq_pv 8 1 4 8 > /data/logs/abq_pv.driver 2>&1 &
wait; echo AB1_DONE
CORE_BASE=32 EXTRA_ENV="$QK" ./shapes_48xl.sh abqs_qk 8 1 4 8 > /data/logs/abqs_qk.driver 2>&1 &
CORE_BASE=0 EXTRA_ENV="$PV" ./shapes_48xl.sh abqs_pv 8 1 4 8 > /data/logs/abqs_pv.driver 2>&1 &
wait; echo AB_DONE
