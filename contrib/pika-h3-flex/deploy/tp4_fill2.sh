#!/bin/bash
# TP4 (the 3xl's sup18 config) graphs into /data/cache_fp8qk for a cache transplant to the 3xl: BF16 attention +
# BF16 VAE, FP8 QK+PV + FP8 VAE, FP8 PV + FP8 VAE (any mix of these attention / VAE variants is then cached).
# Waits for the FP8-QK A/B (ab_fp8qk.sh) to finish.
until grep -q AB_DONE /data/logs/ab_fp8qk.log; do sleep 20; done
cd /data/bench && . ./pcs.sh
export CACHE_ROOT=/data/cache_fp8qk PC="$PC_TP4"
CORE_BASE=24 EXTRA_ENV="-e PIKA_ATTN_FP8PV=0 -e PIKA_ATTN_FP8QK=0" ./shapes_48xl.sh tp4bf_fill2 4 1 1 1
CORE_BASE=24 EXTRA_ENV="-e PIKA_ATTN_FP8PV=1 -e PIKA_ATTN_FP8QK=1 -e PIKA_VAE_FP8=1 -e PIKA_VAE_TILE_OVERLAP=32" ./shapes_48xl.sh tp4qk_fill2 4 1 1 1
CORE_BASE=24 EXTRA_ENV="-e PIKA_ATTN_FP8PV=1 -e PIKA_ATTN_FP8QK=0 -e PIKA_VAE_FP8=1 -e PIKA_VAE_TILE_OVERLAP=32" ./shapes_48xl.sh tp4pv_fill2 4 1 1 1
echo FILL2_DONE
