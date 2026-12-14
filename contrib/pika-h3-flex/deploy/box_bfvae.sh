#!/bin/bash
# box_bfvae.sh: BF16 attention + FP8 VAE + VAE tile overlap 32 on the whole 48xl box (8 TP8 replicas, K = 16): does FP8 PV still pay with the VAE levers on (box_bfvae: 86.0 chip-s)?
# (compare box_pv1 / box_pv3: FP8 PV alone 92.4 / 92.2 chip-s a request). Fills the FP8-VAE TP8 graphs first.
until grep -q BOXV_DONE /data/logs/box_vae.log; do sleep 20; done
cd /data/bench && . ./pcs.sh
export CACHE_ROOT=/data/cache_fp8qk PC="$PC_TP8"
E="-e PIKA_ATTN_FP8PV=0 -e PIKA_ATTN_FP8QK=0 -e PIKA_VAE_FP8=1 -e PIKA_VAE_TILE_OVERLAP=32"
CORE_BASE=0 EXTRA_ENV="$E" ./shapes_48xl.sh boxbv_fill 8 1 1 1 > /data/logs/boxbv_fill.driver 2>&1
grep -E "log:" /data/logs/boxbv_fill.driver; grep -q ERR /data/logs/boxbv_fill.driver && { echo FILL_FAILED; exit 1; }
sleep 180
CORE_BASE=0 EXTRA_ENV="$E" ./shapes_48xl.sh box_bfvae 8 1 8 16 > /data/logs/box_bfvae.driver 2>&1
grep -E "median|window" /data/logs/box_bfvae.driver; echo BOXBV_DONE
