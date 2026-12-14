#!/bin/bash
# box_vae.sh: the 48xl's best TP8 config on the whole box: FP8 PV + FP8 VAE + VAE tile overlap 32, 8 replicas, K = 16
# (compare box_pv1 / box_pv3: FP8 PV alone 92.4 / 92.2 chip-s a request). Fills the FP8-VAE TP8 graphs first.
until grep -q BT_DONE /data/logs/box_bt.log; do sleep 20; done
cd /data/bench && . ./pcs.sh
export CACHE_ROOT=/data/cache_fp8qk PC="$PC_TP8"
E="-e PIKA_ATTN_FP8PV=1 -e PIKA_ATTN_FP8QK=0 -e PIKA_VAE_FP8=1 -e PIKA_VAE_TILE_OVERLAP=32"
CORE_BASE=0 EXTRA_ENV="$E" ./shapes_48xl.sh boxv_fill 8 1 1 1 > /data/logs/boxv_fill.driver 2>&1
grep -E "log:" /data/logs/boxv_fill.driver; grep -q ERR /data/logs/boxv_fill.driver && { echo FILL_FAILED; exit 1; }
sleep 180
CORE_BASE=0 EXTRA_ENV="$E" ./shapes_48xl.sh box_pvvae 8 1 8 16 > /data/logs/box_pvvae.driver 2>&1
grep -E "median|window" /data/logs/box_pvvae.driver; echo BOXV_DONE
