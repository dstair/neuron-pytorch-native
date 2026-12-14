#!/bin/bash
# box_kern.sh: the attention kernel (sustained_rate.py attn_fp8) on all 64 cores at once, FP8 QK+PV then FP8 PV,
# 240 s each, reusing the single-chip runs' caches (sus_qk2.sh): does the FP8-QK kernel slow when the whole box
# runs it (whole-box TP8 QK+PV requests were 50 s vs 42.4 isolated, with unthrottled VAE decode)?
until grep -q BOX_DONE /data/logs/ab_qk_long.log; do sleep 20; done
ALL=$(seq -s " " 0 63)
for arm in qkpv pv; do qk=1; [ $arm = pv ] && qk=0
  echo "== boxk_$arm $(date -u +%T)"; uptime
  CACHE=/data/cache_s2_$arm EXTRA_ENV="-e NKI_ENABLE_TRACE_CACHE=0 -e PIKA_ATTN_FP8QK=$qk -e PIKA_ATTN_FP8PV=1" TAG=boxk_$arm \
    bash /data/bench/tools/sustained_chip.sh attn_fp8 240 37735 "$ALL" > /data/logs/boxk_$arm.out 2>&1 &
  sleep 150; echo "load at 150 s: $(uptime)"; top -bn1 | head -15 | tail -9; wait
  python3 - "$arm" <<'PY'
import re, sys, glob
arm = sys.argv[1]
first, last = [], []
for f in glob.glob(f"/data/logs/sustained_boxk_{arm}_c*.log"):
    m = re.search(r"first 30 s ([\d.]+), last 60 s ([\d.]+)", open(f).read())
    if m: first.append(float(m[1])); last.append(float(m[2]))
print(f"boxk_{arm}: {len(first)} cores, per-core TF/s first 30 s mean {sum(first)/len(first):.1f}, last 60 s mean {sum(last)/len(last):.1f} (min {min(last):.1f}, max {max(last):.1f})")
PY
  sleep 120
done; echo BOXK_DONE
