#!/bin/bash
# memmon.sh OUT: every 10 s, the sgl_diffusion workers' total and max anon RSS (GB), host free.
out=$1
while true; do
  ps -eo rss=,comm= | awk -v t="$(date -u +%H:%M:%S)" '/sgl_diffusion/ {n++; s+=$1; if ($1>m) m=$1} END {printf "%s workers=%d total_gb=%.1f max_gb=%.1f\n", t, n, s/1048576, m/1048576}' >> "$out"
  free -g | awk 'NR==2 {print "   free_gb=" $4 " avail_gb=" $7}' >> "$out"
  sleep 10
done
