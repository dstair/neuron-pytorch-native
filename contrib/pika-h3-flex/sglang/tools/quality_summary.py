# quality_summary.py compare.jsonl: per config (the compared file's tag prefix), the mean over
# seeds of video_compare.py's metrics against the reference, plus the reference's own
# seed-to-seed line (what an unrelated sample of the same prompt scores).
import collections
import json
import re
import sys

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
keys = ("psnr_mean", "ssim_mean", "audio_envelope_corr", "audio_log_spectral_distance")
groups = collections.defaultdict(list)
for row in rows:
    tag = "ref seed vs seed" if row.get("note") else re.match(r"([a-z0-9]+?)run", row["b"]).group(1)
    groups[tag].append(row)
print(f"{'config':18s} {'n':>2s} " + " ".join(f"{k:>28s}" for k in keys))
for tag, items in sorted(groups.items()):
    means = [sum(r[k] for r in items) / len(items) for k in keys]
    spread = [f"{m:.3f} [{min(r[k] for r in items):.3f},{max(r[k] for r in items):.3f}]" for m, k in zip(means, keys)]
    print(f"{tag:18s} {len(items):2d} " + " ".join(f"{s:>28s}" for s in spread))
