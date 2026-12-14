"""Summarize a shapes_48xl.sh run: per-replica warm-up and timed request times, and the box's
cost per request (16 chips x the timed window / timed requests), from the replicas' BENCH lines.

    python3 shapes_summary.py TAG LOG...
"""
import json
import statistics
import sys

CHIPS = 16


def main():
    tag, logs = sys.argv[1], sys.argv[2:]
    timed, rows = [], []
    for path in logs:
        runs = [json.loads(line[6:]) for line in open(path, errors="replace") if line.startswith("BENCH {")]
        err = "" if runs else next((l.strip()[:160] for l in open(path, errors="replace") if "Error" in l), "no runs")
        warm = runs[1:]
        timed += warm
        rows.append((path.rsplit("/", 1)[-1], runs[0]["wall_s"] if runs else None,
                     [r["wall_s"] for r in warm], err))
    print(f"== {tag}")
    for name, first, walls, err in rows:
        print(f"{name}: first {first} s, timed {walls}" + (f"  ERR {err}" if err else ""))
    if not timed:
        return
    window = max(r["t_end"] for r in timed) - min(r["t_start"] for r in timed)
    walls = [r["wall_s"] for r in timed]
    n = len(timed)
    print(f"timed requests {n}, median {statistics.median(walls):.2f} s (min {min(walls):.2f}, max {max(walls):.2f})")
    print(f"window {window:.1f} s -> {n / window * 3600:.0f} req/h, "
          f"box cost {CHIPS * window / n:.1f} chip-s/request (3xl best: 76-80; 48xl TP8xCP8: ~112)")


if __name__ == "__main__":
    main()
