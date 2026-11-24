# pyspy_buckets.py PROFILE.txt: where a py-spy `--format raw` profile of a worker's first request
# spent its time. Each stack goes to the first bucket (in order) one of its frames matches; prints
# seconds (samples / rate) per bucket and the top leaf frames of the biggest buckets.
import collections
import re
import sys

RATE = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
BUCKETS = [
    ("nki_trace(frontend)", r"TracerFrontend\._compile|NKIFrontend\.compile"),
    ("nki_mlir_to_bir", r"compile_mlir_to_bir|_run_minimal_pipeline"),
    ("nki_other", r"nki/compiler|nki/framework"),
    ("neuronx-cc/neff", r"neuronx_cc|CompilationCache|compile_neff|subprocess"),
    ("aot_autograd", r"_functorch|aot_autograd|aot_export"),
    ("neuron_fx_passes", r"neuron_dynamo_backend"),
    ("dynamo_trace", r"torch/_dynamo"),
    ("device_exec/sync", r"synchronize|\.cpu \(|_to_copy|neuron::"),
    ("park/unpark", r"_park|_unpark|SharedHostCopy"),
]
totals = collections.Counter()
leaves = collections.defaultdict(collections.Counter)
for line in open(sys.argv[1]):
    line = line.rstrip("\n")
    if not line:
        continue
    stack, _, count = line.rpartition(" ")
    try:
        n = int(count)
    except ValueError:
        continue
    frames = stack.split(";")
    bucket = "other"
    for name, pattern in BUCKETS:
        if any(re.search(pattern, f) for f in frames):
            bucket = name
            break
    totals[bucket] += n
    leaves[bucket][frames[-1][:120]] += n
all_n = sum(totals.values())
print(f"total {all_n / RATE:.0f} s sampled")
for name, n in totals.most_common():
    print(f"{name:24s} {n / RATE:8.1f} s  {100 * n / all_n:5.1f}%")
for name, _ in totals.most_common(3):
    print(f"-- {name}")
    for leaf, n in leaves[name].most_common(5):
        print(f"   {n / RATE:7.1f} s  {leaf}")
