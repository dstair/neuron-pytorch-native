# Resume: Pika-H3-Flex on SGLang-Neuron (state at 2026-11-20 ~14:30 UTC)

Read `sglang/README.md` first (results, design, how to run). This file is the live state.

## Box
- trn2.48xlarge `i-0f2fead61957b77b3`, ap-south-2b, capacity block `cr-0d7fb090183ae9198`
  (**ends 2026-11-21 11:30 UTC**), CFN stack `pika-h3-trn2-48xl-v2` (params updated to this CR and
  the Ubuntu 26.04 torch-neuronx 2.14 DLAMI). SSH: `deploy/boxsg.sh run '...'` / `put`.
- Instance role has an inline policy `DstairNeuronModelsRW` (RW on the models bucket), added by hand.
- Image: `sglang-neuron-pika:v0.1.0` (= v0.1.0 + ffmpeg, `sglang/Dockerfile`).
- Plugin tree in use: `/data/sglang-neuron` (image plugin + `sglang/plugin/*.patch`; source of truth
  for edits was `/tmp/sgl-pika` on the workstation, a git repo whose base commit is the image
  plugin `2e1961f`; regenerate the patch with `git diff 2e1961f HEAD`).
- Compile cache `/data/cache` (neff/hlo), restamped after every edit to a kernel-source file:
  `docker run ... -m sglang_neuron.backend.compile_cache stamp /cache/neff /cache/hlo` (see README).
- Checkpoint trees: `/data/models/Pika-H3-Flex-Neuron` (fl2va/t2va), `/data/models/Pika-H3-Flex-Ref2VA-Neuron`.
- Bench: `/data/bench` (`bench_h3.py`, `run_container.sh`, `fp8_bench.py`, `video_compare.py`,
  `memmon.sh`), outputs `/data/bench/out`, logs `/data/logs`. Jobs run as `queueN.sh` scripts.
- Do NOT use `pkill -f`/`pgrep -f` with a pattern that appears in your own ssh command line.

## Weights
- `s3://dstair-neuron-models-ap-southeast-4/MiniMax-H3/` (incl. `transformer_ref/`, verified sha256),
  `.../Pika-H3-Flex/` (incl. `ref2va/`). Older mirror: `s3://pika-h3-transfer-933591302813-apse4`.
- Sample videos: `s3://dstair-neuron-models-ap-southeast-4/pika-h3-flex-videos/`.

## Working (committed, measured)
t2va 5 s 7.6 s; fl2va 8.3/9.3 s; 10 s 20.8 s; 15 s 45 s (49-50 s measured with VAE parking before its
threshold was raised to 110k rows — re-measure); ref2va 5 s + 5 s video ref 49 s; FP8 FFN (+ConvRot)
works, memory -1.1 GB/core, speed neutral, 4-seed quality in README.

## In flight / open (priority order)
1. **ref2va with image references** (record-shop: 2 images + motion.mp4, 5 s): container `r2vimg`
   from `/data/bench/queue16.sh`, log `/data/logs/r2vimg.log` (written at exit; live: `docker logs r2vimg`),
   host memory in `/data/logs/memmon.log`. Prior attempts failed on (1) TE stage-0 OOM, (2) Gloo 30 min
   timeout, (3) symbolic VAE shapes, (4) DiT device OOM, (5) host OOM — all fixed in `36ee61f`.
   Remaining risk: the ~19 GB/worker host spike while the DiT NEFF first loads (64 workers, 2 TB).
   If it host-OOMs again: stagger first DiT load, or try `fp8_ffn`, or fewer image references.
   If it works: copy outputs, run `video_compare`/frames, upload to the videos prefix, update README.
2. Re-measure 15 s after the VAE-parking threshold change (expect ~45 s warm).
3. FP8 kernel speed: ~140 TFLOPS ceiling ≈ BF16; needs a `neuron-profile` capture of the kernel NEFF
   (`/data/bench/prof_fp8.py` compiles one call into a clean cache). Stationary-reuse and stripe-DMA
   variants measured, no gain.
4. Ring-attention kernel non-finite past ~10k rows/core (worked around by `_RING_MAX_LOCAL_ROWS`).
5. Before the reservation ends: make sure everything wanted is in git/S3 (box disks are ephemeral).
