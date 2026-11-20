# Resume: Pika-H3-Flex on SGLang-Neuron (state at 2026-11-20 ~16:45 UTC)

Read `sglang/README.md` first (results, design, how to run). This file is the live state.

## Box
- trn2.48xlarge `i-0f2fead61957b77b3`, ap-south-2b, capacity block `cr-0d7fb090183ae9198`
  (**ends 2026-11-21 11:30 UTC**), CFN stack `pika-h3-trn2-48xl-v2` (params updated to this CR and
  the Ubuntu 26.04 torch-neuronx 2.14 DLAMI). SSH: `deploy/boxsg.sh run '...'` / `put LOCAL REMOTE`
  (run from `contrib/pika-h3-flex/`). Wrap long remote commands in `timeout`.
- Instance role has an inline policy `DstairNeuronModelsRW` (RW on the models bucket), added by hand.
- Image: `sglang-neuron-pika:v0.1.0` (= v0.1.0 + ffmpeg, `sglang/Dockerfile`).
- Plugin tree in use: `/data/sglang-neuron` (image plugin + `sglang/plugin/*.patch`). Source of truth
  for edits: `/tmp/sgl-pika` on the workstation, a git repo whose base commit is the image plugin
  `2e1961f`; HEAD `5624d5e` (NEFF unload). Regenerate the patch with
  `git -C /tmp/sgl-pika diff 2e1961f HEAD > sglang/plugin/sglang-neuron-pika-h3-flex.patch`
  (done for `5624d5e`). If `/tmp/sgl-pika` is gone: `git init` the image plugin and apply the patch.
  To deploy an edited file: `deploy/boxsg.sh put /tmp/sgl-pika/<path> /data/sglang-neuron/<path>`
  (no tarball needed). `pika_h3_flex*.py` are not in the compile-cache kernel digest; a kernel-source
  edit needs a restamp:
  `docker run ... -m sglang_neuron.backend.compile_cache stamp /cache/neff /cache/hlo` (see README).
- Compile cache `/data/cache` (neff/hlo), digest `d85d5929…`, warm for every shape below,
  including ref2va with images (compiled 13:25–14:21 by the failed `r2vimg` run).
- Checkpoint trees: `/data/models/Pika-H3-Flex-Neuron` (fl2va/t2va), `/data/models/Pika-H3-Flex-Ref2VA-Neuron`.
- Bench: `/data/bench` (`bench_h3.py`, `run_container.sh`, `fp8_bench.py`, `video_compare.py`,
  `frames.py`, `grid.py`, `audio_corr.py`, `psnr.py`, `memmon.sh`, refs in `refs/`), outputs
  `/data/bench/out`, logs `/data/logs` (`<name>.log` written when the container exits; live:
  `docker logs <name>`), host memory `/data/logs/memmon.log` (memmon running). Jobs run as
  `queueN.sh` scripts started with `nohup`.
- Do NOT use `pkill -f`/`pgrep -f` with a pattern that appears in your own ssh command line.
- Box backup (scripts + refs + img, no outputs): `s3://dstair-neuron-models-ap-southeast-4/pika-h3-flex-videos/box_backup/bench_scripts_20261120.tgz`.

## Weights
- `s3://dstair-neuron-models-ap-southeast-4/MiniMax-H3/` (incl. `transformer_ref/`, verified sha256),
  `.../Pika-H3-Flex/` (incl. `ref2va/`). Older mirror: `s3://pika-h3-transfer-933591302813-apse4`.
- Sample videos: `s3://dstair-neuron-models-ap-southeast-4/pika-h3-flex-videos/` (one per workload).

## Working (committed, measured)
t2va 5 s 7.6 s; fl2va 8.3/9.3 s; 10 s 20.8 s; 15 s 45 s (49-50 s measured with VAE parking before its
threshold was raised to 110k rows; re-measure queued, see below); ref2va 5 s + 5 s video ref 49 s;
FP8 FFN (+ConvRot) works, memory -1.1 GB/core, speed neutral, 4-seed quality in README.

## In flight (started 16:01 UTC by `/data/bench/queue17.sh`, log `/data/logs/queue17.out`)
1. **`r2vimg9`: ref2va with image references** (record-shop: `character.jpg` + `environment.jpg` +
   `motion.mp4`, 5 s, runs `5:6,5:6`, tag `r2v_img_`). Diagnosis of the previous failure (`r2vimg`,
   log `/data/logs/r2vimg.log`, 14:21): host memory was fine; the **DiT NEFF failed to load on the
   device** (`NRT_RESOURCE`, "Failed to allocate 44 MB, usage: dma rings spill", HBM 23.86/24 GB:
   tensors 7.0 GB, shared scratchpad 4.6 GB, spill rings 11.0 GB). The encode-phase NEFFs were still
   loaded: one (id 1005, with collectives, likely a text-encoder graph with the vision tokens)
   keeps a 4.6 GB scratchpad reservation and 1 GB spill per NC. The DiT NEFF itself needs ~5 GB spill
   per physical NC. torch-neuronx keeps every loaded NEFF in `ModelHandleCache` for the life of the
   process and has no Python unload API.
   **Fix (`5624d5e`)**: `pika_h3_flex.unload_neffs()` calls the exported C++
   `NeuronResourceManager::Instance().GetModelHandleCache().Clear()` through ctypes on
   `torch_neuronx._C` (sync, clear, sync). Each handle is `nrt_unload`ed, and the next call reloads
   it from the NEFF bytes held in host memory, with no recompile. Single-core test
   (`/data/bench/unload_test.py`): `nrt_unload` logged, reload OK, output bit-identical.
   It is called in `denoise` before the DiT when rows > `unload_neffs_above_rows` (85k for the ref2va
   class, None for t2va/fl2va). It is also called at the start of the next request
   (`_begin_request`, flag `_unload_neffs_pending`), so that request's encodes don't load beside a
   resident DiT NEFF.
   At 16:22 the run was in its first request (64 workers loaded at 16:04, 8 workers at 100% CPU,
   presumably tracing; no compiles). The previous attempt spent ~33 min before the DiT phase.
   **Check**: `cat /data/logs/r2vimg9.exit`; grep the log for `Pika: unloaded`, `NRT_RESOURCE`,
   `MiniMax-H3 pika ref2va`, `BENCH`; `ls /data/bench/out | grep r2v_img`.
   - If it works: note the per-request times. Request 2 shows the reload cost of the unloads; if it
     is large, unload only what is needed. That would need erasing single keys, which the C++ cache
     does not expose. Also note the sequence row count. Copy outputs locally, build a frame grid
     (`frames.py`/`grid.py`, like `results/r2v_grid.jpg`), check audio vs the motion reference
     (`audio_corr.py`), upload one mp4 to the videos prefix, add a README results row and
     `results/pika_ref2va_images_5s.json` (from `/data/bench/out/r2v_img_bench_*.json`).
   - If the DiT still fails to load: read the OOM table (`docker cp r2vimg9:/tmp/neuron_mem_table_device_*_nc_*.log`).
     Fallbacks: `fp8_ffn` (-1.1 GB/core), park the VAE for this request (lower `park_vae_above_rows`),
     or fewer/smaller image references.
   - If it fails in the decode (DiT NEFF still resident, ~96k rows < VAE park threshold 110k): also
     unload before the decode, or lower `park_vae_above_rows`.
2. **`p15e`: 15 s re-measure** (`--runs 15:6,15:6,15:6`, tag `p15e_`), runs after `r2vimg9`. It is
   unaffected by the unload (t2va class threshold is None). Expect ~45 s on the third run; update the
   README 15 s row and `results/pika_t2va_15s.json` if it differs.
   `/data/logs/queue17.done` appears when both are finished.

## Open (priority order)
3. FP8 kernel speed: ~140 TFLOPS ceiling ≈ BF16; needs a `neuron-profile` capture of the kernel NEFF
   (`/data/bench/prof_fp8.py` compiles one call into a clean cache). Stationary-reuse and stripe-DMA
   variants measured, no gain.
4. Ring-attention kernel non-finite past ~10k rows/core (worked around by `_RING_MAX_LOCAL_ROWS`).
5. Before the reservation ends (2026-11-21 11:30 UTC): commit the repo (uncommitted: regenerated
   patch, new `tools/{frames,grid,audio_corr,psnr}.py`, this file, README), upload wanted outputs
   to S3. The box disks are ephemeral.

## Uncommitted in the repo right now
`sglang/plugin/sglang-neuron-pika-h3-flex.patch` (now includes `5624d5e`),
`sglang/tools/{frames,grid,audio_corr,psnr}.py`, `sglang/RESUME.md`, `sglang/README.md`.
