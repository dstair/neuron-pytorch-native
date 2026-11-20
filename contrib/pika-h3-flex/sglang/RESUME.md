# Resume: Pika-H3-Flex on SGLang-Neuron (state at 2026-11-20 ~18:05 UTC)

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
  `2e1961f`; HEAD `2c05e92` (residency schedule; `5624d5e` NEFF unload). Regenerate the patch with
  `git -C /tmp/sgl-pika diff 2e1961f HEAD > sglang/plugin/sglang-neuron-pika-h3-flex.patch`
  (done for `2c05e92`). If `/tmp/sgl-pika` is gone: `git init` the image plugin and apply the patch.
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

## Done this session (2026-11-20 16:54–18:05 UTC)
- **`r2vimg9` (ref2va, 2 images + video, NEFF unload `5624d5e`): works, too slow.** 111,057 rows
  (not ~96k); exit 0; both requests bit-identical (md5 `970db396…`); frame grid
  `results/r2v_img_grid.jpg` (character + shop + the dancer's poses), soundtrack envelope corr
  0.990 vs `motion.mp4`; JSON `results/pika_ref2va_images_5s.json`; mp4 uploaded to
  `.../pika-h3-flex-videos/pika_ref2va_images_recordshop_5s.mp4`. Times: req 1 (cold) 4,088 s;
  **req 2 2,445 s**: text encode 481 s + DiT step 1 1,879 s are NEFF *reloads* (CCOM
  "Timeout waiting for RX (240 s)" warnings during the DiT reload); steps 2-6 6.0 s each,
  ref encode 35 s, VAE decode 8.8 s. Reload > any cold DiT load (15 s: 844 s), so unloading is
  not usable for serving.
- `motion.mp4` is 10.04 s (854x480, 24 fps); references are truncated to the target's 124 frames.
- **Replacement (`2c05e92`, deployed, patch regenerated):** no unload for ref2va
  (`unload_neffs_above_rows` None); above `park_text_encoder_above_rows` (85k) the text encoder's
  weights are parked during the DiT (`SharedHostCopy`, key per rank), and from then on the VAE
  is parked during the text encode and unparked for the reference encode. The original failure
  was 44 MB short with the VAE parked; the text-encoder shard should free a few hundred MB+.
- `ModelHandleCache` (source in the image at `/workspace/torch_neuronx/.../csrc/core/runtime/`)
  also exports `GetModel`/`StoreModel`/`GetAllCacheKeys` (shared_ptr<ModelHandle>): a selective
  unload (hold handles, Clear, re-store) is possible through a small C++ shim (g++ is in the image).
- `tools/ring_sweep.py`: standalone 8-rank ring-kernel sweep vs fp32 reference.
- Ring kernel reading: at 7 heads/rank (odd, LNC2 split) both 9.8k and 13.6k rows take the same
  path (HBM accumulator, unrolled; `choose_q_group` returns None because of the odd head split,
  ~0.69M vs ~1.29M estimated instructions). No path switch between them.

## In flight (box queue, started 18:00 UTC)
1. `p15e` (queue17): 15 s re-measure, `--runs 15:6,15:6,15:6`; then `/data/logs/queue17.done`.
2. `queue18.sh` (after queue17): `ring` container, `ring_sweep.py 9824 10240 11264 12288 13632`
   on cores 0-7 (log `/data/logs/ring.log`, cache `/data/cache_ring`); `prof` container,
   `prof_fp8.py {bf16,fp8} 4736` on core 8 into `/data/cache_prof/neff_{bf16,fp8}` (log
   `/data/logs/prof.log`) for `neuron-profile capture`. `/data/logs/queue18.done`.
3. `queue19.sh` (after queue18): `r2vimg10`, ref2va images with `2c05e92`, `--runs 5:6,5:6,5:6`,
   tag `r2v_img10_`. Check `Pika: DiT at ... parked [...]` lines, NRT_RESOURCE, per-request
   times; output should be bit-identical to r2vimg9 (md5 `970db396…`). If the DiT still fails
   to load: OOM table, then fp8_ffn or the selective-unload shim.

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
