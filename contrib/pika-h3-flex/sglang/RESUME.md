# Resume: Pika-H3-Flex on SGLang-Neuron (state at 2026-11-20 ~18:55 UTC)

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
FP8 FFN v1 (+ConvRot): memory -1.1 GB/core, step -0.8%. **FP8 FFN v2 (fp8_linear_v2, WIP patch): FFN 1.84x BF16 on device, DiT step -6.3% (0.803 vs 0.857 s), -1.44 GB/core, 4-seed quality = v1** (README FP8 section).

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

## FP8 kernel (priority 1), 18:10–18:55 UTC
- **The "FP8 = BF16 speed" result was a measurement artifact** (eager host timing: FP8 is several
  NEFF launches, BF16 one). Device profiles (`neuron-explorer capture` of single-core NEFFs from
  `tools/prof_fp8.py` / `tools/prof_ffn.py`, summaries in `results/prof_*_summary.json`):
  up+gate 4736x5376->3584: BF16 1.379 ms vs FP8 v1 **0.985 ms** (185 vs 132 TFLOPS); steady-state
  FP8 matmul cadence 216 ns = BF16's, each 2x the work. Losses: ~150 us of per-block PE stalls
  (next block's quantize/transposes), 7.5% padded rows, 25% of time power-throttled at 0.5.
  `affine_range` over row blocks: no change (985.1 us).
- Whole FFN, ONE compiled graph each (as in the DiT), device: BF16 fused nkilib MLP **2.222 ms**,
  FP8 v1 2.067 (pad 320 us overlapped, unfused silu*mul 155 us, output crop 157 us), FP8+rot 2.431.
- **`fp8_linear_v2`** (scratch plugin `/tmp/sgl-pika`, saved as `plugin/wip-fp8v2-ringprobe.patch`;
  on the box only in `/data/sgl-exp`): per-core static tile lists (any M, short tail block, partial
  last tile: no pad/crop), two activation slots (quantize b+1 during matmuls b), one-op rescale
  (`scalar_tensor_tensor`), fused SwiGLU epilogue (`pack_swiglu_weight`: [up 256 | gate 256]
  stripes). **Device: whole FFN 1.350 ms = 1.65x BF16** (wall 1.58 vs 2.49 ms). Correct:
  `tools/fp8_v2_check.py` ALL PASS (bit-identical to v1 at 4736/13632, swiglu rel 0.0017 = quant
  error, ragged 129/300/1000). Remaining: ~180 us PE stalls = transpose PSUM evictions on Vector
  (1064 COPYs, 295 us) + GpSimd software-DGE weight loads (88% busy).
- **v2b** (commit `0dffc60` in scratch): 8 transposes per PSUM bank evicted on Scalar, hwdge weight
  loads. Check + profile queued (`queue23.sh`, logs `v2bchk.log`, `ffn_fp8v2b.log`,
  `/data/prof/summ_ffn_fp8v2b.json`).
- The DiT's FP8 FFN is switched to v2 + fused SwiGLU in scratch (`MiniMaxH3SwiGLU.quantize_fp8` /
  `_forward_fp8`); **not yet run end to end** (needs a t2va 5 s fp8_ffn run vs the old FP8 output
  and BF16, then the main patch regenerated).

## Ring NaNs (priority 2)
- Standalone 64-rank harness `tools/ring_sweep.py` on the production CP rings (mesh columns; cores
  0-7 are not a routable ring): **exact at 9824 AND 13632 rows/rank** with random data, with block
  44's real QK-norm gains (bound 95 nats; max_err 0.013), and with 9 pad keys. Every ring block's
  bound is <= 95.5 (45/48/49 are gathered); the kernel clamps sum >= 1e-37, so underflow gives 0,
  not NaN. **The kernel alone does not reproduce the failure**: it needs the DiT graph or real
  activations.
- In-model probe (scratch `213772f`, env `PIKA_RING_PROBE=1`): every ring block computes ring AND
  gathered, keeps gathered, records (ring non-finite count, max |ring - gathered|, max |gathered|)
  in a per-block buffer; logged after denoise as `PIKA_RING_PROBE rank r block b ...`.
  `queue24.sh` runs it at 15 s (`probe15`, tree `/data/sgl-probe`, cache copy `/data/cache_probe`
  restamped) after v2b. An old 2026-11-19 `probe15` container (text-encoder offload test,
  collectives bootstrap failure) is unrelated; its log is `/data/logs/probe15_20261119.log`.

## nkilib (~/dev/nki-library, image nkilib) tried 21:00-21:45 UTC
- **Fused FP8 MLP (`core/mlp/mlp.py`, `QuantizationType.ROW`)**, `tools/nkilib_fp8_mlp.py`:
  `float8_e4m3fn` weights are rejected on trn2 at trace time ("not supported on this target
  (TRN2 and earlier) ... set UNSAFE_FP8FNCAST=1"); with `UNSAFE_FP8FNCAST=1` (exact here: weights
  clamped to +-240) it fails in `_evict_gate_res_tile` (`mlp_cte_basic_projection.py:922`,
  IndexError on `hidden_scales_sbuf_list`): the ROW gate/up path requires an already-FP8 hidden
  input with packed row scales (`mlpp_input_has_packed_scale`, i.e. `rmsnorm_quant` output) and
  allocates no scales for a BF16 input. Its BF16 mode: 2.47 ms wall, rel 0.0029 (= the DiT's).
  Not pursued: it would need our own activation quantization into nkilib's packed layout, for a
  small gain over v2b (1.84x).
- **Ring attention (`experimental/attention/ring_attention_fwd.py`, `ring_attention_spmd_fwd`,
  online softmax)**, harness `RING_IMPL=nkilib`: works on trn2, exact at 13632 rows/rank with
  real gains (0 non-finite, max_err 0.017-0.023), 105-108 ms warm vs the plugin const-max kernel's
  91-101 ms. **No pad-key support**, and its LSE output (`training=True`, which would allow an
  exact pad correction) needs rows/rank % 128 == 0 (13632 is not): unusable as is, since the DiT
  pads to a multiple of 16 with 0-15 prompt-dependent pad keys.
- Ring in-model probe (`probe15b`, blocks 0/36/44) was killed before its DiT finished compiling
  (in favour of the nkilib test). The all-47-block probe does not fit (NRT_RESOURCE).
- **Is the ring worth it at all?** A/B at 10 s in tree `/data/sgl-probe2` (`queue29.sh`): `r10ring`
  (ring, as shipped): steps 2.60-2.72 s, warm denoise 16.5 s, wall 22.5 s (this tree's DiT
  recompiled; README's run: 2.50 s steps). `r10gath` (`PIKA_RING_MAX_LOCAL_ROWS=0`, gathered K/V
  everywhere) running.

## In flight (box queue, 20:57 UTC; instance expected to be lost ~05:30 UTC 2026-11-21)
`queue26.sh`: `probe15b` (15 s, `PIKA_RING_PROBE=1 PIKA_RING_PROBE_BLOCKS=0,36,44`, tree
`/data/sgl-probe2`, cache `/data/cache_probe2`; all-47-block probe = NRT_RESOURCE) ->
`queue27.sh`: (1) `tools/nkilib_fp8_mlp.py 4736 {row,bf16}` (nkilib fused MLP with
`QuantizationType.ROW`, logs `nkimlp_{row,bf16}.log`, profile `/data/prof/summ_nkimlp_row.json`);
(2) `RING_IMPL=nkilib GAIN_BLOCK=44 ring_sweep.py 13632 9824` (nkilib
`ring_attention_spmd_fwd`, online softmax; log `ring_nki.log`).
Held: `r2vimg10` (ref2va images, residency schedule `2c05e92`).

## Backups (2026-11-20 20:54 UTC)
`s3://dstair-neuron-models-ap-southeast-4/pika-h3-flex-videos/box_backup/backup_20261120T2054.tgz`
(box scripts, `/data/sgl-exp` + `/data/sgl-probe2` trees, logs, profile summaries) and
`.../sgl-pika-scratch-20261120T2054.bundle` (`git clone` it: the scratch plugin repo, base
`2e1961f` = image plugin). Local copies in `~/dev/pika-h3-box-backup/`.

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
