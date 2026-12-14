# Pika-H3-Flex on SGLang-Neuron

Port of Pika-H3-Flex (MiniMax-H3 + Pika's six-step LoRA adapter) to the
[SGLang-Neuron](https://github.com/sgl-project/sglang-neuron) MiniMax-H3 pipeline
([recipe](https://github.com/sgl-project/sglang-neuron/blob/main/docs/model-recipes/minimax-h3.md)),
on PyTorch Native (torch-neuronx 2.14.3), trn2.48xlarge, TP=8 × CP=8 on 64 logical cores.

It covers t2va, fl2va (first/last keyframes), **15 s** clips and **ref2va with video and image
references** (with their soundtrack). It replaces the vLLM-Omni port in this directory
(`../deploy/apply_*.py`) for those tasks, and is **about 3–10× faster per request**.

## trn2.3xlarge (1 Trainium2, 4 logical cores, TP4), 2026-11-24

5 s t2va (768×1344×124 + audio), 6 steps, warm, server-style (MP4 written in the stage):

| config | text enc | denoise | VAE dec | audio | **request** | vs BF16 (4 seeds) |
|---|---|---|---|---|---|---|
| **FP8** (DiT FFN + attention, text-encoder MLPs) — `deploy/feas7_3xl.sh` | 2.6 s | 64.5 s (10.7 s/step) | 10.3 s | 0.84 s | **78.3 s** | 18.9 dB, SSIM 0.78 |
| same, first config that ran (`feas5`: DiT parked for the decode, VAE back after every text encode) | 4.7 s | 65.8 s | 10.3 s | 0.85 s | 82.0 s | |
| + `attention_heads_per_call: 2` (`deploy/feas8_3xl.sh`, the current best) | 2.6 s | 62.2-64.4 s | 10.3-12.6 s | 0.84 s | **76.0-80.5 s** | |
| + `PIKA_VAE_FP8=1 PIKA_VAE_TILE_OVERLAP=32`, BF16 attention, **sustained** K = 10 (`deploy/ab5_3xl.sh`; BENCHMARKS.md "trn2.3xl sustained A/B") | | 58.9-61.5 s | 7.0-8.4 s | | **73.7 s** plateau (69.8 cold; the feas8 config's plateau is 79.2 s) | VAE 39.4 dB / SSIM 0.978 vs the BF16 VAE |
| **10 s** t2va (768×1344×243, ~73k rows), feas8 config (`deploy/t10s_3xl.sh`) | 2.6 s | 221.4 s (36.9 s/step) | 26.1 s | 1.3 s | **251.5 s** | coherent (`results/trn2_3xl_t2va_10s_grid.jpg`) |
| **Server** (`sglang serve`, `/v1/videos`, `deploy/serve_3xl.sh`), 5 s t2va, feas8 config | 2.6 s | 62.0 s | 10.3 s | 0.85 s | **76.8 s** end to end | MP4 byte-identical to the offline run, same seed |
| **fl2va** first + last keyframe, 5 s (41.8k rows; `deploy/fl2va_3xl.sh`) | 3.3 s (+2.1 s keyframe encode) | 74.3 s | 10.3 s | 0.85 s | **91.0 s** | frame 0 / 123 vs keyframes 36.8 / 35.5 dB (`results/trn2_3xl_fl2va_check.jpg`) |
| BF16 reference (`qref`) | 6.1 s | 76.8 s | 11.8 s | 0.86 s | 95.6 s | — |
| old vLLM-Omni port, TP4 BF16 | 4.3 s | 221 s | 20.7 s | | 246 s | |

Two unrelated BF16 samples of the same prompt score 12.2 dB / SSIM 0.64; the 48xl's FP8-FFN-only
was 17.9–18.4 dB. FP8 keeps the sample: same composition, pose, motion and light on every seed
(`results/trn2_3xl_ref_vs_fp8_4seeds.jpg`, BF16 rows above FP8 rows). Per chip, 82 chip-seconds a
request vs the 48xl's ~112.

What one 24 GB core forced (each a config switch, default off; CPU tests in `tests/`):
- **Weights**: `adaln_table` (the 50 blocks' 26 GB of AdaLN projections become a 0.12 GB host table
  of 13 timesteps: Pika's schedules are fixed), `fp8_attn`, `text_encoder_fp8` (SwiGLU MLPs).
- **Host RAM at compile**: the whole-DiT graph needs >110 GB in neuronx-cc (124 GB host) ->
  `compile_per_block` (prologue, ONE shared block graph via `functional_call`, epilogue; 27 GB).
- **HBM**: the block NEFF holds 7.4 GB (DMA spill 4.9 + scratchpad 2.5), so the DiT runs alone:
  `residency` parks the text encoder and VAE on the host during the DiT and the DiT during the
  decode (parking moves buffers too: the packed FP8 weights are buffers); `PIKA_HOST_COPY_DIR`
  puts the copies on the NVMe. The VAE merge runs one graph per column slot past 4 slots a rank.
- **Trace time**: Dynamo ignores `functools.cache`, so every FP8 call site re-registered and
  re-traced its NKI kernel (~1000 traces a DiT, also on the 48xl): the v2 launcher is a module
  global and `get_config` is memoized per kernel, shape and constants, and stored on disk under
  the NEFF cache (`_NkiConfigStore`): a new process's first request 1341 s -> 577 s.
- Still per process: the runtime loads the 1.4 GB block NEFF (227 MB of SP queue JSON, ~1.8 M PE
  instructions a core, mostly the unrolled 37.7k-row attention) in ~7 min at 0% core utilization.

Cold start (server, warm caches): healthy after 534 s, first request 265 s (the split-attention
NEFFs load in seconds); previously load 489 s + first request ~500 s (of which ~5 min is the runtime loading the block
NEFF); a warm request's weight swaps are text encoder in 2.5 s and VAE in 1.6 s
(`PIKA_PARK_TIMING=1`). Quality A/Bs (4 seeds vs BF16): FP8 text encoder 19.0 dB vs 18.9 with it,
ConvRot rotation 19.0 dB (no gain, same speed): `results/trn2_3xl_quality_summary.txt`. Block
profile (`results/trn2_3xl_prof_block_fp8_summary.json`): 209 ms a block (x 50 x 6 = 95% of the
denoise), MFU 77% (HLO), all engines ~75% busy, attention_cte 141.8 ms of it (68%), throttled to
~79% of peak on average.

**ref2va (video reference)**: works with a **3 s video+audio reference** (58.2k rows; warm
**188.5 s**: reference encode 27.2 s, denoise 140.9 s, decode 13.7 s; output follows the
reference's motion, `results/trn2_3xl_ref2va_3sref_grid.jpg`; `deploy/ref2va_3s_3xl.sh`). What it
needed: the VAE encoder at 128-px tiles for video clips (`PIKA_VAE_ENCODE_TILE=128`; the 256-px
FP32 clip NEFF does not stage), the text encoder and DiT parked for the reference encodes, the
references encoded before the text encode (`encode_references_first`).
**A 5 s reference (81.6k rows) still fails**: in the serving process, NEFFs fail to stage with
`NMGR:dlr_kelf_stage Failed to create logical core info for subgraph 0 to 1` (NRT_RESOURCE in
`nrt_load_util`, no HBM pressure: ~8 GB used). The same NEFFs stage standalone
(`neuron-explorer capture`, LNC2). Moving work out of the failing graph moves the failure on:
attention by heads (1 or 2 a call) -> still fails; by query rows -> still fails; by query and key
rows (`attention_kv_rows_per_call`, exact softmax merge, device-checked) -> fails; adding
`unload_neffs_above_rows: 0` (every encode NEFF unloaded before the DiT) -> every DiT graph stages
but the epilogue's then fails ("Failed to load collectives for model"). Not the driver
(2.x.12078 prerelease and released 2.31.8 both fail), not scratchpad (failing NEFFs need 0-3.9 GB,
working ones 3 GB), not vm.max_map_count. Looks like a per-process staging resource the loaded
NEFFs consume; next: an NRT-side repro for the Neuron runtime team, or LNC1 (no subgraph 0->1).

Server request body (MiniMax-H3 canonical schema `minimax_h3.request/v1`; `task` and `target` are
required): `{"task": "t2va", "prompt": "...", "target": {"short_edge": 768, "aspect_ratio": "16:9",
"duration_seconds": 5.0}, "num_inference_steps": 6, "seed": 42}` -> `POST /v1/videos`, then poll
`GET /v1/videos/{id}` until `completed`.

Run: `deploy/bootstrap_3xl.sh` (image + weights), then `deploy/feas7_3xl.sh` (three requests); the
quality study is `deploy/quality_3xl.sh`, the block profile `deploy/prof_block_3xl.sh`.

## Results (trn2.48xlarge, 768×1344, 124 frames = 5.2 s @ 24 fps + 32 kHz stereo, warm)

| Workload | vLLM-Omni port (TP=8, 8 cores) | **SGLang-Neuron (TP8×CP8, 64 cores)** |
|---|---|---|
| Pika t2va, 6 steps | 82.4 s (9.0 s/step, VAE 13.1 s) | **7.6 s** (0.86–0.90 s/step, VAE 1.09 s) |
| Pika t2va, 3 steps | ~55 s | **4.9 s** |
| Pika t2va, 2 steps | ~45 s | **4.1 s** |
| Pika fl2va, first keyframe, 6 steps | 83.5 s | **8.3 s** (frame 0 vs keyframe: 37.0 dB) |
| Pika fl2va, first + last keyframe, 6 steps | — | **9.3 s** (frame 0: 37.4 dB, frame 123: 34.7 dB) |
| Pika t2va **10 s** (243 frames), 6 steps | — | **20.8 s** (2.5 s/step, VAE 3.4 s) |
| Pika t2va **15 s** (362 frames), 6 steps | 144 s (TP8×CP8 + host weight swap) | **45.4 s** (5.6 s/step, VAE 4.4 s) |
| Pika **ref2va**, 5 s reference video (+soundtrack) → 5 s, 6 steps | — | **49.2 s** (ref encode 19.2 s, 3.1 s/step, 81.6k rows) |
| MiniMax-H3 base t2va, 50 steps (49 DiT forwards) | — | **44.0 s** (0.84–0.90 s/step) |
| Pika **ref2va**, 2 image refs (2048 px) + 5 s video ref → 5 s, 6 steps | — | **runs** (111k rows); 2,445 s/request with the NEFF unload, see *Memory* 4 |
| **Pika t2va 5 s, FP8 FFN v2 + x264 superfast, server-style** (MP4 path returned) | — | **6.95 s** (0.80 s/step, VAE 1.18 s, MP4 0.31 s) |

15 s: the third warm request. The second one pays a one-off ~67 s on its first step: the DiT
graph recompiles once after its weights first come back from the host (see *Memory*). ref2va:
the robot follows the reference dancer's poses, and the output soundtrack's 50 ms loudness
envelope correlates 0.992 with the reference's (0.23 for an unrelated clip); see
`results/r2v_grid.jpg`.

Throughput: one 64-core engine at 7.6 s/request is ~470 req/h; the vLLM port's ceiling was
8 × TP=8 engines ≈ 350 req/h. So this is ~11× lower latency and ~1.3× higher throughput on the
same box.

The last row is the fastest configuration measured (2026-11-21, with the final patch's code, see
*Request time*). The rows above it are BF16 with SGLang's default `fast` x264 preset and the
frames returned to the client, which costs ~0.9 s more per 5 s request.

Wall time is `DiffGenerator.generate` end to end (it includes the MP4 mux). Per-stage times are
SGLang's request metrics, recorded on rank 0. Raw logs: `results/`.

**Cold start.** The first request at a new shape compiles its graphs: about 5–9 min at 5 s, and
41 min at 10 s (the VAE decode graph alone took 27 min). The compiled graphs are kept in `/data/cache` across containers. Even with
a warm cache, the first request of a process spends ~200–300 s loading the NEFFs onto all 64 ranks,
so warm up servers before taking traffic (`sglang serve --warmup-mode request`).

### Memory: what made 15 s and ref2va fit

Stock SGLang-Neuron keeps, per logical core (24 GB): the 6.5 GB text-encoder shard (replicated
over all 8 CP groups), the 8.3 GB DiT shard and a VAE copy. 15 s failed to load its DiT NEFF
(`NRT_RESOURCE`), and so did a 5 s + 5 s-reference ref2va request (~81k rows). Four changes:

1. **Text encoder as a pipeline over the CP group** (`encoders.py`, `stage_group`): CP rank *s*
   holds Qwen3-VL blocks `stage_layer_ranges(50, 8)[s]` (7,7,6,6,6,6,6,6) and only stage 0 the
   embedding and vision tower; `(hidden, residual)` hop stage to stage over the CP group's Gloo
   twin. 17.25 → 12.07 GB allocated per core, **bit-identical output** (same video pixels), no
   host-RAM cost (the alternative, parking the encoder on the host, OOM-killed the 2 TB host).
   On for Pika (`text_encoder_stages`), off for base MiniMax-H3.
2. **Ring attention limited to ≤ 10,240 rows per core** (`_RING_MAX_LOCAL_ROWS`). The NKI
   const-max ring kernel returns all-non-finite output in the DiT at 15 s (~13.6k rows/core) and is
   exact at 10 s (~9.8k); past the limit every block attends over all-gathered K/V (exact at the 15
   s shape). **Not a size bug**: standalone on the production 64-rank CP rings
   (`tools/ring_sweep.py`), the kernel is exact at 13,632 rows/rank with random data, with block
   44's real QK-norm gains (bound 95 nats, the highest of any ring block) and with pad keys; it
   clamps its softmax sum, so underflow cannot make NaN. The failure needs the DiT graph or real
   activations; an in-model probe (`PIKA_RING_PROBE=1`, ring vs gathered per block) does not fit
   HBM on all 47 ring blocks and the 3-block one did not finish before the box was lost. Worth
   ~7% of the denoise (10 s: 2.64 vs 2.85 s/step ring vs gathered). nkilib's online-softmax
   `ring_attention_spmd_fwd` is exact at 13,632 rows (105 vs 91-101 ms for the const-max kernel)
   but has no pad-key masking, which the DiT needs.
3. **DiT weights parked on the host during a long request's decode** (`_park_transformer`, above
   80k generated rows). A 15 s DiT NEFF keeps ~8 GB of DMA spill rings resident per HBM, which
   leaves the VAE decode ~0.2 GB; the host copy is made once, so each 15 s request pays one
   ~8 GB/core host-to-device copy (~1 s) and, once per process, a DiT graph recompile.
4. **ref2va with image references: residency schedule** (`park_text_encoder_above_rows`, 85k
   rows, ref2va only; **not yet run end to end**). With two 2048-px image references (111k rows)
   the DiT NEFF failed to load beside the encodes' NEFFs (one holds a 4.6 GB scratchpad), 44 MB
   short with the VAE already parked. First fix, measured: `unload_neffs` (torch-neuronx's exported
   `ModelHandleCache::Clear()` through ctypes) fits it and the output is right (frames follow the
   reference dancer with the image-reference character and shop, `results/r2v_img_grid.jpg`;
   soundtrack envelope corr 0.990; both requests bit-identical), but every NEFF then reloads each
   request: 481 s of text encode and a 1,879 s DiT first step, 2,445 s per request
   (`results/pika_ref2va_images_5s.json`). Replacement in the patch: no unload; above the
   threshold the text encoder's weights wait on the host (`SharedHostCopy`, one per rank) during
   the DiT, and from then on the VAE's during the next text encode. `unload_neffs` stays
   available (`unload_neffs_above_rows`, None by default).

## Request time, 5 s t2va (warm, 2026-11-21)

| | wall | in the pipeline | outside it |
|---|---|---|---|
| BF16, `fast`, frames to the client (the table above) | 7.69-7.72 s | 6.62-6.68 s | save + frame transfer ~1.0 s |
| FP8 v2, `fast`, frames to the client | 7.92 s | 6.70 s | save 0.81 s |
| FP8 v2, `superfast`, frames to the client | 7.43-7.61 s | 6.42-6.58 s | save 0.61-0.62 s |
| FP8 v2, `superfast`, server-style, SGLang saves | 7.03 s | | save ~0.6 s after the pipeline |
| **FP8 v2, `superfast`, server-style, MP4 saved in the stage** | **6.95-6.96 s** | | save 0.31 s, in the stage |

- **x264 `superfast`** is the Pika default (`NeuronPikaH3FlexSamplingParams.x264_preset`):
  0.17-0.20 s less per request; re-encode PSNR vs the decoded frames 39.6 vs 40.1 dB, file +17%.
- **MP4 saved by the Neuron stage** (`video_save.save_mp4`, for the requests SGLang itself would
  stream to a file; `PIKA_STAGE_SAVE=0` turns it off): 6 raw-H.264 x264 segments encoded in
  parallel without B-frames, muxed with PyAV at exact frame timestamps (ffmpeg's concat demuxer
  leaves a 23.995 fps average that SGLang's MiniMax-H3 output check rejects), AAC stream-copy
  mux. 0.24 s on an idle host vs SGLang's 0.49 s; PSNR vs source 39.7 vs 39.6 dB; file +24%.
  Files pass SGLang's output check (124 frames, 5.1667 s, 32 kHz AAC).
- **VAE decode** (1.12-1.18 s; `PIKA_VAE_TIMING=1` logs its phases): tile execution 784-812 ms,
  finish graph 151, gather to rank 0's host 135, stitches 45. 196 tiles (7 chunks x 4 rows x 7
  columns of 256 px, min overlap 64) go out as 49 (chunk, column) runs of 4 tiles over 64 ranks,
  so the critical path is 4 tile decodes of ~198 ms. One tile (`tools/vae_tile_prof.py`, profile
  `results/prof_vae_tile_summary.json`): 189 ms on the device, 9.66 TFLOP, MFU 32%, PE active
  80%, 55% of the time power-throttled to half rate, 30.6 GB of SBUF spill. Encoding while
  the VAE decodes (SGLang's CUDA path) can overlap only the last ~135 ms: not built.
  Untried levers: <= 192 tiles (32 px min overlap for 6 columns) with one tile per rank
  (critical path 3 tiles, ~-200 ms, needs a row-seam all-gather); FP8 ViT linears (~-0.3 s, pixel
  quality risk).
- **AdaLN-quantized FFN input** (`PIKA_FP8_PREQUANT=1`: norm2's AdaLN kernel writes per-row E4M3
  + scale bytes, `adaln_quant` `int8_out`; `fp8_linear_v2(prequantized=True)` only loads them):
  correct (downstream bit-identical), but net slower, 2.204 vs 2.150 ms for AdaLN + FFN at 4,736
  rows (the AdaLN pays 0.12 ms, the FFN saves 0.055: its own quantize overlaps its matmuls).
  Off by default.

## What the port does

`models/minimax_h3/pika_h3_flex.py` holds `NeuronPikaH3FlexModel(NeuronMiniMaxH3Model)`. It
follows diffusers' `PikaH3FlexModularPipeline` (reference copy in `../reference_pipeline/`):

- **Adapter**: `fl2va/adapter.safetensors` (PEFT, rank = alpha = 128, FP32) is merged at load
  into each rank's TP shards, in place: fused Q/K/V, o-proj, the FFN's value/gate halves and down
  proj, across all 50 DiT and 2 token-refiner blocks. Each rank reads only the adapter slices it
  needs, computes `B @ A` in FP32 and stores the result in BF16. The DiT graphs are unchanged, so
  the merge costs nothing per step.
- **Schedule**: knots `1000/750/500/250/100/40/0`, each pushed through its scheduler's shift
  (video 12, audio 3) in float64, as in diffusers main's `shift_provided_sigmas`.
  `num_inference_steps` defaults to 6; 3 → `[1000,500,100,0]` and 2 → `[1000,250,0]`
  subsample the trained knots (opt-in).
- **Update**: re-noising (`stochastic_sampling`): `x0 = x + σ·v`, then
  `x' = (1-σ')·x0 + σ'·ε`, in FP32, as one compiled graph (`renoise_update`). Fresh noise is
  drawn from the request's CPU generator in the reference's order (each step's video rows, then
  its audio rows), all before the loop, so the host still queues steps without waiting on them.
- **Keyframe conditioning** (`bf16_conditioning_v1`): normalized keyframe latents are rounded
  to BF16, and noised to t = 0.999 with `1 - t` in double precision.
- Everything else (packed layout, Qwen3-VL text + vision conditioning, VAE encode/decode, audio
  decode, ring attention) is the SGLang-Neuron MiniMax-H3 code, unchanged.

Pipeline glue (`minimax_h3_pipeline.py`): `NeuronPikaH3FlexPipeline` is registered under
SGLang's `PikaH3FlexPipeline` name (Hub ID `Pika-Labs/Pika-H3-Flex`), plus an alias under the
modular index class `PikaH3FlexModularPipeline`. It has its own sampling params (6 steps by
default, {2, 3, 6} allowed, shifts fixed at 12/3). The env-profile lookup in `platform.py` maps
the Pika class to the MiniMax-H3 profile.

## Files

| Path | |
|---|---|
| `plugin/sglang-neuron-pika-h3-flex.patch` | The change against the v0.1.0 image's plugin (also applies to GitHub main `4e24326`, whose MiniMax-H3 code is identical). Adds `pika_h3_flex.py`, `pika_h3_flex_ref2va.py`, `video_save.py`, `tools/pika_h3_flex_tree.py`, `tests/test_pika_h3_flex.py`, `tests/test_fp8_linear.py`; changes `encoders.py` (video blocks, CP pipeline), `minimax_h3_transformer.py` (ring limit, FP8 FFN, debug probe), `quantization/fp8_linear.py` (v2 kernel), `quantization/adaln_kernels.py` + `kernels/flux/adaln_quant.py` (ROW-quant output), the distributed VAE (phase timers), the pipeline glue (x264 preset, stage-side MP4 save). See *Validation status* |
| `Dockerfile` | The image + ffmpeg (`sglang-neuron-pika:v0.1.0`), needed for ref2va media |
| `bench_h3.py` | `DiffGenerator` benchmark (t2va/fl2va/ref2va `--ref video=file://...`, per-stage metrics as JSON) |
| `tools/check_sinc_resample.py` | The soundtrack resampler vs torchaudio (bit-exact) |
| `tools/video_compare.py`, `tools/psnr.py`, `tools/audio_corr.py` | Video PSNR/SSIM between outputs, frames vs a keyframe, soundtrack 50 ms envelope correlation |
| `tools/frames.py`, `tools/grid.py` | Dump frames as PNG, build the `results/*_grid.jpg` thumbnails |
| `tools/memmon.sh`, `tools/prof_fp8.py` | Host memory per worker; compile one FP8 kernel call for `neuron-profile` |
| `tools/prof_ffn.py`, `tools/fp8_v2_check.py`, `tools/fp8_pq_check.py` | One DiT FFN compiled as one graph per variant (for `neuron-explorer`); `fp8_linear_v2` vs v1 and host references; AdaLN-ROW -> prequantized FFN |
| `tools/nkilib_fp8_mlp.py` | nkilib's fused MLP, BF16 vs `QuantizationType.ROW` (the FP8 one does not run on trn2 with a BF16 input) |
| `tools/ring_sweep.py` | The ring-attention kernel on the production 64-rank CP rings vs an fp32 reference (`RING_IMPL=plugin|nkilib`, `GAIN_BLOCK`, `NUM_PAD`) |
| `tools/vae_tile_prof.py` | One VAE decode tile compiled alone, for `neuron-explorer` |
| `run_container.sh` | Run the SGLang-Neuron image with devices, models, cache and (optionally) the patched plugin mounted |
| `results/` | Benchmark JSON and frame grids |

## Run it

```bash
# Box: trn2.48xlarge, Ubuntu 26.04 "torch-neuronx 2.14.0" DLAMI (PyTorch Native, no torch_xla).
# deploy/boxsg.sh run '...'
BASE=public.ecr.aws/neuron/pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04
docker pull $BASE && docker build -t sglang-neuron-pika:v0.1.0 .   # + ffmpeg (Dockerfile)
IMAGE=sglang-neuron-pika:v0.1.0; export IMAGE                       # run_container.sh reads IMAGE

# Weights: MiniMax-H3 (t2va/fl2va components, ~135 GB) + Pika-H3-Flex (adapter + configs)
B=s3://pika-h3-transfer-933591302813-apse4; export AWS_REGION=ap-southeast-4
s5cmd --numworkers 64 sync "$B/MiniMax-H3/*" /data/models/MiniMax-H3/
s5cmd --numworkers 64 sync "$B/Pika-H3-Flex/*" /data/models/Pika-H3-Flex/
# ref2va also needs transformer_ref/ (66 GB) and ref2va/: in the models bucket
s5cmd --numworkers 64 sync "s3://dstair-neuron-models-ap-southeast-4/MiniMax-H3/transformer_ref/*" /data/models/MiniMax-H3/transformer_ref/
s5cmd --numworkers 64 sync "s3://dstair-neuron-models-ap-southeast-4/Pika-H3-Flex/*" /data/models/Pika-H3-Flex/

# Patched plugin: the image's own /opt/sglang-neuron/sglang_neuron + the patch (what was tested;
# mounting GitHub main's tree instead would also swap non-MiniMax files, e.g. compile_cache.py)
mkdir -p /data/sglang-neuron && C=$(docker create $IMAGE)
docker cp $C:/opt/sglang-neuron/sglang_neuron /data/sglang-neuron/ && docker rm $C
git -C /data/sglang-neuron init -q && git -C /data/sglang-neuron apply /path/to/plugin/sglang-neuron-pika-h3-flex.patch
# The patch edits encoders.py, which the compile-cache guard hashes (it touches no NKI kernel):
# stamp an existing cache with the patched tree's digest, or start from an empty one.
docker run --rm -v /data/sglang-neuron:/src -v /data/cache:/cache -w /src -e PYTHONPATH=/src \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 --entrypoint python3 $IMAGE -m sglang_neuron.backend.compile_cache stamp /cache/neff /cache/hlo

# The Pika checkpoint tree (relative symlinks + model_index.json)
python3 /data/sglang-neuron/tools/pika_h3_flex_tree.py --minimax-h3 /data/models/MiniMax-H3 \
  --pika /data/models/Pika-H3-Flex --out /data/models/Pika-H3-Flex-Neuron
python3 /data/sglang-neuron/tools/pika_h3_flex_tree.py --partition ref2va --minimax-h3 /data/models/MiniMax-H3 \
  --pika /data/models/Pika-H3-Flex --out /data/models/Pika-H3-Flex-Ref2VA-Neuron

# Benchmark (offline DiffGenerator)
PLUGIN_SRC=/data/sglang-neuron ./run_container.sh pika -- \
  python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --runs 5:6,5:6,5:3,5:2
PLUGIN_SRC=/data/sglang-neuron ./run_container.sh pika -- \
  python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --task fl2va \
  --keyframe file:///bench/first.png --last-keyframe file:///bench/last.png --runs 5:6,5:6
PLUGIN_SRC=/data/sglang-neuron ./run_container.sh pika -- \
  python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Ref2VA-Neuron --task ref2va \
  --ref video=file:///bench/refs/motion.mp4 --runs 5:6,5:6 --prompt "... the motion of @Video1 ..."

# Server: same as the MiniMax-H3 recipe with the Pika tree as --model-path
PLUGIN_SRC=/data/sglang-neuron ./run_container.sh pika -- sglang serve --model-type diffusion \
  --model-path /models/Pika-H3-Flex-Neuron --num-gpus 64 --tp-size 8 --warmup-mode request \
  --host 0.0.0.0 --port 30000
```

Unit tests (CPU math, real SGLang shard loaders; need one Neuron device for the imports):

```bash
docker run --rm --device /dev/neuron0 -e NEURON_RT_VISIBLE_CORES=0 -v /data/sglang-neuron:/src -w /src \
  --entrypoint bash $IMAGE -c "pip install -q pytest; PYTHONPATH=/src python3 -m pytest -q tests/test_pika_h3_flex.py"
# 19 passed, 1 skipped (torchaudio): LoRA merge == W + B@A on every TP rank; schedule/renoise ==
# diffusers main; frozen reference-audio rows; video-block split; pipeline stage ranges
```

## ref2va

`models/minimax_h3/pika_h3_flex_ref2va.py`, `NeuronPikaH3FlexRef2VAModel`: the ref2va partition
(`transformer_ref/` + `ref2va/adapter.safetensors`, a separate engine and checkpoint tree:
`tools/pika_h3_flex_tree.py --partition ref2va`). It follows Pika's ref2va blocks, reusing
diffusers' MiniMax-H3 ref2va host functions (checked identical to Pika's copies): references
normalized onto 24 fps / the tier canvas / 32 kHz (torchaudio's sinc resampler reimplemented,
bit-exact, `tools/check_sinc_resample.py`); the Qwen3-VL presentation with `<Video k>:` and 2 fps
timestamped vision blocks (video support added to the Neuron text encoder); videos encoded by the
VAE clip by clip, soundtracks by the audio VAE's encoder on rank 0's host; visual references held
at t = 0.999 and reference audio clean at t = 1 (a fourth timestep row), only the target rows
stepped. Requests are SGLang's: `task: ref2va`, `conditions: [{type: video|video_audio|image|audio,
role: reference, uri}]`. The image adds ffmpeg (`Dockerfile`): SGLang probes reference media
with ffprobe.

## FP8 W8A8 FFN, with optional ConvRot rotation

`quantization/fp8_linear.py` ports the vLLM-Omni study's Trainium2 FP8 kernel (legacy E4M3,
per-row dynamic activation scales, per-output-channel weight scales, `double_row` matmul) and
**fuses ConvRot's rotation into it**: each activation row tile is transposed, multiplied by the
256x256 regular Hadamard on the PE (two accumulating matmuls per group), then quantized; weights
are rotated at load (`W' = H^T W`). On in the DiT's 50 FFNs with
`--pipeline-config '{"transformer_overrides": {"fp8_ffn": true, "fp8_rotation": true}}'`
(`fp8_skip_blocks` keeps chosen blocks BF16); packed after the Pika adapter merge.

**Speed, measured on the device** (`neuron-explorer` captures of single-core NEFFs,
`tools/prof_fp8.py` and `tools/prof_ffn.py`, summaries in `results/prof_*_summary.json`). One
TP8 rank's DiT FFN at a 5 s request's 4736 rows, each variant compiled as one graph, the way it
runs inside the DiT:

| | device time | Tensor engine active | wall (host-fenced) |
|---|---|---|---|
| BF16, fused nkilib MLP (the DiT's default) | 2.222 ms | 95% | 2.49 ms |
| FP8 v1: pad, up+gate kernel, silu·mul, down kernel, crop | 2.067 ms | 63% | 2.31 ms |
| **FP8 v2** (`fp8_linear_v2`, below) | **1.208 ms (1.84x)** | 92% | **1.46 ms** |

The up+gate projection alone was already 1.4x BF16 on the device (0.985 vs 1.379 ms, 185 vs 132
TFLOPS-equivalent): in steady state the FP8 `double_row` matmul issues every 216 ns, BF16's
cadence, with twice the contraction each. **The earlier "FP8 = BF16 speed" reading was a
measurement artifact**: eager host timings, in which the FP8 path is several NEFF launches and
the BF16 one is one. In the FFN graph, v1 lost most of the gain to the wrapper: the row pad
(320 us, overlapped), the separate silu·mul (155 us), the output crop (157 us), and per-block PE
stalls while the next block was quantized.

`fp8_linear_v2` (same numerics as v1 for a plain projection: bit-identical at 4736 and 13632 rows,
`tools/fp8_v2_check.py`):
- **Any row count**: each LNC core takes a static run of 128-row tiles (core 0 the odd one), in
  blocks of 4 with a short last block and a partial last tile. No pad, no crop.
- **Two activation slots**: block b+1 is quantized (DMA, Vector) while block b's matmuls run, and
  transposed right after them. `affine_range` over the blocks alone changed nothing (WAR on the
  single activation buffer).
- **Fused SwiGLU** (`swiglu=True`, weights from `pack_swiglu_weight`: each 512-column stripe is
  [up 256 | gate 256]): the up+gate kernel writes `silu(gate) * up`, in FP32 before one BF16
  rounding, so its output is half as wide and there is no elementwise pass.
- **One-op rescale** (`scalar_tensor_tensor`: PSUM x row scale x column scale).
- **Transposes**: 8 per PSUM bank, evicted in one copy on the Scalar engine (1064 Vector copies
  were 295 us of a busy Vector). **Weight loads on hardware DGE** (GpSimd's software descriptors
  were 88% of GpSimd; now 30%).
Left: ~155 us of PE idle (each kernel's first block, which nothing can overlap) and 12-25% of the
time throttled to half rate by the power limit.

End to end, Pika t2va 5 s, 6 steps, **4 seeds**, each vs the BF16 output of the same seed
(`results/fp8_ffn_quality_vs_bf16_4seeds.jsonl`, `results/fp8v2_quality_vs_bf16_and_v1_4seeds.jsonl`,
`results/fp8v2_grid.jpg`: rows BF16, FP8 v1, FP8 v2):

| | DiT step (warm) | denoise (warm) | device memory / core | video PSNR | SSIM | audio envelope corr |
|---|---|---|---|---|---|---|
| BF16 | 0.857 s | 5.33 s | 12.18 GB | — | — | — |
| FP8 FFN v1 | 0.850 s | 5.28 s | 11.10 GB | 19.3 dB | 0.791 | 0.71 |
| FP8 FFN v1 + rotation | — | 5.40 s | 11.10 GB | 19.8 dB | 0.793 | 0.78 |
| **FP8 FFN v2** | **0.803 s (-6.3%)** | **5.09-5.10 s** | **10.74 GB** | 19.6 dB | 0.793 | 0.79 |

At 5 s the FFN is ~13% of a DiT step (attention dominates), so the 1.84x FFN is worth ~6% of the
denoise; less at 15 s, where attention grows quadratically. In that run the VAE decode and the
MP4 mux were ~0.25 s slower than in the BF16 run (VAE untouched by FP8; another plugin tree and
cache copy), so the end-to-end wall time was not lower; the step times are the comparison.
v2 and v1 differ in the SwiGLU's rounding only, and differ from each other (19.7-21.3 dB) about
as much as either differs from BF16: H3's 6-step sampling amplifies any rounding into a
different sample.

Every output is clean: the same scene and composition, with details differing as a different
sample would (H3's sampling is chaotic: Pika's own 3-step output scores 17.7 dB against its
6-step one). For scale, vLLM-Omni's ConvRot page measures 12.6 dB (INT8) and 16.6 dB (ConvRot
INT8) against BF16 on 50-step H3.

**Rotation does little for FP8.** It is what makes INT8 work (per-row INT8 error 3.6% → 1.1% on
outlier channels), but FP8's error is relative to each value (~3.6% for E4M3's 3-bit mantissa,
whatever the magnitude), so spreading outliers does not change it
(`tests/test_fp8_linear.py::test_rotation_helps_int8_not_fp8`). Measured with v1: +0.5 dB mean
PSNR over 4 seeds (better on 3, worse on 1), for 2% more denoise time. trn2's PE has no INT8
matmul (`nki.isa` accepts FP8/BF16/FP16/TF32/FP32), so ConvRot's INT8 path is not available.
v2 keeps the rotation option (`fp8_rotation`), not measured end to end.

## Validation status of the patch

The patch is the scratch plugin repo at `51a67be` (base: the image's plugin). The box was lost
(2026-11-21) before a final validation run of the patch as one tree. What ran with what:

| Code path | Last run on the device |
|---|---|
| Pika t2va 5 s, FP8 FFN v2, `superfast`, stage-side MP4 save | **with the patch's code** (`51a67be`), 5 requests, files pass SGLang's output check |
| `fp8_linear_v2` + the DiT's FP8 FFN wiring | 4 seeds end to end (`0dffc60` tree), `tools/fp8_v2_check.py` ALL PASS |
| AdaLN ROW quant (`PIKA_FP8_PREQUANT=1`) | device check only (`tools/fp8_pq_check.py`); off by default |
| BF16 t2va, fl2va, 10 s, 15 s, base MiniMax-H3 | before the FP8 v2 / attention refactor commits; not re-run on the final tree |
| ref2va video references | before the residency change; not re-run |
| **ref2va image references, residency schedule** (`2c05e92`) | **never run** (the unload version ran: `5624d5e`) |
| `PIKA_RING_PROBE`, `PIKA_VAE_TIMING` (debug, off by default) | VAE timing ran; the ring probe never completed |

## Known gaps / next steps

1. **ref2va image references**: the residency schedule (*Memory* 4) needs its end-to-end run; the
   unload version is correct but reload-bound (2,445 s/request). Longer references are untested.
2. **Ring attention at 15 s** (*Memory* 2): root cause still open; worth ~7% of a long request's
   denoise.
3. **BF16 merge precision**: merging into BF16 weights loses 12–57% of the adapter update by norm
   (cosine 0.84–0.999 to the exact update, measured per module on blocks 0/25/49). That error is
   ~0.1% of the weight, the same size as BF16 rounding of the base weights. SGLang's CUDA Pika
   path defaults to unmerged LoRA for this reason. Outputs here look clean (see `results/`).
   An unmerged path would cost ~+10% DiT FLOPs and would lose the fused MLP kernel for `ff.net.2`.
4. Pika's `tokenizer/` and `processor/` are a transformers-5 repackaging ("behavior unchanged")
   that the image's transformers does not read. The tree links MiniMax-H3's instead.
