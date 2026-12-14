# Resume: Pika-H3-Flex on SGLang-Neuron (state at 2026-12-14)

Read `sglang/README.md` first: results, design, how to run, and *Validation status of the patch*.
This file is the handoff state.

## Energy floor (2026-12-11): BENCHMARKS.md "Energy floor"
- Sustained kernel rates on both boxes (`tools/sustained_chip.sh KIND 360`): a 3xl chip sustains
  1.30-1.34x a 48xl chip on every kernel (both at ~100% of their power cap) -> the 3xl's cost edge is
  hardware; the model runs at the floor of its kernels (attention 76% of it).
- Bytes-moved levers measured flat under the cap: FP8 weight-reuse (8x256 tiles; also numerically
  broken past one row block per core, diff kept at `~/dev/pika-h3-box-backup/fp8_linear_ntile256_REFUTED.diff`)
  and pad-once (`d92b2a0`, -21% pre/post HBM, kept on: a legal reordering by per-block dumps, `b1b3d8d`
  `PIKA_DUMP_DIT_BLOCKS` + `tools/dump_cmp.py`).
- **FP8 PV attention built** (scratch `2450577`, `PIKA_ATTN_FP8PV=1`, default off): +17.5% sustained
  attention on a 48xl chip (55.1 vs 46.9 TF/s/core), 0.76x cold, 3.6-4.5% rel. L2 per call
  (BENCHMARKS.md "The real FP8 PV kernel"). Not on the KV-chunked partial path (3xl ref2va). Model
  A/B done on the 48xl: `/data/bench/ab_fp8pv.sh` and `_swap.sh`, with the fresh cache root
  `/data/cache_fp8pv` because the new plugin tree changes the cache's KERNEL_SOURCES stamp (the
  shape driver now takes `CACHE_ROOT`). TP8 under sustained load is **43.0 s flat vs 50.4-53.4 s BF16
  (-16%, ~86 vs 103 chip-s a request)**; 4 seeds vs BF16: 16.37 dB / SSIM 0.733 (the user accepts a
  marginal loss for cost). 3xl sustained run done (below): there it ties BF16 once the VAE levers are on.
- **Levers 2/3/5 (2026-12-12), BENCHMARKS.md "VAE decode", "FP8 QK^T", "trn2.3xl sustained A/B", "Sparse":**
  - Lever 2 WIN: `PIKA_VAE_FP8=1` (`4a37c87`, 40.3 dB vs BF16 VAE) + `PIKA_VAE_TILE_OVERLAP=32` (`1a1fa3b`,
    39.4 dB, 196 -> 168 tiles). 3xl decode 10.2 -> 7.0 s. **Best 3xl = BF16 attention + both VAE flags:
    73.7 s sustained plateau (`ab5_bfv`) vs 79.2 BF16 (-7%)**; FP8 PV + VAE 73.55 flat (`ab4_pvv`), the
    same cost for -1.6 dB, so BF16 attention is the recommendation (drift re-check 73.57). 48xl 8xTP8 K=16: FP8 PV + VAE 86.0
    chip-s (`box_pvvae`) vs FP8 PV alone 92.3; BF16 attn + VAE 101.1 (`box_bfvae`): on the 48xl keep FP8 PV.
  - Lever 3 REFUTED at model level: `PIKA_ATTN_FP8QK=1` (scratch `20aedf3`, unscaled E4M3 Q/K, in-kernel
    64-partition dma_transposes): kernel +22.5% sustained (63 flat vs 51.6), 7-8% rel per call, but the
    whole-box model is +9% WORSE (49.9 vs 45.0 s; attention 7.2 vs 5.0 s a block): a clock/power brake.
    3xl: QK+PV+VAE 76.6 vs PV+VAE 73.55. Quality 16.6 dB vs BF16 ref.
  - Lever 5 REFUTED by emulation on real DiT dumps (`tools/window_attn_emu.py`, `block_sparse_emu.py`):
    spatial windows lose 30-100% of the mass; oracle 50% block-sparse is still 5-9% error per call.
  - Cache roots: `/data/cache_fp8qk` on both boxes (plugin tree = `20aedf3`). Scripts: `deploy/ab4_3xl.sh`,
    `ab5_3xl.sh`, `box_vae.sh`, `box_bfvae.sh`, `ab_fp8qk.sh`, `box_kern.sh`, `box_bt.sh`.
- 3xl box now i-073d3a4de7211a657 (ap-southeast-4, EICE; `/data` -> `/mnt/nvme/pika`, fresh cache;
  docker/containerd moved to NVMe). A cold TP4 model load there swapped (4 ranks x 34 GB RSS on 124 GB)
  and was stopped. Sustained 3xl runs now done (BENCHMARKS.md "trn2.3xl sustained A/B"); a load there
  still takes 45-80 min with 25-30 GB swapped (do not kill it as stalled before 80 min).

## trn2.48xlarge replica shapes (2026-12-10), box i-0f4478051d3f177d2, ap-south-2
- Capacity block cr-06eb7cfe0e10694a2 ends **2026-12-12T11:30Z**. Access: `~/dev/trainium-model-dev/scripts/trn2-box.sh
  ssh -r ap-south-2 -i i-0f4478051d3f177d2` (works from Claude Code with AWS_PROFILE=kiro). Never stop it.
- On the box: `/data` RAID0 (6.9 TB); weights from Hugging Face (`/data/models/{MiniMax-H3,Pika-H3-Flex}`,
  tree `Pika-H3-Flex-Neuron`; the instance role cannot read the ap-southeast-4 bucket); image
  `sglang-neuron-pika:v0.1.0`; plugin `/data/sglang-neuron` = patch at scratch `a72e68b`; warm cache
  `/data/cache` for TP4, TP8 (1 and 7 heads a call), TP8xCP2, TP4xCP2 at 5 s.
- Driver: `deploy/shapes_48xl.sh TAG TP CP N K` (CORE_BASE, PC from `deploy/pcs_48xl.sh`), summary
  `tools/shapes_summary.py`, power `tools/powmon.sh`. Bootstrap: `deploy/bootstrap_48xl_sg.sh`.
- Result (BENCHMARKS.md): best = **8 x TP8 (2 chips each), 90.2 chip-s/request over 3 requests, ~107
  sustained**; 16 x TP4 98.4, TP8xCP2 ~94, TP4xCP2 89-98. None beats the 3xl's 76-80, but that is a
  3-request number and the **per-chip power throttle** (one replica alone slows 42 -> 52.5 s in ~4 min)
  will hit a 3xl too: the fair comparison needs a sustained (K >= 8) run on a 3xl.
- Code fixes this session (scratch repo): `52bb4cd` fp8_attn out-proj K padded to 256s (TP8),
  `a72e68b` text_encoder_fp8 skips the CP stages' Identity layers.
- (Block ended 2026-12-12T11:30Z; the box is gone.) Left: energy-per-request levers now matter more than FLOPs (block_pre/post
  spill traffic, ~25 ms a block at TP4; the slow rank); FP8 text encoder at TP8 (pad the MLP width).

## trn2.3xlarge bring-up (2026-11-23, in progress)
- **Box**: `i-02661eae21b4e32cb` (ap-southeast-4, aim334-dev stack, capacity block ends
  2026-11-25 11:30Z). Its "lost network" was Epoxy's account-wide VPC Block Public Access
  (block-ingress, 2026-11-21 00:45Z; it also killed the 48xl): egress now goes through a NAT
  gateway + S3 gateway endpoint (tag `pika3xl-nat`, ids in `~/dev/pika-h3-box-backup/pika3xl-nat-ids.txt`),
  SSH through the EC2 Instance Connect Endpoint: `deploy/box3xl.sh`. Data on `/data` ->
  `/mnt/nvme/pika` (weights, `sglang-neuron` tree, cache, logs); `/dev/shm` remounted at 100 GB.
- **Scratch repo**: `~/dev/sgl-pika` branch `trn2-3xl` (bundle `~/dev/pika-h3-box-backup/sgl-pika-3xl.bundle`);
  the patch here is regenerated from it.
- **Done** (each with CPU tests, 30 pass): AdaLN table (`adaln_table`, 13 timesteps, 0.12 GB a rank,
  the 26 GB of projections never reach the device); FP8 attention (`fp8_attn`); FP8 text-encoder
  MLPs (`text_encoder_fp8`); per-component placement at load; `residency` config; parking moves
  buffers too (the packed FP8 weights); `compile_per_block` (prologue / one shared block graph /
  epilogue); `fp8_linear_v2` row chunks; an NKI `get_config` memo + module-global launcher (every
  call site used to re-trace: ~1000 traces a DiT); per-slot VAE merge graphs.
- **What the 3xl forced** (feas1..5, `deploy/feas*_3xl.sh`): the whole-DiT NEFF compile needs
  >110 GB host RAM (OOM-killed walrus_driver) -> per-block compile (27 GB peak); the block NEFF
  holds 7.4 GB of HBM (spill rings 4.9 + scratchpad 2.5) -> the DiT runs alone (text encoder and
  VAE parked on the host); the VAE's all-slot stitch graph needs 27-37 GB HBM at 4 ranks -> per slot.
- **Feasibility PASSED** (`deploy/feas5_3xl.sh`, 5 s t2va 768x1344x124 + audio, 6 steps, seed 42):
  valid MP4 (124 frames, 5.18 s audio), frames coherent and on-prompt
  (`s3://dstair-neuron-models-ap-southeast-4/pika-h3-flex-videos/trn2-3xl/`). **Warm 82.0 s a
  request**: text encode 4.7 s (incl. weight swaps), denoise 65.8 s (~11 s a step), VAE decode
  10.3 s, audio 0.85 s; the old vLLM-Omni TP4 3xl port took 246 s. Cold first request 1649 s
  (one-time traces ~15 min a process + compiles); load 484 s. Warm compile cache:
  `s3://dstair-neuron-models-ap-southeast-4/Pika-H3-Flex-trn2-3xl-fp8/cache/cache_3xl_feas5.tgz`.
- **2026-11-24 (day 2)**, all in README's trn2.3xlarge section:
  - Quality (`deploy/quality_3xl.sh`, 4 seeds vs BF16): all-FP8 18.9 dB / SSIM 0.78 (unrelated
    sample 13.1 dB); FP8 text encoder and ConvRot rotation: no measurable effect. The qattnbf16
    A/B (BF16 attention + FP8 FFN) never ran: its block NEFF failed to stage (NRT_RESOURCE).
  - Startup: NKI `get_config` results stored on disk (`neuron_api._NkiConfigStore`): a fresh
    process's first request 1649 -> ~500 s. Load is ~490 s.
  - Profile (`deploy/prof_block_3xl.sh`): compute-bound block, MFU 77%, attention 68%, throttled.
  - Best config `deploy/feas8_3xl.sh`: warm 76-80 s (DiT resident through the decode, lazy VAE,
    `attention_heads_per_call: 2`). 10 s t2va warm 251.5 s; fl2va warm 91.0 s; ref2va (video
    ref): the VAE encoder NEFF does not stage beside the DiT -> `park_transformer_during_encode`.
  - Ideas measured and dropped: VAE tile batching (OOM at batch 2), all components resident (OOM),
    attention tp_out (same speed). Left: an FP8 linear that takes the d-major attention output
    (saves its transpose, ~2.4 s a request). FP8 kernel check at TP4 shapes: all pass
  - **FP8 QK/PV attention: REFUTED 2026-11-24** (`tools/attn_ceiling.sh 37735 2 bf16 skip dr_fake`,
    fork from `tools/make_attn_fork.py`): halving the PV matmuls takes the 2-head 37,735-row call from
    16.38 to 15.80 ms (−3.5%, ≈1.2 s a request); QKᵀ at d=128 cannot gain from `double_row`. The
    attention is balanced across Tensor/Scalar(exp)/Vector(row-max eviction), so the next attention
    lever has to cut Scalar *and* Vector per-score work, not PE. Ledger: skills nki-perf-patterns refuted-levers.
  (`tools/fp8_3xl_check.py`; vs BF16 rel. error 3.6-6.5%, the E4M3 norm).
- **2026-11-25: where a warm DiT block's ~207 ms goes** (`PIKA_BLOCK_TIMING=1`, synced per phase, no
  cost to the total; `deploy/blkt_3xl.sh`): attention (7 x 2-head calls) 130 ms, block_post 40 ms,
  block_pre 28 ms, head slices + cat ~1 ms. The attention calls run 113.9 ms standalone with the
  model's exact inputs (`tools/attn_wrap_bench.py`): the in-model +13% is chip power throttling (all 4
  cores hot; step times drift 10.1 -> 10.8 s within a request), not software. One rank's attention is
  consistently ~0.25 s/forward slower and the others wait for it at block_post's collective.
  - block_pre / block_post profiled (NEFFs found by I/O shape with `tools/neff_id.py`: pre `c8a4b9f7`,
    post `79c34450` before this change): 25.1 / 40.1 ms, **DMA-bound** (queues ~98% active, PE ~53%),
    half the HBM traffic is compiler spills of the torch-level elementwise ops (q/k norm, RoPE,
    head-major transposes, AdaLN, residual).
  - FP8 linears at TP4 shapes (`tools/lin_bench_3xl.py`): 39.7 ms a block, 150-200 TF/s; compiler
    BF16 is 4.3x slower (170 ms), so no projection goes back to BF16.
  - **`fp8_linear_v2` runtime row loop (`PIKA_FP8_SUPER_TILES`, default 18, scratch `bbee832`)**: the
    PIKA_FP8_MAX_ROWS chunks' pad/split/cat cost 8 ms of the 39.7 (`tools/chunk_bench.py`); one call
    with a `sequential_range` over 18-tile runs: 32.1 ms, max|diff| 0 (`tools/super_bench.py`). In the
    model (`deploy/sup18_3xl.sh`): MP4 byte-identical (md5 2b1d554b...), block_pre -2.4 ms/block, but
    the request only ~-0.5 s (75.6 / 79.0 s): the rank imbalance hides block_post's saving.
  - Left, ranked: the slow rank (~1.5 s a request if levelled: find which TP rank and why); fusing
    q/k-norm + RoPE + head-major layout into the QKV kernel's epilogue and the other elementwise ops
    (~25 ms a block of spill-heavy compiler code); VAE decode (10.3 s).

## No box
The trn2.48xlarge (`i-0f2fead61957b77b3`, ap-south-2, capacity block `cr-0d7fb090183ae9198`, CFN
stack `pika-h3-trn2-48xl-v2`) lost its network at ~00:45 UTC 2026-11-21 (instance running, status
checks ok, SSH and SSM timing out; the SSM agent could not reach its endpoint) and is now gone.
Everything on its `/data` is lost except the backups below. Box recipe (image, weights, trees,
cache stamping, `run_container.sh`): README *Run it*. `deploy/boxsg.sh` holds the old box's IP.

## Code
- **`plugin/sglang-neuron-pika-h3-flex.patch` is the source of truth**: the scratch plugin repo at
  `51a67be` (base `2e1961f` = the v0.1.0 image's `/opt/sglang-neuron/sglang_neuron` committed as
  is). Verified 2026-11-23: it applies cleanly to that base and every touched file compiles.
  Rebuild a tree: README *Run it* (copy the image plugin, `git init`, `git apply` the patch).
- The scratch repo itself (`/tmp/sgl-pika` on the workstation) is gone; a rebuilt copy with full
  history is `~/dev/pika-h3-box-backup/sgl-pika-final-51a67be.bundle` (`git clone` it). The
  2026-11-20 20:54 bundle there and on S3 stops at `8233318`.
- Debug/opt-in env flags in the patch, all off by default: `PIKA_RING_PROBE=1`
  (+ `PIKA_RING_PROBE_BLOCKS=0,36,44`), `PIKA_RING_MAX_LOCAL_ROWS` (override 10240),
  `PIKA_VAE_TIMING=1`, `PIKA_FP8_PREQUANT=1`. On by default, with off switches:
  `PIKA_STAGE_SAVE=0`, `PIKA_MP4_SEGMENTS` (6).

## Backups
- `s3://dstair-neuron-models-ap-southeast-4/pika-h3-flex-videos/box_backup/backup_20261120T2054.tgz`
  (box scripts, experimental plugin trees, logs, profile summaries up to 20:54 UTC 2026-11-20) and
  `.../sgl-pika-scratch-20261120T2054.bundle`; local copies in `~/dev/pika-h3-box-backup/`.
- Later results exist only in this repo (`results/*`, README tables): FP8 v2 4-seed study,
  prof_* summaries, VAE tile profile, and the timing numbers of the e2e5 / ss5 runs (README
  *Request time*). The ss5/e2e5/sv2 MP4s and the raw `.ntff` profiles were on the box only.

## Weights
- `s3://dstair-neuron-models-ap-southeast-4/MiniMax-H3/` (incl. `transformer_ref/`, verified
  sha256), `.../Pika-H3-Flex/` (incl. `ref2va/`). Older mirror: `s3://pika-h3-transfer-933591302813-apse4`.
- Component sizes on disk: DiT `transformer/` 66.3 GB (BF16), `text_encoder/` 66.7 GB
  (Qwen3-VL-32B, 64 layers; the pipeline uses layers 0-49, ~52 GB), `vae/` 10.4 GB (FP32 encoder
  + decoder; 5.2 GB a rank as loaded), `audio_vae/` 0.6 GB; `transformer_ref/` 66.3 GB.
- Sample videos: `s3://dstair-neuron-models-ap-southeast-4/pika-h3-flex-videos/` (one per
  workload, incl. `pika_ref2va_images_recordshop_5s.mp4`).

## Measured (trn2.48xlarge, TP8 x CP8, warm)
t2va 5 s 7.6 s (BF16, frames to client); **6.95 s** FP8 FFN v2 + x264 superfast + stage-side MP4
save, server-style; fl2va 8.3/9.3 s; 10 s 20.8 s; 15 s 45.4 s; ref2va 5 s + 5 s video ref 49 s;
ref2va 2 images + video: correct, 2,445 s/request with the NEFF unload (replacement unvalidated).
FP8 FFN v2: FFN 1.84x BF16 on device, DiT step -6.3%, -1.44 GB/core, 4-seed quality = FP8 v1.

## Open (from README *Known gaps*)
1. ref2va image references: run the residency schedule (`2c05e92`) end to end.
2. Ring attention NaNs at 15 s: kernel exact standalone at every condition tried; needs an
   in-model probe on 1-3 blocks (`PIKA_RING_PROBE_BLOCKS`), which fits HBM; ~7% of a long denoise.
3. VAE: <= 192 tiles with a per-tile rank layout (~-200 ms at 5 s), or FP8 ViT linears.
4. A regression pass of the final tree: BF16 t2va 5 s (frame stats vs `results/fp8_seed_study_sbf16.json`),
   fl2va, 10 s, 15 s, ref2va video.

## Next: two paths
**A. Another trn2.48xlarge.** Only needed to ship the 48xl configuration validated (Open 1 and
4, ~half a day with a warm cache rebuilt from scratch: the compile cache is lost, so the first
request of each shape recompiles, 5-41 min each).

**B. trn2.3xlarge** — chosen; the step-by-step plan is `PLAN-trn2-3xl.md` (it supersedes the
estimates below: the DiT's 26 GB of AdaLN projections can become a ~0.3 GB precomputed table,
which with FP8 attention/FFN/text encoder puts the weights at ~17 GB a core). (1 Trainium2: 4 logical cores at LNC2 / 8 at LNC1, ~96 GB HBM = the same
24 GB a logical core as the 48xl, 128 GiB host RAM, 12 vCPUs). A real port, not a config change:
- **Memory is the problem.** BF16 weights are ~124 GB (DiT 66 + text encoder ~52 + VAE 5 +
  audio 0.6) vs 96 GB HBM, and the host's 128 GiB can hold host copies of only about one of the
  two big models. Candidates: FP8 for every DiT linear (FFN alone saves ~11.5 GB; all linears
  ~-32 GB), FP8 text-encoder linears (~-26 GB; quality unmeasured), and phase residency (text
  encoder on the device only while it runs, the DiT parked during the VAE decode: both
  mechanisms exist in the patch). Activations at 5 s: 37.9k rows on 4 cores is ~9.5k rows a
  core, the 48xl's 10 s load per core.
- **Parallelism changes**: TP4 (or TP8 at LNC1) with no CP: the ring attention, the CP-pipelined
  text encoder and the CP-sharded AdaLN no longer apply; the VAE runs its 196 tiles on 4 ranks.
- **Latency estimate** (5 s, scaling the 48xl numbers by 16x fewer cores): ~13 s per DiT step,
  ~80 s denoise, ~10 s VAE (49 tiles a rank x 0.2 s), plus host<->device weight swaps:
  **~100-120 s per 5 s request**. Per chip that is ~100-120 chip-seconds per request, about the
  48xl's 112 (7 s x 16 chips): similar efficiency at 1/16 the granularity. 10 s ~2.5-3x that;
  15 s is unlikely to fit without more work.
- First step: a memory-feasibility spike on one 3xl: load TE and DiT at TP4 with FP8 FFN, park
  and unpark, run one 5 s t2va; then decide on FP8 TE / all-linear FP8.
