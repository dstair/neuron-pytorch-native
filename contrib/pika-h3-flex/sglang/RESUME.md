# Resume: Pika-H3-Flex on SGLang-Neuron (state at 2026-11-23)

Read `sglang/README.md` first: results, design, how to run, and *Validation status of the patch*.
This file is the handoff state.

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
