# Resume: Pika-H3-Flex on SGLang-Neuron (state at 2026-11-23)

Read `sglang/README.md` first: results, design, how to run, and *Validation status of the patch*.
This file is the handoff state.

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
