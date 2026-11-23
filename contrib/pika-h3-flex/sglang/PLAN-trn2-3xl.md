# Plan: Pika-H3-Flex on one trn2.3xlarge (handoff, written 2026-11-23)

Goal: serve Pika-H3-Flex (t2va first, then fl2va / ref2va) on a **trn2.3xlarge**, the customer's
scaling unit, accepting some accuracy loss for speed and memory, as they do on g7e (RTX Pro 6000,
96 GB: INT8 ConvRot DiT weights, BF16 LoRAs, NVFP4 text encoder). Start from the 48xl port in this
directory: `README.md` (design, results, *Validation status*), `RESUME.md` (handoff, backups,
weight sizes), `plugin/sglang-neuron-pika-h3-flex.patch` (source of truth for the code).

## 0. What differs from the 48xl, and the memory budget

| | trn2.48xlarge (done) | **trn2.3xlarge** |
|---|---|---|
| Chips / logical cores (LNC2) | 16 / 64 | 1 / 4 (8 at LNC1) |
| HBM | 24 GB a logical core | 24 GB a logical core, **~96 GB total** |
| Host RAM / vCPUs | 2 TiB / 192 | **128 GiB / 12** |
| Layout | TP8 x CP8 (ring attention, CP-pipelined text encoder) | **TP4, no CP** |

BF16 weights (from the checkpoint, `RESUME.md` *Weights*): DiT 66.3 GB = AdaLN modulation
projections **26.0 GB** (50 x `adaln_proj` 96768x2688) + attention 15.4 GB (q/k/v/out 7168x5376)
+ FFN 23.1 GB (5376 -> 2x14336 -> 5376) + small rest; text encoder (Qwen3-VL-32B, layers 0-49 of
64 used) ~52 GB; VAE 5.2 GB a rank (BF16 decoder 4.5 GB + FP32 encoder); audio VAE 0.6 GB. Total
**~124 GB: does not fit**, and the host cannot hold parked copies of everything either.

Target budget, TP4 at LNC2, per logical core (24 GB):

| | GB / core | how |
|---|---|---|
| DiT attention + FFN, FP8 | ~4.8 | `fp8_linear_v2` (exists for the FFN; extend to q/k/v/out) |
| DiT AdaLN modulation | ~0.1 | **precomputed table** (section 2.2), the 26 GB of weights never reach the device |
| Text encoder, FP8 linears | ~6.8 | new: v2 on Qwen3-VL q/k/v/o and its SwiGLU MLP (same SiLU(gate)*up form as the DiT) |
| VAE | 5.2 (2.5 with a BF16 encoder, ~4.5 without one for t2va) | as is, or lazy encoder |
| **Weights total** | **~17** | leaves ~7 GB for activations, scratchpad and NEFF spill rings |

Fallbacks if it is still short: park the text encoder on the host during the DiT (the mechanism
exists: `park_text_encoder_above_rows`; set it to 0 rows) and the VAE during the DiT (exists:
`park_vae_above_rows`); then the steady state is ~5 GB of DiT + activations.

Customer parity, and the trn2 equivalents:
- **INT8 ConvRot DiT** -> FP8 W8A8 (`fp8_linear_v2`, per-row activation, per-channel weight
  scales). trn2's PE has no INT8 matmul. ConvRot's rotation is in the kernel (`fp8_rotation`), but
  measured on FP8 it gave only +0.5 dB at +2% time (v1); A/B it on quality, default off.
- **BF16 LoRAs** -> the Pika adapter merged into the weights before quantizing (as now). Improve:
  merge in FP32 and quantize straight from FP32 (now the merge rounds to BF16 first, which loses
  12-57% of the update by norm, README *Known gaps* 3). Keeping the LoRA unmerged in BF16 (the
  customer's way) costs ~+10% DiT FLOPs; it is the fallback if quality falls short.
- **NVFP4 text encoder** -> FP8 (trn2 has no FP4; nkilib's MX FP4 paths are trn3 / decode only).
  FP8 is ~27 GB vs NVFP4's ~15 GB; it fits the budget above.

## 1. Box bring-up (~2-3 h)

1. Find the instance (read-only): `aws ec2 describe-instances --region ap-southeast-4 --filters
   Name=instance-type,Values=trn2.3xlarge --query 'Reservations[].Instances[].[InstanceId,State.Name,PublicIpAddress,Tags]'`.
   **Check whether it is shared** (other sessions have used a trn2 in ap-southeast-4 for Qwen
   work): `docker ps`, `neuron-ls`, `neuron-top` before using any cores; ask the user if busy.
2. SSH: copy `contrib/pika-h3-flex/deploy/boxsg.sh` with the new IP / key (the trn2 key pairs have
   been ed25519 while a same-name local `.pem` was RSA; the SG allows the corp /25). Follow the
   `trainium-run-discipline` skill: **reboot, never stop/start** (instance store is wiped).
3. Disk: BF16 checkpoints ~144 GB for t2va/fl2va (`transformer/`, `text_encoder/`, `vae/`,
   `audio_vae/`, Pika adapters), +66 GB `transformer_ref/` for ref2va, + FP8 packs (~50 GB),
   + compile cache. Put them on the NVMe instance store; image layers land on the root fs.
4. Image: `public.ecr.aws/neuron/pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04`
   + `sglang/Dockerfile` (ffmpeg) -> `sglang-neuron-pika:v0.1.0`. Weights:
   `s5cmd --numworkers 32 sync "s3://dstair-neuron-models-ap-southeast-4/MiniMax-H3/*"` (same region).
5. Plugin tree: the image's plugin + the patch (README *Run it*); keep the scratch repo on the
   NVMe or in the workstation's `~/dev`, **never only in /tmp**, and regenerate + commit the patch
   after every scratch commit (the 48xl session lost its `/tmp` copy). Strip `__pycache__` before
   `git add -A`.
6. CPU unit tests (README *Run it*): 19 + the FP8 tests pass before any change.

## 2. Code changes (in order)

### 2.1 Four ranks, TP4, no CP (~half a day)
- `bench_h3.py` hardcodes `num_gpus=64, tp_size=8`: add `--num-gpus/--tp-size` (and `sglang serve
  --num-gpus 4 --tp-size 4`).
- Check `distributed/parallel_state.py`: tp=4, cp=1 falls back to arithmetic groups (the physical
  8x8 mesh is 64-rank only). Check the NEURON_RT core placement at 4 ranks.
- Text encoder: `text_encoder_stages=True` (Pika) pipelines over the CP group; with cp=1 make it a
  no-op (`stage_layer_ranges(50, 1)`) or turn it off for cp=1. The vision tower's 16 heads must
  divide TP4 (they do).
- DiT: 56 heads / 4 = 14 per rank; FFN inner 3584 per rank; q/k/v split 3x1792. No CP: the ring
  path is never taken (`cp_size > 1`), attention is local `nki_attention` over the full ~37.9k
  rows at 5 s (the kernel was exact at 13.6k x 109k). Turn on TP sequence parallelism
  (`tp_sequence_parallel`) so the non-attention parts run 1/4 of the rows a rank (~9.5k, the
  48xl's per-core load at 10 s, which compiled and fit).
- Expect long first compiles (new per-rank shapes); keep `/data/cache` on the NVMe and back it up
  to S3 once warm.

### 2.2 DiT: AdaLN table instead of AdaLN weights (~half a day) — the biggest memory lever
- The modulation depends only on the timestep row (`block_modulations(timestep)`); Pika's
  schedule is fixed (knots 1000/750/500/250/100/40/0, shifts 12/3; 2 and 3 steps subsample them)
  and the conditioning rows sit at t = 0.999 / 1.0. So all 50 blocks' modulations are a small
  table (~96768 x 50 x a few row classes x 7 timesteps, ~0.3 GB BF16). `NeuronPikaH3FlexModel`
  already caches per schedule (`_pika_block_modulations`); the base plugin has an AdaLN cache
  (`minimax_h3_adaln_cache_path`, `minimax_h3_adaln_online`, `minimax_h3_adaln_host_cache_gb`).
  Read those first; the change is to compute the table **on the host at load, per block, from
  the checkpoint** and never put `adaln_proj` on the device.
- Gate: the table rows bit-identical (or BF16-rounding-identical) to `block_modulations` on the
  48xl path for every knot (CPU test, like `tests/test_pika_h3_flex.py`'s schedule tests).
- t2va/fl2va and ref2va (`transformer_ref/`) need separate tables.

### 2.3 DiT: FP8 attention projections (~half a day)
- `fp8_linear_v2` for q/k/v (fused, 5376 -> 3x1792 a rank; the QKV is a plain `torch.matmul`
  now) and out (1792 -> 5376; now the nkilib `o_proj` kernel). The kernel takes any M, K % 256 == 0
  (1792, 5376 ok), pads N to 512.
- `fp8_ffn` already exists; add `fp8_attn` beside it in `transformer_overrides`.
- Gates: `tools/fp8_v2_check.py`-style checks at the new shapes; then end-to-end quality (section 4).

### 2.4 Quantized checkpoints, offline (~half a day)
- Loading BF16 and quantizing on the device risks the 128 GiB host: 4 ranks x (16.5 GB DiT +
  13 GB text encoder shards) transiently, plus `/dev/shm` host copies. Write a tool that produces,
  per TP4 rank: the DiT with the Pika adapter merged in FP32 then FP8-packed (attention + FFN), the
  AdaLN table, and the FP8 text encoder; load those directly. Store them on the NVMe and in S3
  (`.../Pika-H3-Flex-trn2-3xl-fp8/`). One set for t2va/fl2va, one for ref2va.

### 2.5 Text encoder FP8 (~1 day)
- `NeuronQwen3VLTextEncoder` (`models/minimax_h3/encoders.py`): q/k/v/o and gate/up/down through
  `fp8_linear_v2` (SwiGLU: `pack_swiglu_weight`); keep embeddings, norms and the vision tower BF16.
  Row counts are small (prompt ~300 tokens; ref2va images add ~7k vision tokens): the kernel is
  weight-DMA-bound there, which FP8 halves.
- Gate: prompt-embedding cosine / rel error vs BF16 on CPU or on the device for a few prompts,
  then end-to-end video quality. Fallback: BF16 text encoder parked on the host during the DiT.

## 3. Bring-up runs (each: one 5 s t2va, 6 steps, seed 42)
1. **Feasibility**: TP4, AdaLN table, FP8 FFN + attention, FP8 text encoder, everything resident.
   Log per-phase HBM (`NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG=1`), host RAM (`tools/memmon.sh`),
   stage times. Exit: one valid MP4 passing SGLang's MiniMax-H3 output check.
2. If `NRT_RESOURCE`: read the OOM table, then turn on the parking fallbacks (section 0).

## 4. Quality (customer accepts some loss; measure it)
- References: the 48xl's BF16 / FP8 outputs are gone with that box except the per-workload sample
  videos in `s3://dstair-neuron-models-ap-southeast-4/pika-h3-flex-videos/` and the frame stats in
  `results/fp8_seed_study_sbf16.json`. Build an on-box reference: BF16 attention + FFN DiT with the
  AdaLN table and the text encoder parked (fits ~16.5 GB/core of DiT; slow is fine), same seeds.
- 4 seeds (42, 1, 2, 3), `tools/video_compare.py` (PSNR/SSIM/audio), frame grids (`frames.py`,
  `grid.py`), audio envelope correlation. Expectation from the 48xl: FP8 FFN alone was 19.3-19.6 dB
  vs BF16, i.e. a different sample of the same scene (6-step sampling is chaotic: 3 vs 6 steps is
  17.7 dB). Judge by the grids and prompt adherence, not PSNR alone.
- A/Bs, in this order: FP8 attention on/off; FP8 text encoder vs BF16 (parked); ConvRot rotation
  on/off; FP32-merged vs BF16-merged LoRA.

## 5. Speed
- Expected (scaled from the 48xl, 16x fewer cores): ~13 s per DiT step, ~80 s denoise, VAE ~10 s
  (196 tiles on 4 ranks, ~0.2 s a tile), **~100-120 s per warm 5 s request**; per chip ~the 48xl's
  112 chip-seconds per request. Get the customer's g7e latency per 5 s request as the yardstick.
- Defaults already in the patch: x264 `superfast`, MP4 written in the stage (server-style
  requests). Measure server-style (`bench_h3.py --run-opts superfast+paths`).
- Profile one warm step (`neuron-model-profiling` skill; `tools/prof_ffn.py` for single kernels):
  attention at 37.9k rows on one rank is now the largest term (it was split 8 ways by CP).
- Try LNC1 (8 cores, TP8: the 48xl's tested TP8 sharding, 12 GB a core). `fp8_linear_v2` and the
  const-max kernels are LNC2-only (`supported_lnc=(2,)`); nkilib's MLP takes both.

## 6. Then
fl2va (VAE encoder needed), ref2va with a video reference (`transformer_ref/`, ~81.6k rows: check
memory), 10 s; ref2va image references last (111k rows; the 48xl needed the residency schedule).
Update README (a trn2.3xl column) and RESUME after each; commit the regenerated patch every time.

## Risks
- Compile time / instruction limits at TP4 shapes (the VAE needed
  `--internal-max-instruction-limit`); SP keeps the DiT's row counts at the 48xl's 10 s scale.
- Text-encoder FP8 quality is unmeasured; the fallback (BF16, host-parked) adds a ~52 GB host copy
  on a 128 GiB host and a few seconds of H2D per request.
- Host RAM during load (mitigated by 2.4) and `/dev/shm` host copies (`SharedHostCopy`).
- trn2 FP8 dtype rules: pass weights as int8 bytes (E4M3FN is rejected on trn2); nkilib's fused FP8
  MLP needs a pre-quantized input and was not usable (README *FP8*).
