# Pika-H3-Flex on SGLang-Neuron: benchmarks

Pika-H3-Flex (MiniMax-H3 + Pika's six-step adapter) on SGLang-Neuron (PyTorch Native,
torch-neuronx). All runs: 768×1344 at 24 fps with 32 kHz stereo audio, 6 denoising steps,
seed 42, warm, request time end to end. Details and raw logs: `README.md`, `results/`.

## trn2.48xlarge (16 Trainium2 chips, TP8 × CP8, 64 logical cores), 2026-11-19 to 11-21

| Workload | Request time |
|---|---|
| t2va 5 s, FP8 FFN, server-style (MP4 returned) | **6.95 s** |
| t2va 5 s, BF16 | 7.6 s |
| t2va 5 s, 3 / 2 steps | 4.9 s / 4.1 s |
| fl2va 5 s, first keyframe / first + last keyframe | 8.3 s / 9.3 s |
| t2va 10 s | 20.8 s |
| t2va 15 s | 45.4 s |
| ref2va, 5 s video reference → 5 s | 49.2 s |
| MiniMax-H3 base t2va 5 s, 50 steps | 44.0 s |
| Previous vLLM-Omni port, t2va 5 s (TP8) | 82.4 s |

## trn2.3xlarge (1 Trainium2 chip, TP4, 4 logical cores), 2026-11-24

| Workload | Request time |
|---|---|
| t2va 5 s, FP8 (best config) | **76.0–80.5 s** |
| t2va 5 s, through `sglang serve` `/v1/videos` | 76.8 s |
| t2va 5 s, BF16 reference | 95.6 s |
| fl2va 5 s, first + last keyframe | 91.0 s |
| t2va 10 s | 251.5 s |
| ref2va, 3 s video reference → 5 s | 188.5 s |
| Previous vLLM-Omni port, t2va 5 s (TP4, BF16) | 246 s |

## trn2.48xlarge replica shapes (cost per request), 2026-12-10

N replicas of one shape side by side (`deploy/shapes_48xl.sh`, configs `deploy/pcs_48xl.sh`): one
warm-up request each, a barrier, then K timed 5 s t2va requests with the whole box busy. Code: the
3xl's FP8 tree (scratch `a72e68b`). Box: i-0f4478051d3f177d2, driver 2.32.6, image v0.1.0.
Chip-s/request = chips in use x window / requests. Summaries: `results/trn2_48xl_shapes/`.

| Shape | Replicas x chips | K | Request (median) | **chip-s / request** |
|---|---|---|---|---|
| TP8, all resident, BF16 text encoder | 8 x 2 | 3 | 43.4 s | 90.2 |
| same, **sustained** | 8 x 2 | 8 | 51.4 s (53.5 s plateau) | **101.6 (~107 plateau)** |
| TP8 x CP2 | 3 x 4 | 4 | 23.4 s | ~94 |
| TP4 x CP2 (one replica) | 1 x 2 | 3 | 46.0 s | 89-98 |
| TP4, the 3xl config (parking) | 16 x 1 | 3 | 92.9 s | 98.4 |
| TP8, 7 heads a call (one replica) | 1 x 2 | 3 | 43.7 s | = TP8 (1 head a call) |
| *trn2.3xlarge TP4 (2026-11-24, K = 3)* | 1 x 1 | 3 | 76-80 s | *76-80* |
| *trn2.48xlarge TP8 x CP8 (2026-11-21)* | 1 x 16 | | 6.95 s | *~112* |

- **Sustained power throttling is per chip, not box-wide**: one TP8 replica alone on an idle box
  slows the same way (41.9 -> 52.5 s over ~4 min, then flat; denoise 35.4 -> 43.6 s) as 8 replicas
  (41.9 -> 53.5 s). The driver's power utilization goes from ~10% idle to ~100% average (135-145%
  peaks) on the busy devices (`tools/powmon.sh`, `results/trn2_48xl_shapes/power_tp8solo.log`).
  Every K = 3 number in this file, both instance types, is a cold-chip number; the 3xl's sustained
  cost is unmeasured and likely also ~25% above 76-80.
- TP8 vs TP4: TP8's weights stay on the device (text encode 0.1 vs 2.7 s, no VAE swap, decode 5.7 s
  on 2 chips vs 10.3-15.6 on 1); the denoise costs the same per chip (~70 chip-s cold).
- CP2 costs nothing on the denoise (TP8 x CP2: 17.8 s x 4 = 71 chip-s); the VAE loses (3.9 s x 4).
- TP8 needed: BF16 text encoder (FP8 SwiGLU packing wants the rank's MLP width, 25600 / 8 = 3200,
  in 256s) and the attention out-projection's K padded 896 -> 1024 (exact). TP16 is out (56 heads).
- TP4's MP4 md5 on the 48xl differs from the 3xl's (x264 output depends on the host's thread
  count); TP4 vs TP8 frames: 18.9 dB / SSIM 0.76, the same-sample band. Every replica of a shape
  is byte-identical to the others.

## Energy floor: sustained (power-capped) kernel rates, 2026-12-11

Every kernel, alone on all 4 cores of one chip, reaches the chip's power cap (driver power
utilization ~100%, ~80 C) within ~4 minutes and then runs flat. The plateau rate is the kernel's
energy cost: cost per request at sustained load = sum over kernels of FLOPs / plateau rate.
`tools/sustained_chip.sh KIND 360` (`tools/sustained_rate.py`, `tools/powmon.sh`), per core, TF/s:

| Kernel (per core) | trn2.48xl cold (1st 30 s) | **48xl plateau** | trn2.3xl cold | **3xl plateau** |
|---|---|---|---|---|
| BF16 GEMM 8192^3 | 74 | **52.8** | 88 | **70.4** |
| FP8 GEMM 37735x5376x7168 | 137 | **102.0** | 171 | **136.3** |
| DiT block's FP8 linears (TP4 shapes) | 136 | **100.5** | 165 | **133.3** |
| attention, 2 heads x 37735 x 128, BF16 (plugin) | 59 | **44.1** | 73 | **57.2** |
| same, PV as FP8 double_row (speed bound) | 74 | **55.1** (+21% vs 45.4) | 89 | **69.0** (+21% vs 57.2) |

- **A trn2.3xl chip sustains 1.30-1.34x a trn2.48xl chip on every kernel** (same driver 2.32.6, same
  image, both at ~100% of their power cap). At the same price per chip-hour this alone is the
  3xl's cost advantage; no replica shape on the 48xl can recover it.
- **The floor, 5 s t2va request (6 steps x 3,496 TF: 1,454 FP8 linear + 2,041 BF16 attention)**:
  48xl 15.1 chip-s/step (linears 3.6 + attention 11.5) = 91 chip-s of DiT a request; measured TP8
  sustained denoise 43.6 s x 2 chips = 87. 3xl 11.6 chip-s/step = 70 chip-s of DiT. **The model already
  runs at the floor of its kernels**; attention is 76% of it.
- **HBM bytes are not the lever** under the cap (three tests): (1) FP8 linears re-reading the weight
  half as often (8 row tiles x 256 columns) sustain 100.3 vs 100.5 TF/s (and are 10% slower cold);
  (2) pad-once at CP 1 (scratch `d92b2a0`: no SP slice/pad copies) cuts block_pre/post HBM traffic
  10.97 -> 8.68 GB (-21%) and their profiled time 40.1 -> 35.6 ms, yet two TP8 replicas side by side
  (K = 8) run 42.58 / 54.0 s (off) vs 42.53 / 53.6 s (on), cold / plateau: noise. The weights and
  activations cost ~3% of the chip's power at these rates; the PE, Scalar and Vector work is the rest.
  Pad-once is numerically a legal reordering (first DiT forward bit-identical through block 13, a
  1-ulp change at block 14 grows to 13% rel. L2 at block 49; TP4 vs TP8 is 15%), kept on.
- **FP8 PV is an energy lever**: +21% sustained attention on both boxes (BF16 control from the same
  fork, fresh binaries: 48xl 45.4, 3xl 57.2) for +3.5% cold, i.e.
  the "refuted" 2026-11-24 ceiling (cold, -3.5%) was measured in the wrong regime. Emulated numerics
  (`tools/p_quant_emu.py`): E4M3 P and V cost 2.7-3.8% rel. L2 per call (the FP8 linears' band).
  Projected: attention 8.9 -> 7.4 chip-s/step on the 3xl (DiT 70 -> 61 chip-s a request, -13%),
  11.5 -> 9.3 on the 48xl (DiT 91 -> 77).
- **The real FP8 PV kernel** (scratch `2450577`, `PIKA_ATTN_FP8PV=1`, default off;
  `attention/attention_fp8pv.py` generates nkilib's attention_cte with a `pv_fp8` option at import).
  P stays the stock BF16 exp and BF16 `dma_transpose`. One GpSimd BF16 -> E4M3 copy of the
  transposed P follows, then one double_row matmul per pair of 128-key V tiles. V is scaled per
  (head, channel) into E4M3 range in torch, cast in SBUF, and the output takes the scale back. Why
  the extra copy: `dma_transpose` moves 2-byte elements, so a transposed E4M3 P has each key pair
  at stride 1, and double_row's pair dimension needs a stride that is a multiple of 16 (BIR rejects
  it). The cast is one more pass over P on some engine:

  | 2 heads x 37735, 48xl | cold ms (vs BF16 16.5) | plateau TF/s/core |
  |---|---|---|
  | no cast (speed floor, wrong numerics) | 14.9 (1.105x) | - |
  | cast on GpSimd (kept) | 21.8 (0.76x) | **55.1 vs 46.9 BF16 (+17.5%)** |
  | cast on Vector / compiler's choice | 22.6 (0.73x) | - |
  | 75/25, 50/50 GpSimd/Vector split | 22.5 / 23.7 | - |

  Numerics (`tools/attn_fp8pv_check.py`, random q/k/v with heavy V channels): FP8 vs BF16 kernel 3.6%
  (3k keys), 4.1% (13k), 4.5% (37.7k) rel. L2, finite at every shape including partial sections and
  the 359-key tail; the BF16 kernel is 0.2-0.3% from an fp32 host reference. Cold-slower but
  sustained-faster: the cast keeps GpSimd busy but costs little energy, and the PE passes it saves
  are what the power cap charges for.
- **Model A/B, FP8 PV on vs off (2026-12-11/12, `/data/bench/ab_fp8pv.sh` + `_swap.sh`):** 4 TP8 replicas
  per arm side by side on the 48xl, K = 8 timed 5 s t2va requests each, run twice with the arms' chips
  swapped. FP8 PV holds **43.0 s per request flat** (42.8-43.6 over all 64 requests: it stays under the
  power cap). BF16 starts at 40.3-42.4 s and settles at **50.4-53.4 s** after ~4 requests (both runs,
  both halves of the box). At the plateau that is **-16% per request: about 86 vs 103 chip-s**. Over
  the K = 8 window, which includes BF16's cold ramp, it is 86 vs 98. Cold, the first request is
  42.6 vs 41.3 s (FP8 slower).
- **Quality** (seed 42, the beach prompt): FP8 PV vs BF16 attention video is **16.3 dB PSNR / SSIM
  0.72**. For scale: TP4 vs TP8, a pure reordering, is 18.9 / 0.76; FP8 vs BF16 linears 18.9 / 0.78;
  two unrelated samples 12.2 dB. Same composition, pose, motion and light frame by frame; no
  artifacts. Every replica and request of an arm is byte-identical.
- **4-seed quality, TP8 on the 48xl (`deploy/quality_48xl.sh`, seeds 42 1 2 3, vs a BF16 DiT):** production
  (FP8 linears) 17.97 dB [17.0, 19.4] / SSIM 0.756; **+ FP8 PV 16.37 dB [16.0, 17.0] / 0.733**; FP8 PV vs
  production 16.6 dB / 0.738; an unrelated seed 12.15 / 0.637. Audio unchanged (envelope corr. 0.57
  vs 0.58). That is -1.6 dB / -0.023 SSIM on top of the FP8 linears. The same scenes, poses and
  motion, no artifacts (`results/energy_floor_2026-12-11/quality48_seeds123_ref_base_pv.jpg`).
- Trap: NKI's compile cache does not key on module globals: `attn_fork:MODE` runs reused the first
  mode's binary until each mode got its own cache (`NKI_ENABLE_TRACE_CACHE=0`).

## VAE decode (lever 2), 2026-12-12, trn2.48xl TP8

The VAE decoder is a 36-layer ViT (hidden 2048, 32 heads x d64, SwiGLU x4); a 5 s decode is 196 tiles of
256 px (1792 tokens each, ~2.35x redundant from the 64 px overlap). On the 3xl it is ~10.3 s of 76.8 s.
- **Profile of one tile (BF16, 190 ms):** PE-bound (MFU 32%, serialization gap 19.7%); attention costs
  about as much as the linears. d64 attention runs at 20 TF/s and nothing available beats the stock
  kernel: tp_out 1.14x slower, FP8 PV 1.29x slower (no gain at d64), compiler SDPA 2.2x slower.
- **`PIKA_VAE_FP8=1`** (scratch `4a37c87`): the decoder's 216 linears as `fp8_linear_v2`. Tile
  200 -> 151 ms (-25%); TP8 decode 5.6-6.7 -> 4.6-5.6 s. Vs the BF16 VAE over 4 seeds: **40.3 dB / SSIM
  0.980** (the DiT's FP8 linears are 18.0 dB vs BF16, for scale); vs the BF16 DiT reference unchanged.
- **`PIKA_VAE_TILE_OVERLAP=32`** (scratch `1a1fa3b`, default 64): 168 tiles instead of 196. On top of
  FP8: **39.4 dB / 0.978**, decode -> 4.0-4.5 s. The difference map is 1.5/255 mean, on moving content,
  with faint dots at tile corners.
- Together: TP8 decode **5.7 -> 4.0 s (-30%)**, about -1.7 s of a 43 s request (~-4%), sustained not yet
  measured. Quality cost vs the DiT-level FP8 changes is negligible.
- **Sustained, whole 48xl box** (8 x TP8, K = 16, `deploy/box_vae.sh`, `box_bfvae.sh`, cache
  `/data/cache_fp8qk`), both VAE flags on:

  | attention | timed requests (s) | median | box cost (chip-s a request) |
  |---|---|---|---|
  | FP8 PV | 41.2-45.1 | **41.45** | **86.0** (FP8 PV alone: 92.3) |
  | BF16 | 41.4 cold, 48-52 plateau after ~4 requests | 50.96 | 101.1 |

  The VAE levers are -6.8% on top of FP8 PV. On the 48xl FP8 PV still pays (-15%): BF16 attention
  throttles hard there (denoise 44.2 s at the end vs FP8 PV's 38.2), unlike on the 3xl (below).

## FP8 QK^T attention (lever 3), 2026-12-12, trn2.48xl

- **Numerics on the DiT's real attention inputs** (`tools/qk_fp8_emu.py` over `PIKA_DUMP_QKV` dumps of
  DiT forwards 0 and 4, 5 blocks x 2 heads): FP8 QK^T costs about what FP8 PV costs, 0.5-3.7% rel. L2
  per head (one head 12%), and the two add roughly in quadrature (qk8+pv8 1-6%, one head 12%). Q and K
  are QK-normed (|x| <= 18, <= 8% of elements below E4M3's smallest normal), so an **unscaled** cast
  is as accurate as a per-query / per-head scaled one: no scale to compute or apply.
- **Speed ceiling** (`make_attn_fp8pv.py` `QK_FP8_FAKE`, BF16 bytes read as E4M3, sustained 4 cores x
  360 s, fresh caches): on top of FP8 PV, an E4M3 double_row MM1 over 64 PE rows (d = 128 as 64 x 2)
  runs 70.3 cold / **70.8 sustained**; FP8 PV alone 71.0 cold / **54.4 sustained**. Row-tiling two
  K tiles side by side adds nothing (69.8). Not faster cold: it stays under the power cap.
- **The kernel** (scratch `20aedf3`, `PIKA_ATTN_FP8QK=1`, default off; `attention_fp8pv` `qk_fp8`):
  Q / K load with two 64-partition BF16 dma_transposes a tile into [64, 2, n], cast (clamped to +-240)
  in SBUF, one double_row matmul a 512-key tile; the softmax scale stays on the stock MM1 evict (so
  the call takes d = 128 and scale 128**-0.5). It matches its host emulation to 3.2e-3 (bf16 output
  rounding). A first version that scaled Q per query and passed d-major Q / K from torch spent 4.8 ms
  a call in torch preparation (0.71x cold); dropping the scales removed it.
  - Cold, 2 x 37735: QK alone 17.9 vs 16.5 ms BF16 (0.92x); QK + PV 23.2 ms (0.71x; PV alone 0.76x).
  - **Sustained (same session): QK + PV 63.2 TF/s per core flat vs FP8 PV alone 67.1 cold / 51.6
    sustained: +22.5% at the plateau**, +35% over yesterday's BF16 46.9.
  - Synthetic-input rel. L2 vs the BF16 kernel: QK 7-8%, QK + PV 9.3% (random q with |s| std 2 is
    harsher than the DiT's inputs; the real-input emulation above is the number that matters).

- **Quality** (`deploy/ab_fp8qk.sh` via `qrun2.sh`, 4 seeds, TP8): QK + PV vs the BF16 DiT **16.62 dB [16.2, 17.6]
  / SSIM 0.741** (FP8 PV alone 16.37 / 0.733); vs FP8 PV 18.6 / 0.784. No measurable extra loss;
  same scenes, no artifacts (`results/energy_floor_2026-12-11/qk/`).
- **Model level it loses.** Cold one TP8 request 42.43 s (FP8 PV 42.54). Side by side (4 replicas a
  arm, K = 8, both placements) the arms trade speed (QK 44.3-45.7 falling to ~44, PV 43.2 rising to
  44-46.5), box cost 180-182 vs 177-178 chip-s. **Whole box, one config on all 8 replicas, K = 16,
  ABA** (`deploy/ab_qk_long.sh`): FP8 PV 45.00 / 44.96 s median (43.0 rising to ~47), **92.4 / 92.2
  chip-s a request**; QK + PV **49.93 s (50-52 falling to ~48), 101.0 chip-s: +9%**. Its VAE decode
  stays at 5.6-5.8 s (PV's rises 5.6 -> 7.1, i.e. throttles), so the slowdown is not power: denoise
  is 42-45 s vs 36.3 isolated. The kernel itself is not contended box-wide (`deploy/box_kern.sh`:
  all 64 cores at once, QK + PV 63.1 TF/s flat per core, PV 66.8 -> 54.3). Per-block timing on the
  whole box (`deploy/box_bt.sh`, `PIKA_BLOCK_TIMING=1`, K = 4, steady-state forward): attention calls
  7.2 vs 5.0 s (+44%) **and block_post 2.9 vs 1.5 s (+90%)**, block_pre equal. block_post never runs
  the QK kernel, so the chip itself runs slower during the denoise while the QK kernel is in use: most
  likely a power/clock brake that the kernel trips. Its "flat 63 TF/s" is then that brake from the
  first second (its cold rate is also 63, PV's 67), not headroom under the cap.
- **trn2.3xl** (`deploy/ab4_3xl.sh`, K = 10, sup18 + FP8 VAE + overlap 32): QK + PV 76.57 s flat with
  denoise 65.5 s vs FP8 PV's 63.1 (BF16 59.8 cold / 62.7 plateau). On the 3xl FP8 attention is
  slower than BF16's plateau even unthrottled; FP8 QK adds 2.4 s more. **Not a lever on either box.**

## trn2.3xl sustained A/B, 2026-12-12 (`deploy/ab_fp8pv_3xl.sh`, ABA, K = 10, sup18)

| arm | timed requests (s) | denoise | VAE decode |
|---|---|---|---|
| FP8 PV | 77.21 flat (77.20-77.23) | 63.1 | 10.2 |
| BF16 | 73.91, 77.44, 79.77, then 78.6-79.7 (median 79.19) | 59.8 -> 62.7 | 10.2 -> 13.0 |
| FP8 PV again | 77.20 flat | 63.1 | 10.2 |

The 3xl does throttle at model level, mildly: BF16's sustained cost is ~79.2 s, not the 76.8 s cold
figure. FP8 PV is -2.5% at the plateau but only because the chip then never throttles; its denoise is
slower than BF16's even at BF16's plateau, and the VAE stage is what BF16 loses (10.2 -> 13.0 s).
Model load on the 3xl takes 45-80 min (host memory pressure: the four ranks swap 25-30 GB and page it
back in at ~13 MB/s), so each arm costs about an hour; do not kill a load that looks stalled before 80 min.

**With the VAE levers** (`PIKA_VAE_FP8=1 PIKA_VAE_TILE_OVERLAP=32`, `deploy/ab4_3xl.sh`, `ab5_3xl.sh`,
cache `/data/cache_fp8qk` built on the 48xl, same sup18 config, K = 10):

| attention | timed requests (s) | denoise | VAE decode |
|---|---|---|---|
| FP8 QK + PV | 76.57 flat | 65.5 | 7.0 |
| FP8 PV | **73.55 flat** | 62.6 | 7.1 |
| FP8 PV again (drift check, `ab5b_3xl.sh`) | 73.57 flat | | |
| BF16 | 69.80 cold, plateau 73.6-74.2 (median **73.73**) | 58.9 -> 61.5 | 7.0 -> 8.4 |

**Best trn2.3xl cost: ~73.6 s a request, -7% vs the BF16 sustained 79.2 s**, from the VAE levers.
Once the VAE is FP8 and has fewer tiles, FP8 PV attention gains nothing at the plateau (73.55 vs
73.73), so **BF16 attention + FP8 VAE + overlap 32** is the recommended config: the same cost without
FP8 PV's -1.6 dB, at the VAE's own cost (39.4 dB / SSIM 0.978 vs the BF16 VAE).

## trn2.48xl 16 x TP4 with the levers, 2026-12-14 (`deploy/tp4_cb.sh`, new box i-08d53deeb7f890afc, driver 2.32.6)

The 3xl's config (PC_TP4: parking, FP8 everywhere) + FP8 PV + FP8 VAE + overlap 32, one chip a replica,
cache transplanted from the 3xl. One replica alone (warm): **73.77 s** (= the 3xl's 73.55). Whole box,
16 replicas, K = 16 (`results/trn2_48xl_tp4_2026-12-14/`):

| shape | median request | chip-s a request: window / median x chips / load-balanced plateau |
|---|---|---|
| 16 x TP4 | 79.56 s (73.9-87.5) | **85.1** / 79.6 / 80.9 |
| 8 x TP8 (`box_pvvae`) | 41.45 s (41.2-45.1) | 86.0 / 82.9 / - |
| trn2.3xl TP4 (BF16 attention + VAE levers) | 73.7 s plateau | 73.7 |

- TP4 beats TP8 by 1-4% depending on the metric; the 48xl stays **8-15% above the 3xl**.
- Every replica starts at ~77.5 s; by the end the chips spread 75.6-86.7 s (last 8 requests), so the
  "window" cost is set by the slowest chip (r0, cores 0-3). Slow chips: 0, 1, 7, 8, 10 (83-87 s); fast:
  12, 2, 3 (75.6-78.6). The per-chip throttle varies ~15% across one box's chips.

## Sparse / windowed attention (lever 5), 2026-12-12: refuted by emulation

`tools/window_attn_emu.py` and `tools/block_sparse_emu.py` on the same dumps (packed order: 25 text
rows, 37296 video rows in raster (t, h, w) order, 414 audio rows; video grid 25 x 42 a frame). The
heads are not local:
- A spatial window of +-8 latent rows / columns over all frames leaves 0.3-1.0 of the softmax mass
  (median per head) outside it; same-frame-only attention leaves 0.6-0.99. Exact-window outputs are
  9-79% rel. L2 from full attention. At the kernel's granularity (128 queries x 512 keys in raster
  order) the spatial window keeps 73% of tile pairs and still errs 1-13%.
- Block-sparse with an **oracle** tile selection (the most softmax mass a query tile can keep) at
  half the 512-key tiles: 0-10.6% rel. L2 per head, typically 5-9% (forward 0) and 1.4-9% (forward
  4), above FP8 PV's 3.6-4.5%; at 30% of the tiles 9-18%. A mean-pooled runtime selector is close to
  the oracle. Two of ten heads are genuinely sparse (0.0-1.6% at 30%). Not worth a runtime-sparse
  kernel for a <= 2x attention saving at 2x FP8 PV's error; a per-head static mask for the few
  sparse heads would need calibration over prompts and would save little.

## Notes

- **FP8 quality (trn2.3xlarge):** over 4 seeds, FP8 output vs BF16 output is 18.9 dB PSNR /
  0.78 SSIM. Two unrelated BF16 samples of the same prompt score 12.2 dB; the FP8 frames keep
  the same composition, pose, motion and light.
- **Cost per chip:** about 82 chip-seconds per 5 s request on the trn2.3xlarge vs about 112 on
  the trn2.48xlarge.
- **Not yet working on the trn2.3xlarge:** ref2va with a 5 s reference (fails on a Neuron
  runtime staging error); 15 s clips (not attempted).
- **Not fully validated on the trn2.48xlarge:** ref2va with image references runs and gives
  correct output, but only through a slow workaround (2,445 s per request); the faster
  replacement has not been run end to end.
- **Cold start:** the first request of a new process is much slower. trn2.3xlarge server:
  ready after ~534 s, first request ~265 s. trn2.48xlarge: 200–300 s of graph loading on the
  first request, even with a warm compile cache.
