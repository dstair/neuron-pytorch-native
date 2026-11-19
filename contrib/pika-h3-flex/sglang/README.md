# Pika-H3-Flex on SGLang-Neuron

Port of Pika-H3-Flex (MiniMax-H3 + Pika's six-step LoRA adapter) to the
[SGLang-Neuron](https://github.com/sgl-project/sglang-neuron) MiniMax-H3 pipeline
([recipe](https://github.com/sgl-project/sglang-neuron/blob/main/docs/model-recipes/minimax-h3.md)),
on PyTorch Native (torch-neuronx 2.14.3), trn2.48xlarge, TP=8 × CP=8 on 64 logical cores.

It replaces the vLLM-Omni port in this directory (`../deploy/apply_*.py`) for t2va and fl2va,
and is **about 10× faster per request**.

## Results (trn2.48xlarge, 768×1344, 124 frames = 5.2 s @ 24 fps + 32 kHz stereo, warm)

| Workload | vLLM-Omni port (TP=8, 8 cores) | **SGLang-Neuron (TP8×CP8, 64 cores)** |
|---|---|---|
| Pika t2va, 6 steps | 82.4 s (9.0 s/step, VAE 13.1 s) | **7.6 s** (0.86–0.90 s/step, VAE 1.09 s) |
| Pika t2va, 3 steps | ~55 s | **4.9 s** |
| Pika t2va, 2 steps | ~45 s | **4.1 s** |
| Pika fl2va, first keyframe, 6 steps | 83.5 s | **8.3 s** (frame 0 vs keyframe: 37.0 dB) |
| Pika fl2va, first + last keyframe, 6 steps | — | **9.3 s** (frame 0: 37.4 dB, frame 123: 34.7 dB) |
| Pika t2va **10 s** (243 frames), 6 steps | — | **20.8 s** (2.5 s/step, VAE 3.4 s) |
| Pika t2va 15 s (362 frames) | 144 s (TP8×CP8 + host weight swap) | **does not fit** (device OOM, see below) |
| MiniMax-H3 base t2va, 50 steps (49 DiT forwards) | — | **44.0 s** (0.84–0.90 s/step) |

Throughput: one 64-core engine at 7.6 s/request is ~470 req/h; the vLLM port's ceiling was
8 × TP=8 engines ≈ 350 req/h. So this is ~11× lower latency and ~1.3× higher throughput on the
same box.

Wall time is `DiffGenerator.generate` end to end (it includes the MP4 mux). Per-stage times are
SGLang's request metrics, recorded on rank 0. Raw logs: `results/`.

**Cold start.** The first request at a new shape compiles its graphs: about 5–9 min at 5 s, and
41 min at 10 s (the VAE decode graph alone took 27 min). The compiled graphs are kept in `/data/cache` across containers. Even with
a warm cache, the first request of a process spends ~200–300 s loading the NEFFs onto all 64 ranks,
so warm up servers before taking traffic (`sglang serve --warmup-mode request`).

### Duration ceiling

The SGLang-Neuron MiniMax-H3 pipeline (and so this port) **does not fit 15 s (362 frames)**.
Every rank fails to allocate device memory while it loads the DiT NEFF (`NRT_RESOURCE`,
`dmem_alloc_internal`). Each rank keeps its 6.5 GB text-encoder shard (replicated over the 8 CP
groups), its 8.3 GB DiT shard and a VAE copy resident: 17.3 GB of the 24 GB per logical core
before activations. The recipe accepts 4–15 s but only demonstrates 5 s. 10 s fits (peak 18.3 GB allocated); the
limit lies somewhere between 10 and 15 s.
The vLLM port reached 15 s only by swapping weights to host.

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
| `plugin/sglang-neuron-pika-h3-flex.patch` | The change against sglang-neuron. It applies to both the v0.1.0 image's plugin (`20433da`) and GitHub main `4e24326` (their MiniMax-H3 code is identical). Adds `pika_h3_flex.py`, `tools/pika_h3_flex_tree.py` and `tests/test_pika_h3_flex.py` |
| `bench_h3.py` | `DiffGenerator` benchmark (t2va/fl2va, per-stage metrics as JSON) |
| `run_container.sh` | Run the SGLang-Neuron image with devices, models, cache and (optionally) the patched plugin mounted |
| `results/` | Benchmark JSON and frame grids |

## Run it

```bash
# Box: trn2.48xlarge, Ubuntu 26.04 "torch-neuronx 2.14.0" DLAMI (PyTorch Native, no torch_xla).
# deploy/boxsg.sh run '...'
IMAGE=public.ecr.aws/neuron/pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04
docker pull $IMAGE

# Weights: MiniMax-H3 (t2va/fl2va components, ~135 GB) + Pika-H3-Flex (adapter + configs)
B=s3://pika-h3-transfer-933591302813-apse4; export AWS_REGION=ap-southeast-4
s5cmd --numworkers 64 sync "$B/MiniMax-H3/*" /data/models/MiniMax-H3/
s5cmd --numworkers 64 sync "$B/Pika-H3-Flex/*" /data/models/Pika-H3-Flex/

# Patched plugin: the image's own /opt/sglang-neuron/sglang_neuron + the patch (what was tested;
# mounting GitHub main's tree instead would also swap non-MiniMax files, e.g. compile_cache.py)
mkdir -p /data/sglang-neuron && C=$(docker create $IMAGE)
docker cp $C:/opt/sglang-neuron/sglang_neuron /data/sglang-neuron/ && docker rm $C
git -C /data/sglang-neuron init -q && git -C /data/sglang-neuron apply /path/to/plugin/sglang-neuron-pika-h3-flex.patch

# The Pika checkpoint tree (relative symlinks + model_index.json)
python3 /data/sglang-neuron/tools/pika_h3_flex_tree.py --minimax-h3 /data/models/MiniMax-H3 \
  --pika /data/models/Pika-H3-Flex --out /data/models/Pika-H3-Flex-Neuron

# Benchmark (offline DiffGenerator)
PLUGIN_SRC=/data/sglang-neuron ./run_container.sh pika -- \
  python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --runs 5:6,5:6,5:3,5:2
PLUGIN_SRC=/data/sglang-neuron ./run_container.sh pika -- \
  python3 /bench/bench_h3.py --model /models/Pika-H3-Flex-Neuron --task fl2va \
  --keyframe file:///bench/first.png --last-keyframe file:///bench/last.png --runs 5:6,5:6

# Server: same as the MiniMax-H3 recipe with the Pika tree as --model-path
PLUGIN_SRC=/data/sglang-neuron ./run_container.sh pika -- sglang serve --model-type diffusion \
  --model-path /models/Pika-H3-Flex-Neuron --num-gpus 64 --tp-size 8 --warmup-mode request \
  --host 0.0.0.0 --port 30000
```

Unit tests (CPU math, real SGLang shard loaders; need one Neuron device for the imports):

```bash
docker run --rm --device /dev/neuron0 -e NEURON_RT_VISIBLE_CORES=0 -v /data/sglang-neuron:/src -w /src \
  --entrypoint bash $IMAGE -c "pip install -q pytest; PYTHONPATH=/src python3 -m pytest -q tests/test_pika_h3_flex.py"
# 13 passed: LoRA merge == W + B@A on every TP rank; schedule/renoise == diffusers main
```

## Known gaps / next steps

1. **ref2va** (image/audio references, lip-sync) is not ported. SGLang-Neuron's MiniMax-H3
   serves only t2va and fl2va. ref2va needs `transformer_ref/` (not in the S3 mirror), the
   `ref2va` adapter and the ref2va packed layout (`before_denoise.PikaH3FlexRef2VAPrepareLayoutStep`).
2. **15 s**: see *Duration ceiling*. The cheapest fix is to stop replicating the text encoder on
   all 8 CP groups: shard its 50 layers across the CP groups (≈ 0.8 GB/rank instead of 6.5 GB),
   or keep it on one group and broadcast the embeddings.
3. **BF16 merge precision**: merging into BF16 weights loses 12–57% of the adapter update by norm
   (cosine 0.84–0.999 to the exact update, measured per module on blocks 0/25/49). That error is
   ~0.1% of the weight, the same size as BF16 rounding of the base weights. SGLang's CUDA Pika
   path defaults to unmerged LoRA for this reason. Outputs here look clean (see `results/`).
   An unmerged path would cost ~+10% DiT FLOPs and would lose the fused MLP kernel for `ff.net.2`.
4. Pika's `tokenizer/` and `processor/` are a transformers-5 repackaging ("behavior unchanged")
   that the image's transformers does not read. The tree links MiniMax-H3's instead.
