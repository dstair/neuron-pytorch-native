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
