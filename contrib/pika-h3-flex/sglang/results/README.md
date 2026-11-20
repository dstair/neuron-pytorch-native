# Results (trn2.48xlarge i-0f2fead61957b77b3, 2026-11-19, SGLang-Neuron v0.1.0 image, TP8×CP8)

| File | Run |
|---|---|
| `minimax_h3_t2va_5s.json` | MiniMax-H3 base t2va 768×1344×124: runs 0/1 at `num_inference_steps=6` (5 DiT forwards; cold then warm), run 2 at 50 (49 forwards) |
| `pika_t2va_5s_6-3-2steps.json` | Pika t2va: 6 steps cold, 6 warm, 3, 2 |
| `pika_fl2va_first_5s.json` | Pika fl2va, first keyframe (frame 0 of the MiniMax 50-step video): cold, warm |
| `pika_fl2va_first_last_5s.json` | Pika fl2va, first + last keyframe: cold, warm |
| `pika_t2va_10s.json` | Pika t2va 768×1344×243 (10 s), 6 steps: cold (41 min, compiles), warm |
| `pika_t2va_15s.json` | Pika t2va 768×1344×362 (15 s): cold, 2nd (one-off DiT recompile after weight parking), 3rd (steady) |
| `pika_t2va_5s_staged_te.json` | Pika t2va 5 s with the CP-pipelined text encoder: same pixels as `pika_t2va_5s_6-3-2steps.json` run 1 |
| `pika_ref2va_video_5s.json` | Pika ref2va, `examples/assets/ref2va/motion.mp4` (with soundtrack) → 5 s: cold, warm |
| `r2v_grid.jpg` | Top: the reference video frames 0/30/60/90/120; bottom: the ref2va output, same frames |
| `pika_15s_grid.jpg` | 15 s output frames 0/120/240/361 |
| `h3_grid.jpg` | MiniMax-H3 frames 0/60/123: top 50 steps, bottom 5 steps |
| `pika_grid.jpg` | Pika t2va frames 0/60/123: rows 6, 3, 2 steps |
| `fl_grid.jpg` | Row 1: keyframe, fl2va(first) frames 0/60/123. Row 2: last keyframe, fl2va(first+last) frames 0/60/123 |

Stage times in the JSON are milliseconds (SGLang request metrics, rank 0). `steps` lists the
per-step DiT+update times. The first step of a cold run includes the compile and NEFF load.

Prompt: "A golden retriever runs along a beach at sunset, waves crashing, the dog barks happily
as seagulls cry overhead", seed 42.
