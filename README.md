# gpu-latency-bench

Steady-state single-frame inference latency benchmarks for
**YOLOv5x** and **CLIP ViT-L/14** on the local GPU, with a strict
protocol that makes numbers comparable across machines (CUDA, MPS).

Originally measured on the Apple M3 GPU; the scripts auto-detect CUDA
when available so you can re-run on a discrete GPU and get an
apples-to-apples comparison. See [INSTRUCTIONS.md](INSTRUCTIONS.md) for
the agent-runnable protocol.

## Why this exists

A typical inference benchmark conflates several different things — first-
iteration kernel compilation, NMS / post-processing cost, batched-vs-
single-frame timing, async GPU dispatch (which makes naive
`time.perf_counter()` measurements meaningless on GPUs). This repo
pins those down:

- **Sync-bracketed timing.** Every forward is wrapped with
  `torch.cuda.synchronize()` or `torch.mps.synchronize()` before and
  after `time.perf_counter()`. Without this, you measure dispatch, not
  compute.
- **No script-level warmup discard.** All 200 iterations are recorded;
  the first 20 are dropped at *analysis* time. This makes the cold-start
  cost visible rather than hidden.
- **Raw model forward.** YOLOv5 loaded with `autoshape=False` (no
  letterbox preprocessing, no NMS). CLIP `model.visual` only (no text
  tower, no cosine-sim head). Pure compute.
- **Single-frame and amortized are different.** Reported separately;
  batched throughput numbers are not single-frame latency.

## Headline numbers (Apple M3 GPU, MPS, torch 2.4)

Steady-state, iter 1 excluded:

| Model | Config | iter 1 (cold) | Steady min | Steady mean | Steady p95 |
|---|---|---:|---:|---:|---:|
| YOLOv5x | 384 × 640, fp32 | 283.0 ms | **68.25 ms** | 69.41 ms | 70.56 ms |
| CLIP ViT-L/14 | 224 × 224, fp16 | 143.5 ms | **84.76 ms** | 85.05 ms | 85.30 ms |

Amortized per-image on M3 (CLIP, fp16, 224) saturates by batch 4:
84.9 → 73.0 ms/image, no further gains.

Per-iter traces verify steady state was reached:

![CLIP trace](trace/latency_trace.png)
![YOLOv5x trace](trace_yolo/latency_trace.png)

## Files

- **`latency_trace.py`** — CLIP ViT-L/14 per-iter trace (`--half` for fp16)
- **`yolo_trace.py`** — YOLOv5x per-iter trace at arbitrary rectangular input
- **`benchmark_clip.py`** — CLIP resolution × batch sweep
- **`benchmark_yolov5.py`** — YOLOv5 P5 model × resolution sweep
- **`INSTRUCTIONS.md`** — Self-contained protocol for a Claude agent
  to reproduce on a different GPU box
- **`results/`** — YOLOv5 5-model × 3-resolution sweep (CSV + plots)
- **`results_clip/`** — CLIP ViT-L/14 at 224/336/448 (CSV + plots)
- **`trace/`** — Per-iter CLIP trace (PNG + CSV)
- **`trace_yolo/`** — Per-iter YOLOv5x trace at 384×640 (PNG + CSV)

## Quick start

```bash
pip install --quiet ultralytics open_clip_torch numpy matplotlib seaborn tqdm

# Single-frame steady-state traces (200 iters, drop first 20)
python3 latency_trace.py --iterations 200 --cutoff 20 --half --no-show
python3 yolo_trace.py --model yolov5x --height 384 --width 640 \
    --iterations 200 --cutoff 20 --no-show
```

The scripts auto-detect CUDA → MPS → error.

## Reproducing on another GPU box

Hand [INSTRUCTIONS.md](INSTRUCTIONS.md) to a Claude agent on the target
machine. It is self-contained: protocol rationale, dependency install,
both trace scripts inlined verbatim, run commands, and the report
template the agent should fill in.
