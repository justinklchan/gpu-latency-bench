# Task: steady-state GPU latency benchmark for YOLOv5x and CLIP ViT-L/14

You are running on a machine with a GPU. Your job is to reproduce a
specific benchmarking protocol that was already executed on an Apple M3
GPU, so that the two sets of numbers can be compared apples-to-apples.

Do not improvise the methodology — follow it exactly, because the whole
point is comparability. Make the scripts run, capture the numbers in
the format specified at the bottom, and report back.

---

## Goal

On the local GPU, measure **steady-state single-frame inference latency**
for two models at fixed input sizes:

| Model | Source | Input | Precision | Batch |
|---|---|---|---|---|
| YOLOv5x | `torch.hub.load("ultralytics/yolov5", "yolov5x", autoshape=False, pretrained=True)` | 384 × 640 | fp32 | 1 |
| CLIP ViT-L/14 | `open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", force_image_size=224)` then `.visual` | 224 × 224 | fp16 | 1 |

Report steady-state **min, mean, median, p95, std** in ms, dropping the
first 20 iterations of a 200-iteration trace.

---

## Why the protocol is the way it is

These choices are deliberate. Do not change them — the M3 numbers were
measured the same way and a deviation breaks the comparison.

- **Synchronous timing.** GPUs (CUDA and MPS) dispatch async. Wrap every
  timed forward with `torch.cuda.synchronize()` / `torch.mps.synchronize()`
  before `time.perf_counter()` starts AND after the forward returns.
  Without that you measure dispatch time, not compute.
- **Raw model forward.** YOLOv5 with `autoshape=False` skips letterbox
  preprocessing + NMS. CLIP `model.visual` skips the text tower and
  cosine-sim head. We want pure compute, comparable across machines.
- **No warmup discard at script level.** Record every iteration. Drop
  iters 1–20 *during analysis*. This exposes the first-iter cold-start
  (Metal kernel compile / cuDNN autotune) so we can see and report it.
- **200 iterations.** Enough for tight p95 (~3 sigma) and to surface any
  thermal drift on long runs.
- **`torch.inference_mode()`.** Disables autograd bookkeeping; closer to
  deployment.
- **Synthetic random input.** Same shape, same dtype, same device.
  Removes preprocessing/decoding variance.

---

## Pre-flight

```bash
python3 -c "import torch; print('torch', torch.__version__); \
print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''); \
print('mps', torch.backends.mps.is_available())"
```

If neither `cuda` nor `mps` is True, stop and report — the protocol
requires a GPU.

Install dependencies (skip torch if a CUDA-matched build is already
present):

```bash
pip install --quiet ultralytics open_clip_torch numpy matplotlib seaborn tqdm
```

`ultralytics` is required because the modern `ultralytics/yolov5` hubconf
imports from it. `open_clip_torch>=2.20` works.

---

## Files to create

Write these two files verbatim. They auto-detect `cuda` (preferred) or
`mps`, otherwise exit.

### `latency_trace.py` — CLIP ViT-L/14 trace

```python
#!/usr/bin/env python3
"""Per-iteration CLIP ViT-L/14 vision-encoder forward latency trace."""

import sys

if "--help" in sys.argv or "-h" in sys.argv:
    print("""usage: latency_trace.py [options]

options:
  --iterations N   total iterations (default: 200)
  --cutoff N       iters dropped for steady-state stats (default: 20)
  --resolution N   input size, multiple of 14 (default: 224)
  --batch N        batch size (default: 1)
  --half           use FP16
  --device D       cuda | mps | auto (default: auto)
  --outdir PATH    output directory (default: ./trace_clip)
  --no-show        save plot without opening window
  -h, --help       show this help and exit
""")
    sys.exit(0)

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import open_clip
import seaborn as sns
import torch


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    raise SystemExit("no GPU available (cuda or mps)")


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def main() -> None:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--cutoff", type=int, default=20)
    p.add_argument("--resolution", type=int, default=224)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--half", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--outdir", type=Path, default=Path("trace_clip"))
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    device = pick_device(args.device)
    print(f"device: {device}  half: {args.half}  batch: {args.batch}"
          f"  resolution: {args.resolution}", flush=True)
    if device == "cuda":
        print(f"  cuda device: {torch.cuda.get_device_name(0)}", flush=True)

    print("loading ViT-L-14 (openai)...", flush=True)
    t0 = time.perf_counter()
    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="openai", force_image_size=args.resolution,
    )
    visual = model.visual.to(device).eval()
    if args.half:
        visual = visual.half()
    print(f"loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    dtype = torch.float16 if args.half else torch.float32
    x = torch.rand(args.batch, 3, args.resolution, args.resolution,
                   dtype=dtype, device=device)

    lats: list[float] = []
    with torch.inference_mode():
        for i in range(args.iterations):
            sync(device)
            t = time.perf_counter()
            visual(x)
            sync(device)
            dt_ms = (time.perf_counter() - t) * 1000.0
            lats.append(dt_ms)
            if i < 5 or i in (9, 19, 49, 99, 199):
                print(f"  iter {i+1:3d}: {dt_ms:7.2f} ms", flush=True)

    arr = np.asarray(lats)
    steady = arr[args.cutoff:]
    print(f"\n--- summary ({args.iterations} iters, cutoff={args.cutoff}) ---")
    print(f"  iter 1            : {arr[0]:7.2f} ms")
    print(f"  iter 2            : {arr[1]:7.2f} ms")
    print(f"  steady-state min  : {steady.min():7.2f} ms")
    print(f"  steady-state mean : {steady.mean():7.2f} ms  ({len(steady)} iters)")
    print(f"  steady-state median: {np.median(steady):7.2f} ms")
    print(f"  steady-state p95  : {np.percentile(steady, 95):7.2f} ms")
    print(f"  steady-state std  : {steady.std():7.2f} ms")
    print(f"  first-frame extra : {arr[0] - steady.mean():+7.2f} ms"
          f"  ({(arr[0]/steady.mean() - 1)*100:+5.1f}%)")

    plt.rcParams["font.family"] = "Helvetica"
    sns.set_palette("deep")
    palette = sns.color_palette("deep")
    fig, ax = plt.subplots(figsize=(9, 5))
    iters = np.arange(1, len(arr) + 1)
    ax.plot(iters, arr, color=palette[0], linewidth=1.2,
            marker="o", markersize=3, label="per-iter latency")
    ax.axvline(args.cutoff + 0.5, color=palette[3], linestyle="--",
               linewidth=1.2, label=f"steady-state cutoff = {args.cutoff}")
    ax.axhline(steady.mean(), color=palette[2], linestyle=":",
               linewidth=1.5, label=f"steady mean = {steady.mean():.2f} ms")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Forward latency (ms)")
    dtype_str = "fp16" if args.half else "fp32"
    ax.set_title(
        f"CLIP ViT-L/14 @ {args.resolution}px {dtype_str} batch={args.batch}"
        f" — per-iteration trace on {device.upper()}"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.outdir / "latency_trace.png", dpi=150)
    np.savetxt(args.outdir / "latency_trace.csv", arr, fmt="%.4f",
               header="latency_ms_per_iter", comments="")
    print(f"\nwrote: {args.outdir}/latency_trace.png and .csv")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
```

### `yolo_trace.py` — YOLOv5x trace

```python
#!/usr/bin/env python3
"""Per-iteration YOLOv5x forward latency trace at fixed rectangular input."""

import sys

if "--help" in sys.argv or "-h" in sys.argv:
    print("""usage: yolo_trace.py [options]

options:
  --model NAME    yolov5 variant (default: yolov5x)
  --height H      input height, multiple of 32 (default: 384)
  --width W       input width,  multiple of 32 (default: 640)
  --iterations N  total iterations (default: 200)
  --cutoff N      iters dropped for steady-state stats (default: 20)
  --half          use FP16
  --device D      cuda | mps | auto (default: auto)
  --outdir PATH   output directory (default: ./trace_yolo)
  --no-show       save plot without opening window
  -h, --help      show this help and exit
""")
    sys.exit(0)

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    raise SystemExit("no GPU available (cuda or mps)")


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def main() -> None:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--model", default="yolov5x")
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--cutoff", type=int, default=20)
    p.add_argument("--half", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--outdir", type=Path, default=Path("trace_yolo"))
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    for v, n in [(args.height, "height"), (args.width, "width")]:
        if v % 32 != 0:
            raise SystemExit(f"{n}={v} must be a multiple of 32")

    device = pick_device(args.device)
    print(f"device: {device}  half: {args.half}"
          f"  input: {args.height}x{args.width}", flush=True)
    if device == "cuda":
        print(f"  cuda device: {torch.cuda.get_device_name(0)}", flush=True)

    print(f"loading {args.model} (autoshape=False)...", flush=True)
    t0 = time.perf_counter()
    model = torch.hub.load(
        "ultralytics/yolov5", args.model,
        autoshape=False, pretrained=True, trust_repo=True,
    )
    model = model.to(device).eval()
    if args.half:
        model = model.half()
    print(f"loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    dtype = torch.float16 if args.half else torch.float32
    x = torch.rand(1, 3, args.height, args.width, dtype=dtype, device=device)

    lats: list[float] = []
    with torch.inference_mode():
        for i in range(args.iterations):
            sync(device)
            t = time.perf_counter()
            model(x)
            sync(device)
            dt_ms = (time.perf_counter() - t) * 1000.0
            lats.append(dt_ms)
            if i < 5 or i in (9, 19, 49, 99, 199):
                print(f"  iter {i+1:3d}: {dt_ms:7.2f} ms", flush=True)

    arr = np.asarray(lats)
    steady = arr[args.cutoff:]
    print(f"\n--- summary ({args.iterations} iters, cutoff={args.cutoff}) ---")
    print(f"  iter 1            : {arr[0]:7.2f} ms")
    print(f"  iter 2            : {arr[1]:7.2f} ms")
    print(f"  steady-state min  : {steady.min():7.2f} ms")
    print(f"  steady-state mean : {steady.mean():7.2f} ms  ({len(steady)} iters)")
    print(f"  steady-state median: {np.median(steady):7.2f} ms")
    print(f"  steady-state p95  : {np.percentile(steady, 95):7.2f} ms")
    print(f"  steady-state std  : {steady.std():7.2f} ms")
    print(f"  first-frame extra : {arr[0] - steady.mean():+7.2f} ms"
          f"  ({(arr[0]/steady.mean() - 1)*100:+5.1f}%)")

    plt.rcParams["font.family"] = "Helvetica"
    sns.set_palette("deep")
    palette = sns.color_palette("deep")
    fig, ax = plt.subplots(figsize=(9, 5))
    iters = np.arange(1, len(arr) + 1)
    ax.plot(iters, arr, color=palette[0], linewidth=1.2,
            marker="o", markersize=3, label="per-iter latency")
    ax.axvline(args.cutoff + 0.5, color=palette[3], linestyle="--",
               linewidth=1.2, label=f"steady-state cutoff = {args.cutoff}")
    ax.axhline(steady.mean(), color=palette[2], linestyle=":",
               linewidth=1.5, label=f"steady mean = {steady.mean():.2f} ms")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Forward latency (ms)")
    dtype_str = "fp16" if args.half else "fp32"
    ax.set_title(
        f"{args.model} @ {args.height}x{args.width} {dtype_str}"
        f" — per-iteration trace on {device.upper()}"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.outdir / "latency_trace.png", dpi=150)
    np.savetxt(args.outdir / "latency_trace.csv", arr, fmt="%.4f",
               header="latency_ms_per_iter", comments="")
    print(f"\nwrote: {args.outdir}/latency_trace.png and .csv")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
```

---

## Run

```bash
# CLIP ViT-L/14 — 224x224 fp16 batch 1
python3 latency_trace.py --iterations 200 --cutoff 20 --half --no-show

# YOLOv5x — 384x640 fp32 batch 1
python3 yolo_trace.py --model yolov5x --height 384 --width 640 \
    --iterations 200 --cutoff 20 --no-show
```

Each run takes a few minutes on a modern GPU (CLIP is heavier per-iter
than YOLOv5x at these sizes). First run also downloads weights:
- CLIP ViT-L/14 OpenAI safetensors: ~1.7 GB into `~/.cache/huggingface/hub`
- YOLOv5x: ~170 MB into `~/.cache/torch/hub`

---

## What to report

After both runs finish, produce a single markdown summary that copies the
template below verbatim, filling in the captured numbers and the GPU
identification. Also attach (or quote inline) the two trace PNGs.

```
### Steady-state GPU latency — <GPU NAME> (<cuda/mps>, torch <ver>)

| Model | Config | iter 1 (cold) | Steady min | Steady mean | Steady median | Steady p95 | Steady std |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLOv5x | 384 × 640, fp32 | __ ms | __ ms | __ ms | __ ms | __ ms | __ ms |
| CLIP ViT-L/14 | 224 × 224, fp16 | __ ms | __ ms | __ ms | __ ms | __ ms | __ ms |

First-frame overhead:
- YOLOv5x: + __ ms
- CLIP ViT-L/14: + __ ms

Plots: trace_yolo/latency_trace.png, trace_clip/latency_trace.png
```

---

## Sanity checks before reporting

1. **Iter 1 should be a clear outlier.** If iter 1 is similar to iters
   2–200, something is off (maybe you didn't wrap with sync, or the
   model wasn't actually moved to the GPU — verify by printing
   `next(model.parameters()).device`).
2. **Steady-state std should be small.** Expect <5% of the mean on a
   datacenter GPU. If it's huge or trends upward, the GPU might be
   thermal-throttling or another process is contending; rerun and note.
3. **iter 2 ≈ steady-state mean.** If iter 2 is also an outlier, your
   warmup is incomplete — bump `--cutoff` to 30 and rerun.
4. **GPU memory headroom.** ViT-L/14 fp16 single-image is ~700 MB of
   weights plus a few hundred MB activations; YOLOv5x is similar. Any
   GPU with ≥ 4 GB free should be fine.

---

## Reference numbers (Apple M3 GPU via MPS, for sanity only)

These are what the original run produced. Your numbers on a discrete
GPU should be substantially lower — that's the whole point.

| Model | Config | Steady mean (M3) |
|---|---|---:|
| YOLOv5x | 384 × 640 fp32 | 69.41 ms |
| CLIP ViT-L/14 | 224 × 224 fp16 | 85.05 ms |

---

## Notes / known noise

- **YOLOv5 hub harmless errors.** The yolov5 hubconf runs an internal
  `check_requirements` step that may print pip `ParserSyntaxError` /
  `urllib3` warnings on some Python versions. They do not affect the
  model load — only act on them if the load itself fails.
- **open_clip `QuickGELU` mismatch warning.** Benign for inference
  timing; the warning concerns activation behavior for accuracy parity
  with the original CLIP, not perf.
- **Don't pip-install a different torch.** If the host already has a
  CUDA-matched torch wheel, leave it alone — installing the generic
  `torch` package can silently downgrade to a CPU-only build.
