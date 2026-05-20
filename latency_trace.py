#!/usr/bin/env python3
"""Per-iteration CLIP ViT-L/14 vision-encoder forward latency trace."""

import sys

if "--help" in sys.argv or "-h" in sys.argv:
    print("""usage: latency_trace.py [options]

options:
  --iterations N       total iterations (default: 200)
  --cutoff N           iters dropped for steady-state stats (default: 20)
  --resolution N       input size, multiple of 14 (default: 224)
  --batch N            batch size (default: 1)
  --half               use FP16
  --device D           cuda | mps | auto (default: auto)
  --outdir PATH        output directory (default: ./trace_clip)
  --no-show            save plot without opening window
  --cudnn-benchmark    enable torch.backends.cudnn.benchmark
  --compile            wrap model with torch.compile(mode='reduce-overhead')
  --fp8                quantize weights+activations to fp8 (requires --half)
  -h, --help           show this help and exit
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
    p.add_argument("--cudnn-benchmark", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--fp8", action="store_true")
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

    if args.cudnn_benchmark and device == "cuda":
        torch.backends.cudnn.benchmark = True
        print("cudnn.benchmark = True", flush=True)

    if args.fp8:
        import warnings; warnings.filterwarnings("ignore")
        from torchao.quantization import quantize_, Float8DynamicActivationFloat8WeightConfig
        quantize_(visual, Float8DynamicActivationFloat8WeightConfig())
        print("quantized to fp8 (dynamic activation + weight)", flush=True)

    dtype = torch.float16 if args.half else torch.float32
    x = torch.rand(args.batch, 3, args.resolution, args.resolution,
                   dtype=dtype, device=device)

    if args.compile:
        print("compiling (torch.compile reduce-overhead)...", flush=True)
        t0 = time.perf_counter()
        visual = torch.compile(visual, mode="reduce-overhead")
        with torch.inference_mode():
            for _ in range(5):
                sync(device); visual(x); sync(device)
        print(f"compile+warmup in {time.perf_counter() - t0:.1f}s", flush=True)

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
