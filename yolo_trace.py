#!/usr/bin/env python3
"""Trace per-iteration YOLOv5x forward latency on M3 MPS at a fixed
rectangular input size. Records every iteration so first-frame compile
costs are visible; reports the steady-state mean after a chosen cutoff.
"""

import sys

if "--help" in sys.argv or "-h" in sys.argv:
    print("""usage: yolo_trace.py [options]

options:
  --model NAME    yolov5 variant (default: yolov5x)
  --height H      input height, multiple of 32 (default: 384)
  --width W       input width,  multiple of 32 (default: 640)
  --iterations N  total iterations (default: 200)
  --cutoff N      iterations treated as warmup for steady-state mean
                  (default: 20)
  --half          use FP16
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


def main() -> None:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--model", default="yolov5x")
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--cutoff", type=int, default=20)
    p.add_argument("--half", action="store_true")
    p.add_argument("--outdir", type=Path, default=Path("trace_yolo"))
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    for v, n in [(args.height, "height"), (args.width, "width")]:
        if v % 32 != 0:
            raise SystemExit(f"{n}={v} must be a multiple of 32")

    print(f"loading {args.model} (autoshape=False) for {args.height}x{args.width}"
          f"  half={args.half}", flush=True)
    t0 = time.perf_counter()
    model = torch.hub.load(
        "ultralytics/yolov5", args.model,
        autoshape=False, pretrained=True, trust_repo=True,
    )
    model = model.to("mps").eval()
    if args.half:
        model = model.half()
    print(f"loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    dtype = torch.float16 if args.half else torch.float32
    x = torch.rand(1, 3, args.height, args.width, dtype=dtype, device="mps")

    lats: list[float] = []
    with torch.inference_mode():
        for i in range(args.iterations):
            torch.mps.synchronize()
            t = time.perf_counter()
            model(x)
            torch.mps.synchronize()
            dt_ms = (time.perf_counter() - t) * 1000.0
            lats.append(dt_ms)
            if i < 5 or i in (9, 19, 49, 99, 199):
                print(f"  iter {i+1:3d}: {dt_ms:7.2f} ms", flush=True)

    arr = np.asarray(lats)
    steady = arr[args.cutoff:]
    print(f"\n--- summary ({args.iterations} iters, cutoff={args.cutoff}) ---")
    print(f"  iter 1            : {arr[0]:7.2f} ms")
    print(f"  iter 2            : {arr[1]:7.2f} ms")
    print(f"  iter {args.cutoff:<3d}          : {arr[args.cutoff-1]:7.2f} ms")
    print(f"  steady-state mean : {steady.mean():7.2f} ms"
          f"  ({len(steady)} iters)")
    print(f"  steady-state median: {np.median(steady):7.2f} ms")
    print(f"  steady-state min  : {steady.min():7.2f} ms")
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
               linewidth=1.5,
               label=f"steady mean = {steady.mean():.2f} ms")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Forward latency (ms)")
    title_dtype = "fp16" if args.half else "fp32"
    ax.set_title(
        f"{args.model} @ {args.height}x{args.width} {title_dtype}"
        " — per-iteration trace on M3 MPS"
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
