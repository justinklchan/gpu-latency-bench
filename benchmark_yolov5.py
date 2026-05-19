#!/usr/bin/env python3
"""Profile YOLOv5 P5 models on the Apple M3 GPU via PyTorch MPS.

Sweeps {yolov5n, yolov5s, yolov5m, yolov5l, yolov5x} x {320, 640, 1280}
on synthetic input. Measures latency (mean/median/p95/std), throughput
(FPS), and peak driver-allocated GPU memory. Uses the raw DetectionModel
forward (no AutoShape, no NMS) so numbers reflect pure compute.

MPS timing correctness: every measured iteration is bracketed by
torch.mps.synchronize() since MPS dispatches asynchronously; the first
N iterations are discarded as warmup to absorb lazy kernel compilation.
"""

import sys

if "--help" in sys.argv or "-h" in sys.argv:
    print(
        """usage: benchmark_yolov5.py [options]

Profile YOLOv5 P5 models across input resolutions on the Apple GPU (MPS).
Measures latency, throughput, and peak GPU memory.

options:
  --models M [M ...]       models to profile
                           (default: yolov5n yolov5s yolov5m yolov5l yolov5x)
  --resolutions R [R ...]  input sizes (multiples of 32) (default: 320 640 1280)
  --iterations N           timed iterations per config (default: 50)
  --warmup N               warmup iterations discarded (default: 10)
  --batch N                batch size (default: 1)
  --half                   use FP16 weights and input (MPS FP16 can be flaky)
  --device D               device: mps | cpu | cuda (default: mps)
  --outdir PATH            output directory for csv + plots (default: ./results)
  --no-show                save plots without opening windows
  -h, --help               show this help and exit

Examples:
  python3 benchmark_yolov5.py
  python3 benchmark_yolov5.py --models yolov5n yolov5s --batch 4
  python3 benchmark_yolov5.py --resolutions 320 640 --iterations 100
"""
    )
    sys.exit(0)

import argparse
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from tqdm import tqdm

DEFAULT_MODELS = ["yolov5n", "yolov5s", "yolov5m", "yolov5l", "yolov5x"]
DEFAULT_RESOLUTIONS = [320, 640, 1280]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--resolutions", nargs="+", type=int, default=DEFAULT_RESOLUTIONS)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--half", action="store_true")
    p.add_argument("--device", default="mps")
    p.add_argument("--outdir", type=Path, default=Path("results"))
    p.add_argument("--no-show", action="store_true")
    return p.parse_args()


def sync(device: str) -> None:
    """Block until queued GPU work completes. Critical for MPS/CUDA timing."""
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def empty_cache(device: str) -> None:
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


def gpu_memory_mb(device: str) -> float:
    """Peak/driver-allocated GPU memory in MB; 0 for CPU."""
    if device == "mps":
        return torch.mps.driver_allocated_memory() / (1024 ** 2)
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


def load_model(name: str, device: str, half: bool) -> torch.nn.Module:
    """Load a raw YOLOv5 DetectionModel (no AutoShape, no NMS)."""
    print(f"  loading {name} (downloads weights/repo on first run)...", flush=True)
    t0 = time.perf_counter()
    model = torch.hub.load(
        "ultralytics/yolov5",
        name,
        autoshape=False,
        pretrained=True,
        trust_repo=True,
    )
    model = model.to(device).eval()
    if half:
        model = model.half()
    print(f"  loaded in {time.perf_counter() - t0:.1f}s", flush=True)
    return model


def time_config(
    model: torch.nn.Module,
    resolution: int,
    batch: int,
    iterations: int,
    warmup: int,
    device: str,
    half: bool,
    desc: str = "",
) -> dict:
    dtype = torch.float16 if half else torch.float32
    x = torch.rand(batch, 3, resolution, resolution, dtype=dtype, device=device)

    bar_fmt = "    {desc} {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"

    with torch.inference_mode():
        for _ in tqdm(range(warmup), desc=f"{desc} warmup", leave=False,
                      bar_format=bar_fmt):
            model(x)
            sync(device)

        latencies_ms: list[float] = []
        pbar = tqdm(range(iterations), desc=f"{desc} timed ",
                    leave=False, bar_format=bar_fmt)
        for _ in pbar:
            sync(device)
            t0 = time.perf_counter()
            model(x)
            sync(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            pbar.set_postfix_str(f"{dt_ms:.1f}ms")

    arr = np.asarray(latencies_ms)
    mean_ms = float(arr.mean())
    return {
        "latency_mean_ms": mean_ms,
        "latency_median_ms": float(np.median(arr)),
        "latency_p95_ms": float(np.percentile(arr, 95)),
        "latency_std_ms": float(arr.std()),
        "fps": batch * 1000.0 / mean_ms,
        "mps_mem_peak_mb": gpu_memory_mb(device),
    }


def model_params_m(model: torch.nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def run_benchmark(args: argparse.Namespace) -> list[dict]:
    for r in args.resolutions:
        if r % 32 != 0:
            raise SystemExit(f"resolution {r} is not a multiple of 32 (P5 stride)")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS backend not available; pick a different --device")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available; pick a different --device")

    total_configs = len(args.models) * len(args.resolutions)
    cfg_idx = 0
    bench_t0 = time.perf_counter()

    rows: list[dict] = []
    for name in args.models:
        print(f"\n=== {name} ===", flush=True)
        empty_cache(args.device)
        try:
            model = load_model(name, args.device, args.half)
        except Exception as e:
            print(f"  load FAILED: {e}", flush=True)
            cfg_idx += len(args.resolutions)
            continue
        params_m = model_params_m(model)
        print(f"  params: {params_m:.2f}M", flush=True)

        for res in args.resolutions:
            cfg_idx += 1
            tag = f"[{cfg_idx}/{total_configs}] {name}@{res}"
            print(f"  {tag} starting ...", flush=True)
            empty_cache(args.device)
            cfg_t0 = time.perf_counter()
            try:
                m = time_config(
                    model, res, args.batch,
                    args.iterations, args.warmup,
                    args.device, args.half,
                    desc=tag,
                )
            except Exception as e:
                print(f"  {tag} FAILED: {e}", flush=True)
                continue
            cfg_dt = time.perf_counter() - cfg_t0
            row = {"model": name, "resolution": res, "params_M": params_m, **m}
            rows.append(row)
            elapsed = time.perf_counter() - bench_t0
            remaining = elapsed * (total_configs - cfg_idx) / max(cfg_idx, 1)
            print(
                f"  {tag} done in {cfg_dt:5.1f}s | "
                f"mean={m['latency_mean_ms']:7.2f}ms  "
                f"p95={m['latency_p95_ms']:7.2f}ms  "
                f"fps={m['fps']:6.1f}  "
                f"mem={m['mps_mem_peak_mb']:6.0f}MB  "
                f"| total {elapsed:5.0f}s, eta {remaining:5.0f}s",
                flush=True,
            )
        del model
        empty_cache(args.device)

    print(f"\nbenchmark wall time: {time.perf_counter() - bench_t0:.1f}s", flush=True)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _ordered_models(rows: list[dict]) -> list[str]:
    seen = {r["model"] for r in rows}
    ordered = [m for m in DEFAULT_MODELS if m in seen]
    extras = sorted(m for m in seen if m not in DEFAULT_MODELS)
    return ordered + extras


def plot_results(rows: list[dict], outdir: Path, show: bool) -> None:
    if not rows:
        print("(no rows; skipping plots)")
        return
    plt.rcParams["font.family"] = "Helvetica"
    sns.set_palette("deep")
    palette = sns.color_palette("deep")

    models = _ordered_models(rows)
    resolutions = sorted({r["resolution"] for r in rows})

    line_styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
    markers = ["o", "s", "D", "^", "v"]
    hatches = ["///", "\\\\\\", "|||", "---", "+++", "xxx", "..."]

    by_model = {
        m: sorted([r for r in rows if r["model"] == m], key=lambda r: r["resolution"])
        for m in models
    }

    # 1. Latency vs resolution, one line per model
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, m in enumerate(models):
        xs = [r["resolution"] for r in by_model[m]]
        ys = [r["latency_mean_ms"] for r in by_model[m]]
        errs = [r["latency_std_ms"] for r in by_model[m]]
        ax.errorbar(
            xs, ys, yerr=errs, label=m,
            color=palette[i % len(palette)],
            linestyle=line_styles[i % len(line_styles)],
            marker=markers[i % len(markers)],
            linewidth=1.8, markersize=7, capsize=3,
        )
    ax.set_xlabel("Input resolution (px)")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("YOLOv5 inference latency on Apple M3 GPU (MPS)")
    ax.set_xticks(resolutions)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "latency_vs_resolution.png", dpi=150)

    # 2. FPS grouped bars: one group per model, one bar per resolution
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(models))
    width = 0.8 / max(len(resolutions), 1)
    for j, res in enumerate(resolutions):
        ys = [
            next((r["fps"] for r in rows if r["model"] == m and r["resolution"] == res), 0.0)
            for m in models
        ]
        ax.bar(
            x + j * width - 0.4 + width / 2, ys, width,
            label=f"{res}px",
            color=palette[j % len(palette)],
            hatch=hatches[j % len(hatches)],
            edgecolor="black", linewidth=0.8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Throughput (FPS, batch 1)")
    ax.set_title("YOLOv5 throughput on Apple M3 GPU (MPS)")
    ax.legend(title="Resolution")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(outdir / "fps_by_model.png", dpi=150)

    # 3. Latency vs params (Pareto), one line per resolution
    fig, ax = plt.subplots(figsize=(8, 5))
    for j, res in enumerate(resolutions):
        pts = sorted(
            [(r["params_M"], r["latency_mean_ms"], r["model"])
             for r in rows if r["resolution"] == res]
        )
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(
            xs, ys, label=f"{res}px",
            color=palette[j % len(palette)],
            linestyle=line_styles[j % len(line_styles)],
            marker=markers[j % len(markers)],
            linewidth=1.8, markersize=8,
        )
        for px, py, name in pts:
            ax.annotate(name, (px, py), textcoords="offset points",
                        xytext=(5, 5), fontsize=8)
    ax.set_xlabel("Parameters (M)")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Model capacity vs latency (Pareto)")
    ax.legend(title="Resolution")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "latency_vs_params.png", dpi=150)

    # 4. Peak GPU memory vs resolution per model
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, m in enumerate(models):
        xs = [r["resolution"] for r in by_model[m]]
        ys = [r["mps_mem_peak_mb"] for r in by_model[m]]
        ax.plot(
            xs, ys, label=m,
            color=palette[i % len(palette)],
            linestyle=line_styles[i % len(line_styles)],
            marker=markers[i % len(markers)],
            linewidth=1.8, markersize=7,
        )
    ax.set_xlabel("Input resolution (px)")
    ax.set_ylabel("Driver-allocated GPU memory (MB)")
    ax.set_title("Peak MPS memory after warmup")
    ax.set_xticks(resolutions)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "memory_vs_resolution.png", dpi=150)

    if show:
        plt.show()


def print_summary(rows: list[dict]) -> None:
    if not rows:
        print("\n(no results)")
        return
    print("\n=== summary ===")
    headers = ["model", "res", "params_M", "lat_mean_ms", "p95_ms", "fps", "mem_MB"]
    print("  ".join(f"{h:>12}" for h in headers))
    for r in rows:
        vals = [
            r["model"], r["resolution"], f"{r['params_M']:.2f}",
            f"{r['latency_mean_ms']:.2f}", f"{r['latency_p95_ms']:.2f}",
            f"{r['fps']:.1f}", f"{r['mps_mem_peak_mb']:.0f}",
        ]
        print("  ".join(f"{str(v):>12}" for v in vals))


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f"device: {args.device}  half: {args.half}  batch: {args.batch}")
    print(f"models: {args.models}")
    print(f"resolutions: {args.resolutions}")
    print(f"warmup: {args.warmup}  iterations: {args.iterations}")

    rows = run_benchmark(args)
    write_csv(rows, args.outdir / "results.csv")
    print_summary(rows)
    plot_results(rows, args.outdir, show=not args.no_show)
    print(f"\nwrote: {args.outdir}/results.csv and 4 plots in {args.outdir}/")


if __name__ == "__main__":
    main()
