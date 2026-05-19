#!/usr/bin/env python3
"""Profile the CLIP ViT-L/14 vision encoder on the Apple M3 GPU via MPS.

Sweeps input resolution (default {224, 336, 448}) on a single ViT-L/14
backbone with OpenAI pretrained weights. Off-native resolutions use
open_clip's positional-embedding interpolation. Profiles model.visual
forward only (no text tower, no projection-head specifics).

MPS timing correctness: every measured iteration is bracketed by
torch.mps.synchronize() since MPS dispatches asynchronously; the first
N iterations are discarded as warmup to absorb lazy kernel compilation.
"""

import sys

if "--help" in sys.argv or "-h" in sys.argv:
    print(
        """usage: benchmark_clip.py [options]

Profile CLIP ViT-L/14 vision encoder across input resolutions on the
Apple M3 GPU (MPS). Measures latency, throughput, peak GPU memory.

options:
  --model NAME             open_clip model name (default: ViT-L-14)
  --pretrained TAG         pretrained tag (default: openai)
  --resolutions R [R ...]  input sizes, multiples of 14 (default: 224 336 448)
  --iterations N           timed iterations per config (default: 50)
  --warmup N               warmup iterations discarded (default: 10)
  --batch N [N ...]        batch size(s) to sweep (default: 1)
  --half                   use FP16 weights and input
  --device D               device: mps | cpu | cuda (default: mps)
  --outdir PATH            output dir for csv + plots (default: ./results_clip)
  --no-show                save plots without opening windows
  -h, --help               show this help and exit

Examples:
  python3 benchmark_clip.py
  python3 benchmark_clip.py --resolutions 224 336 448 672 --iterations 100
  python3 benchmark_clip.py --resolutions 224 --batch 1 4 16 32 64 --half
"""
    )
    sys.exit(0)

import argparse
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import open_clip
import seaborn as sns
import torch
from tqdm import tqdm

DEFAULT_MODEL = "ViT-L-14"
DEFAULT_PRETRAINED = "openai"
DEFAULT_RESOLUTIONS = [224, 336, 448]
PATCH_SIZE = 14


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    p.add_argument("--resolutions", nargs="+", type=int, default=DEFAULT_RESOLUTIONS)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--batch", nargs="+", type=int, default=[1])
    p.add_argument("--half", action="store_true")
    p.add_argument("--device", default="mps")
    p.add_argument("--outdir", type=Path, default=Path("results_clip"))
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
    if device == "mps":
        return torch.mps.driver_allocated_memory() / (1024 ** 2)
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


def load_visual(
    name: str, pretrained: str, image_size: int, device: str, half: bool
) -> torch.nn.Module:
    """Build CLIP at the target resolution, returning just the vision tower.

    open_clip auto-interpolates the pretrained positional embeddings when
    `force_image_size` differs from the checkpoint's native size.
    """
    print(
        f"  loading {name} ({pretrained}) at {image_size}px"
        f"  (pos-embed interpolation if non-native)...",
        flush=True,
    )
    t0 = time.perf_counter()
    model, _, _ = open_clip.create_model_and_transforms(
        name, pretrained=pretrained, force_image_size=image_size,
    )
    visual = model.visual.to(device).eval()
    if half:
        visual = visual.half()
    print(f"  loaded in {time.perf_counter() - t0:.1f}s", flush=True)
    return visual


def time_config(
    visual: torch.nn.Module,
    resolution: int,
    batch: int,
    iterations: int,
    warmup: int,
    device: str,
    half: bool,
    desc: str = "",
) -> tuple[list[float], dict]:
    dtype = torch.float16 if half else torch.float32
    x = torch.rand(batch, 3, resolution, resolution, dtype=dtype, device=device)
    bar_fmt = "    {desc} {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"

    with torch.inference_mode():
        for _ in tqdm(range(warmup), desc=f"{desc} warmup", leave=False,
                      bar_format=bar_fmt):
            visual(x)
            sync(device)

        latencies_ms: list[float] = []
        pbar = tqdm(range(iterations), desc=f"{desc} timed ",
                    leave=False, bar_format=bar_fmt)
        for _ in pbar:
            sync(device)
            t0 = time.perf_counter()
            visual(x)
            sync(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            pbar.set_postfix_str(f"{dt_ms:.1f}ms")

    arr = np.asarray(latencies_ms)
    mean_ms = float(arr.mean())
    return latencies_ms, {
        "latency_mean_ms": mean_ms,
        "latency_median_ms": float(np.median(arr)),
        "latency_p95_ms": float(np.percentile(arr, 95)),
        "latency_std_ms": float(arr.std()),
        "fps": batch * 1000.0 / mean_ms,
        "mps_mem_peak_mb": gpu_memory_mb(device),
    }


def run_benchmark(
    args: argparse.Namespace,
) -> tuple[list[dict], dict[tuple[int, int], list[float]]]:
    for r in args.resolutions:
        if r % PATCH_SIZE != 0:
            raise SystemExit(
                f"resolution {r} is not a multiple of patch size {PATCH_SIZE}"
            )
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS backend not available; pick a different --device")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available; pick a different --device")

    rows: list[dict] = []
    raw: dict[tuple[int, int], list[float]] = {}
    total = len(args.resolutions) * len(args.batch)
    bench_t0 = time.perf_counter()
    cfg_idx = 0

    for res in args.resolutions:
        print(f"\n=== {args.model} @ {res}px ===", flush=True)
        empty_cache(args.device)
        try:
            visual = load_visual(
                args.model, args.pretrained, res, args.device, args.half
            )
        except Exception as e:
            print(f"  load FAILED: {e}", flush=True)
            cfg_idx += len(args.batch)
            continue
        params_m = sum(p.numel() for p in visual.parameters()) / 1e6
        print(f"  visual params: {params_m:.2f}M", flush=True)

        for batch in args.batch:
            cfg_idx += 1
            tag = f"[{cfg_idx}/{total}] {args.model}@{res} b={batch}"
            print(f"  {tag} starting ...", flush=True)
            empty_cache(args.device)
            cfg_t0 = time.perf_counter()
            try:
                lats, m = time_config(
                    visual, res, batch,
                    args.iterations, args.warmup,
                    args.device, args.half, desc=tag,
                )
            except Exception as e:
                print(f"  {tag} FAILED: {e}", flush=True)
                empty_cache(args.device)
                continue
            cfg_dt = time.perf_counter() - cfg_t0
            per_image_ms = m["latency_mean_ms"] / batch
            rows.append({
                "model": args.model, "pretrained": args.pretrained,
                "resolution": res, "batch": batch,
                "params_M": params_m,
                "per_image_ms": per_image_ms,
                **m,
            })
            raw[(res, batch)] = lats
            elapsed = time.perf_counter() - bench_t0
            remaining = elapsed * (total - cfg_idx) / max(cfg_idx, 1)
            print(
                f"  {tag} done in {cfg_dt:5.1f}s | "
                f"mean={m['latency_mean_ms']:7.2f}ms  "
                f"p95={m['latency_p95_ms']:7.2f}ms  "
                f"per_img={per_image_ms:6.2f}ms  "
                f"fps={m['fps']:6.1f}  "
                f"mem={m['mps_mem_peak_mb']:6.0f}MB  "
                f"| total {elapsed:5.0f}s, eta {remaining:5.0f}s",
                flush=True,
            )
        del visual
        empty_cache(args.device)

    print(f"\nbenchmark wall time: {time.perf_counter() - bench_t0:.1f}s", flush=True)
    return rows, raw


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_results(
    rows: list[dict],
    raw: dict[tuple[int, int], list[float]],
    args: argparse.Namespace,
    show: bool,
) -> None:
    if not rows:
        print("(no rows; skipping plots)")
        return
    plt.rcParams["font.family"] = "Helvetica"
    sns.set_palette("deep")
    palette = sns.color_palette("deep")
    hatches = ["///", "\\\\\\", "|||", "---", "+++", "xxx", "..."]

    resolutions = sorted({r["resolution"] for r in rows})
    batches = sorted({r["batch"] for r in rows})
    title_suffix = (
        f" — {args.model} ({args.pretrained})"
        f"{' fp16' if args.half else ' fp32'} on M3 MPS"
    )

    # Pick the primary x-axis: whichever has more than 1 unique value.
    # If both vary, primary = batch, secondary = resolution (one line per res).
    if len(batches) > 1:
        x_field, x_label, x_vals = "batch", "Batch size", batches
        series_field, series_vals = "resolution", resolutions
        series_label = "Resolution"
        series_fmt = lambda v: f"{v}px"
    else:
        x_field, x_label, x_vals = "resolution", "Input resolution (px)", resolutions
        series_field, series_vals = "batch", batches
        series_label = "Batch"
        series_fmt = lambda v: f"b={v}"

    def lookup(x, s, key):
        for r in rows:
            if r[x_field] == x and r[series_field] == s:
                return r[key]
        return None

    line_styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
    markers = ["o", "s", "D", "^", "v"]

    # 1. Per-image latency vs x-axis (mean ± std; p95 dashed)
    fig, ax = plt.subplots(figsize=(8, 5))
    for j, s in enumerate(series_vals):
        means = [lookup(x, s, "per_image_ms") for x in x_vals]
        stds = [
            (lookup(x, s, "latency_std_ms") or 0)
            / (s if x_field == "resolution" else x)
            for x in x_vals
        ]
        p95s = [
            (lookup(x, s, "latency_p95_ms") or 0)
            / (s if x_field == "resolution" else x)
            for x in x_vals
        ]
        # filter out missing points
        keep = [i for i, m in enumerate(means) if m is not None]
        xs_k = [x_vals[i] for i in keep]
        ms_k = [means[i] for i in keep]
        ss_k = [stds[i] for i in keep]
        ps_k = [p95s[i] for i in keep]
        if not xs_k:
            continue
        ax.errorbar(
            xs_k, ms_k, yerr=ss_k,
            label=f"{series_fmt(s)} mean ± std",
            color=palette[j % len(palette)],
            linestyle=line_styles[j % len(line_styles)],
            marker=markers[j % len(markers)],
            linewidth=2, markersize=7, capsize=3,
        )
        ax.plot(
            xs_k, ps_k, label=f"{series_fmt(s)} p95",
            color=palette[j % len(palette)],
            linestyle=":",
            marker=markers[j % len(markers)],
            linewidth=1.4, markersize=5, alpha=0.7,
        )
    ax.set_xlabel(x_label)
    ax.set_ylabel("Per-image latency (ms)")
    ax.set_title(f"CLIP vision per-image latency{title_suffix}")
    ax.set_xticks(x_vals)
    if x_field == "batch":
        ax.set_xscale("log", base=2)
        ax.set_xticks(x_vals)
        ax.set_xticklabels([str(v) for v in x_vals])
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.outdir / "per_image_latency.png", dpi=150)

    # 2. Throughput bars (images/sec) per x
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(x_vals))
    width = 0.8 / max(len(series_vals), 1)
    for j, s in enumerate(series_vals):
        ys = [(lookup(xv, s, "fps") or 0) for xv in x_vals]
        offs = j * width - 0.4 + width / 2
        bars = ax.bar(
            x + offs, ys, width, label=series_fmt(s),
            color=palette[j % len(palette)],
            hatch=hatches[j % len(hatches)],
            edgecolor="black", linewidth=0.8,
        )
        for b, v in zip(bars, ys):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}",
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in x_vals])
    ax.set_xlabel(x_label)
    ax.set_ylabel("Throughput (images/sec)")
    ax.set_title(f"CLIP vision throughput{title_suffix}")
    ax.legend(title=series_label)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(args.outdir / "throughput.png", dpi=150)

    # 3. Peak GPU memory
    fig, ax = plt.subplots(figsize=(8, 5))
    for j, s in enumerate(series_vals):
        ys = [(lookup(xv, s, "mps_mem_peak_mb") or 0) for xv in x_vals]
        ax.plot(
            x_vals, ys, label=series_fmt(s),
            color=palette[j % len(palette)],
            linestyle=line_styles[j % len(line_styles)],
            marker=markers[j % len(markers)],
            linewidth=2, markersize=7,
        )
    ax.set_xlabel(x_label)
    ax.set_ylabel("Driver-allocated GPU memory (MB)")
    ax.set_title(f"Peak MPS memory{title_suffix}")
    if x_field == "batch":
        ax.set_xscale("log", base=2)
    ax.set_xticks(x_vals)
    if x_field == "batch":
        ax.set_xticklabels([str(v) for v in x_vals])
    ax.legend(title=series_label)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.outdir / "memory.png", dpi=150)

    # 4. Per-iteration latency distribution (boxplot) for the primary axis
    if len(series_vals) == 1:
        s = series_vals[0]
        data = [raw[(xv, s)] if x_field == "batch" else raw[(s, xv)]
                if (xv, s) in raw or (s, xv) in raw else []
                for xv in x_vals]
        # Re-lookup correctly:
        data = []
        for xv in x_vals:
            key = (s, xv) if x_field == "batch" else (xv, s)
            if key not in raw:
                # try the other tuple order — defensive
                key = (xv, s) if x_field == "batch" else (s, xv)
            data.append(raw.get(key, []))
        fig, ax = plt.subplots(figsize=(8, 5))
        bp = ax.boxplot(
            data, labels=[str(v) for v in x_vals],
            patch_artist=True, widths=0.5, showfliers=True,
        )
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(palette[i % len(palette)])
            patch.set_hatch(hatches[i % len(hatches)])
            patch.set_edgecolor("black")
        for median in bp["medians"]:
            median.set_color("black")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Per-iteration latency (ms)")
        ax.set_title(f"Latency distribution{title_suffix}")
        ax.grid(True, alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(args.outdir / "latency_distribution.png", dpi=150)

    if show:
        plt.show()


def print_summary(rows: list[dict]) -> None:
    if not rows:
        print("\n(no results)")
        return
    print("\n=== summary ===")
    headers = ["model", "res", "batch", "lat_mean_ms",
               "per_img_ms", "p95_ms", "fps", "mem_MB"]
    print("  ".join(f"{h:>13}" for h in headers))
    for r in rows:
        vals = [
            r["model"], r["resolution"], r["batch"],
            f"{r['latency_mean_ms']:.2f}", f"{r['per_image_ms']:.2f}",
            f"{r['latency_p95_ms']:.2f}", f"{r['fps']:.1f}",
            f"{r['mps_mem_peak_mb']:.0f}",
        ]
        print("  ".join(f"{str(v):>13}" for v in vals))


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    print(f"device: {args.device}  half: {args.half}")
    print(f"model: {args.model} ({args.pretrained})")
    print(f"resolutions: {args.resolutions}")
    print(f"batches: {args.batch}")
    print(f"warmup: {args.warmup}  iterations: {args.iterations}")

    rows, raw = run_benchmark(args)
    write_csv(rows, args.outdir / "results.csv")
    print_summary(rows)
    plot_results(rows, raw, args, show=not args.no_show)
    print(f"\nwrote: {args.outdir}/results.csv and plots in {args.outdir}/")


if __name__ == "__main__":
    main()
