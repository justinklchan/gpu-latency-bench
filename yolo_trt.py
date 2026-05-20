#!/usr/bin/env python3
"""YOLOv5x TRT fp16 latency trace using pre-built engine."""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorrt as trt
import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--engine", type=Path, default=Path("yolov5x.engine"))
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--cutoff", type=int, default=20)
    p.add_argument("--outdir", type=Path, default=Path("trace_yolo_trt"))
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f"cuda device: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"loading engine: {args.engine}", flush=True)

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(args.engine, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()

    input_name = engine.get_tensor_name(0)
    output_name = engine.get_tensor_name(1)
    input_shape = tuple(engine.get_tensor_shape(input_name))
    output_shape = tuple(engine.get_tensor_shape(output_name))
    input_dtype = engine.get_tensor_dtype(input_name)
    print(f"  input  {input_name}: {input_shape} {input_dtype}", flush=True)
    print(f"  output {output_name}: {output_shape}", flush=True)

    torch_dtype = torch.float16 if input_dtype == trt.DataType.HALF else torch.float32
    x = torch.rand(*input_shape, dtype=torch_dtype, device="cuda")
    out = torch.empty(*output_shape, dtype=torch_dtype, device="cuda")

    context.set_tensor_address(input_name, x.data_ptr())
    context.set_tensor_address(output_name, out.data_ptr())
    cuda_stream = torch.cuda.Stream()

    lats: list[float] = []
    for i in range(args.iterations):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.cuda.stream(cuda_stream):
            context.execute_async_v3(cuda_stream.cuda_stream)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t) * 1000.0
        lats.append(dt_ms)
        if i < 5 or i in (9, 19, 49, 99, 199):
            print(f"  iter {i+1:3d}: {dt_ms:7.2f} ms", flush=True)

    arr = np.asarray(lats)
    steady = arr[args.cutoff:]
    print(f"\n--- YOLOv5x TRT fp16 ({args.iterations} iters, cutoff={args.cutoff}) ---")
    print(f"  iter 1             : {arr[0]:7.2f} ms")
    print(f"  iter 2             : {arr[1]:7.2f} ms")
    print(f"  steady-state min   : {steady.min():7.2f} ms")
    print(f"  steady-state mean  : {steady.mean():7.2f} ms  ({len(steady)} iters)")
    print(f"  steady-state median: {np.median(steady):7.2f} ms")
    print(f"  steady-state p95   : {np.percentile(steady, 95):7.2f} ms")
    print(f"  steady-state std   : {steady.std():7.2f} ms")
    print(f"  first-frame extra  : {arr[0] - steady.mean():+7.2f} ms"
          f"  ({(arr[0]/steady.mean() - 1)*100:+5.1f}%)")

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
    ax.set_title(f"YOLOv5x TRT fp16 @ 384×640 — per-iteration trace on CUDA")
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
