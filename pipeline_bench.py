#!/usr/bin/env python3
"""End-to-end pipeline latency: YOLOv5x → CLIP ViT-L/14, sequential per frame."""

import argparse
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch


def load_engine(path: Path, logger: trt.Logger):
    runtime = trt.Runtime(logger)
    with open(path, "rb") as f:
        return runtime.deserialize_cuda_engine(f.read())


def make_buffers(engine, dtype_override=None):
    """Return (input_tensor, output_tensor, input_name, output_name)."""
    input_name = engine.get_tensor_name(0)
    output_name = engine.get_tensor_name(1)
    in_shape = tuple(engine.get_tensor_shape(input_name))
    out_shape = tuple(engine.get_tensor_shape(output_name))
    trt_dtype = engine.get_tensor_dtype(input_name)
    dtype = dtype_override or (torch.float16 if trt_dtype == trt.DataType.HALF else torch.float32)
    x = torch.rand(*in_shape, dtype=dtype, device="cuda")
    out = torch.empty(*out_shape, dtype=dtype, device="cuda")
    return x, out, input_name, output_name


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--yolo-engine", type=Path, default=Path("yolov5x.engine"),
                   help="YOLOv5x TRT engine (fp16)")
    p.add_argument("--clip-engine", type=Path, default=Path("clip_vit_l14_fp8.engine"),
                   help="CLIP TRT engine (fp8 or fp16)")
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--cutoff", type=int, default=20)
    args = p.parse_args()

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"YOLOv5 engine : {args.yolo_engine}")
    print(f"CLIP engine   : {args.clip_engine}")
    print()

    logger = trt.Logger(trt.Logger.ERROR)  # silence warnings during bench

    yolo_engine = load_engine(args.yolo_engine, logger)
    clip_engine = load_engine(args.clip_engine, logger)
    yolo_ctx = yolo_engine.create_execution_context()
    clip_ctx = clip_engine.create_execution_context()

    yolo_x, yolo_out, yn_in, yn_out = make_buffers(yolo_engine)
    clip_x, clip_out, cn_in, cn_out = make_buffers(clip_engine)

    yolo_ctx.set_tensor_address(yn_in, yolo_x.data_ptr())
    yolo_ctx.set_tensor_address(yn_out, yolo_out.data_ptr())
    clip_ctx.set_tensor_address(cn_in, clip_x.data_ptr())
    clip_ctx.set_tensor_address(cn_out, clip_out.data_ptr())

    stream = torch.cuda.Stream()

    yolo_lats, clip_lats, total_lats = [], [], []

    for i in range(args.iterations):
        # --- YOLOv5 ---
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.cuda.stream(stream):
            yolo_ctx.execute_async_v3(stream.cuda_stream)
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        # --- CLIP ---
        with torch.cuda.stream(stream):
            clip_ctx.execute_async_v3(stream.cuda_stream)
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        yolo_ms = (t1 - t0) * 1000.0
        clip_ms = (t2 - t1) * 1000.0
        total_ms = (t2 - t0) * 1000.0

        yolo_lats.append(yolo_ms)
        clip_lats.append(clip_ms)
        total_lats.append(total_ms)

        if i < 5 or i in (9, 19, 49, 99, 199):
            print(f"  iter {i+1:3d}:  yolo {yolo_ms:6.2f} ms  clip {clip_ms:6.2f} ms"
                  f"  total {total_ms:6.2f} ms  ({1000/total_ms:.1f} FPS)")

    yolo_arr = np.asarray(yolo_lats)[args.cutoff:]
    clip_arr  = np.asarray(clip_lats)[args.cutoff:]
    total_arr = np.asarray(total_lats)[args.cutoff:]

    print(f"\n{'─'*62}")
    print(f"{'Pipeline benchmark':^62}")
    print(f"{'─'*62}")
    print(f"  {'':25} {'YOLOv5x':>10}  {'CLIP':>10}  {'Total':>10}")
    print(f"  {'─'*25} {'─'*10}  {'─'*10}  {'─'*10}")
    print(f"  {'Steady min':25} {yolo_arr.min():9.2f}ms {clip_arr.min():9.2f}ms {total_arr.min():9.2f}ms")
    print(f"  {'Steady mean':25} {yolo_arr.mean():9.2f}ms {clip_arr.mean():9.2f}ms {total_arr.mean():9.2f}ms")
    print(f"  {'Steady median':25} {np.median(yolo_arr):9.2f}ms {np.median(clip_arr):9.2f}ms {np.median(total_arr):9.2f}ms")
    print(f"  {'Steady p95':25} {np.percentile(yolo_arr,95):9.2f}ms {np.percentile(clip_arr,95):9.2f}ms {np.percentile(total_arr,95):9.2f}ms")
    print(f"  {'Steady std':25} {yolo_arr.std():9.2f}ms {clip_arr.std():9.2f}ms {total_arr.std():9.2f}ms")
    print(f"{'─'*62}")
    mean_fps   = 1000.0 / total_arr.mean()
    median_fps = 1000.0 / np.median(total_arr)
    p5_fps     = 1000.0 / np.percentile(total_arr, 95)  # worst-case FPS (p95 latency)
    print(f"  {'Effective FPS (mean)':25} {mean_fps:>10.1f} FPS")
    print(f"  {'Effective FPS (median)':25} {median_fps:>10.1f} FPS")
    print(f"  {'Effective FPS (p95 lat)':25} {p5_fps:>10.1f} FPS")
    print(f"{'─'*62}")
    print(f"  Config: {args.yolo_engine.name} + {args.clip_engine.name}")
    print(f"  Iters : {args.iterations} total, first {args.cutoff} dropped")


if __name__ == "__main__":
    main()
