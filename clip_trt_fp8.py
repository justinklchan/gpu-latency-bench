#!/usr/bin/env python3
"""CLIP ViT-L/14 TRT FP8 latency benchmark. Rebuilds engine with FP8+FP16 flags."""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorrt as trt
import torch

ONNX_PATH = Path("clip_vit_l14.onnx")
ENGINE_PATH = Path("clip_vit_l14_fp8.engine")
INPUT_SHAPE = (1, 3, 224, 224)
N_CALIB_BATCHES = 20


class RandomCalibrator(trt.IInt8EntropyCalibrator2):
    """Synthetic calibrator — uses random data since we only care about latency."""

    def __init__(self, input_shape, n_batches):
        super().__init__()
        self._n_batches = n_batches
        self._current = 0
        self._buf = torch.rand(*input_shape, device="cuda").contiguous()

    def get_batch_size(self):
        return INPUT_SHAPE[0]

    def get_batch(self, names):
        if self._current >= self._n_batches:
            return None
        self._current += 1
        return [self._buf.data_ptr()]

    def read_calibration_cache(self):
        return None

    def write_calibration_cache(self, cache):
        pass


def build_engine() -> None:
    if not ONNX_PATH.exists():
        raise SystemExit(f"ONNX not found: {ONNX_PATH}. Run clip_trt.py first.")

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    parser = trt.OnnxParser(network, logger)
    print("parsing ONNX...", flush=True)
    with open(ONNX_PATH, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"  parse error: {parser.get_error(i)}")
            raise RuntimeError("ONNX parse failed")

    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP8)
    config.set_flag(trt.BuilderFlag.FP16)  # fallback for layers that don't support FP8
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * (1024 ** 3))
    config.int8_calibrator = RandomCalibrator(INPUT_SHAPE, N_CALIB_BATCHES)

    print("building TRT FP8+FP16 engine (5-20 min)...", flush=True)
    serialized = builder.build_serialized_network(network, config)
    with open(ENGINE_PATH, "wb") as f:
        f.write(serialized)
    print(f"built {ENGINE_PATH} ({ENGINE_PATH.stat().st_size // (1024**2)} MB)", flush=True)


def run_benchmark(iterations: int, cutoff: int, outdir: Path, no_show: bool) -> None:
    print(f"cuda device: {torch.cuda.get_device_name(0)}", flush=True)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(ENGINE_PATH, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()

    input_name = engine.get_tensor_name(0)
    output_name = engine.get_tensor_name(1)
    output_shape = tuple(engine.get_tensor_shape(output_name))
    print(f"  input : {input_name} {INPUT_SHAPE}", flush=True)
    print(f"  output: {output_name} {output_shape}", flush=True)

    x = torch.rand(*INPUT_SHAPE, dtype=torch.float16, device="cuda")
    out = torch.empty(*output_shape, dtype=torch.float16, device="cuda")
    context.set_tensor_address(input_name, x.data_ptr())
    context.set_tensor_address(output_name, out.data_ptr())
    cuda_stream = torch.cuda.Stream()

    lats: list[float] = []
    for i in range(iterations):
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
    steady = arr[cutoff:]
    print(f"\n--- CLIP ViT-L/14 TRT FP8 ({iterations} iters, cutoff={cutoff}) ---")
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
    iters_x = np.arange(1, len(arr) + 1)
    ax.plot(iters_x, arr, color=palette[0], linewidth=1.2,
            marker="o", markersize=3, label="per-iter latency")
    ax.axvline(cutoff + 0.5, color=palette[3], linestyle="--",
               linewidth=1.2, label=f"steady-state cutoff = {cutoff}")
    ax.axhline(steady.mean(), color=palette[2], linestyle=":",
               linewidth=1.5, label=f"steady mean = {steady.mean():.2f} ms")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Forward latency (ms)")
    ax.set_title("CLIP ViT-L/14 TRT FP8 @ 224×224 — per-iteration trace on CUDA")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "latency_trace.png", dpi=150)
    np.savetxt(outdir / "latency_trace.csv", arr, fmt="%.4f",
               header="latency_ms_per_iter", comments="")
    print(f"\nwrote: {outdir}/latency_trace.png and .csv")
    if not no_show:
        plt.show()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--cutoff", type=int, default=20)
    p.add_argument("--outdir", type=Path, default=Path("trace_clip_trt_fp8"))
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--skip-build", action="store_true")
    args = p.parse_args()

    if not args.skip_build:
        build_engine()
    elif not ENGINE_PATH.exists():
        raise SystemExit(f"engine not found: {ENGINE_PATH}")

    run_benchmark(args.iterations, args.cutoff, args.outdir, args.no_show)


if __name__ == "__main__":
    main()
