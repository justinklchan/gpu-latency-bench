#!/usr/bin/env python3
"""CLIP ViT-L/14 TRT fp16 latency trace. Exports ONNX and builds engine on first run."""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorrt as trt
import torch

ONNX_PATH = Path("clip_vit_l14.onnx")
ENGINE_PATH = Path("clip_vit_l14_fp16.engine")
INPUT_SHAPE = (1, 3, 224, 224)


def export_onnx() -> None:
    import open_clip
    print("loading ViT-L-14 for ONNX export...", flush=True)
    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="openai", force_image_size=224,
    )
    visual = model.visual.eval()
    x = torch.rand(*INPUT_SHAPE)
    print("exporting to ONNX (this takes ~2 min)...", flush=True)
    with torch.no_grad():
        torch.onnx.export(
            visual, x, str(ONNX_PATH),
            opset_version=17,
            input_names=["images"],
            output_names=["features"],
            do_constant_folding=True,
        )
    print(f"exported {ONNX_PATH} ({ONNX_PATH.stat().st_size // (1024**2)} MB)", flush=True)


def build_engine() -> None:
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
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * (1024 ** 3))
    print("building TRT FP16 engine (this takes 5-15 min)...", flush=True)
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
    print(f"  input:  {input_name} {INPUT_SHAPE}", flush=True)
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
    print(f"\n--- CLIP ViT-L/14 TRT fp16 ({iterations} iters, cutoff={cutoff}) ---")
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
    ax.axvline(cutoff + 0.5, color=palette[3], linestyle="--",
               linewidth=1.2, label=f"steady-state cutoff = {cutoff}")
    ax.axhline(steady.mean(), color=palette[2], linestyle=":",
               linewidth=1.5, label=f"steady mean = {steady.mean():.2f} ms")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Forward latency (ms)")
    ax.set_title("CLIP ViT-L/14 TRT fp16 @ 224×224 — per-iteration trace on CUDA")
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
    p.add_argument("--outdir", type=Path, default=Path("trace_clip_trt"))
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--skip-build", action="store_true",
                   help="skip export+build, use existing engine")
    args = p.parse_args()

    if not args.skip_build:
        if not ONNX_PATH.exists():
            export_onnx()
        if not ENGINE_PATH.exists():
            build_engine()
    elif not ENGINE_PATH.exists():
        raise SystemExit(f"engine not found: {ENGINE_PATH}")

    run_benchmark(args.iterations, args.cutoff, args.outdir, args.no_show)


if __name__ == "__main__":
    main()
