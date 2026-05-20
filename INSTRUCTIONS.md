# Task: steady-state GPU latency benchmark for YOLOv5x and CLIP ViT-L/14

You are running on a machine with a GPU. Your job is to reproduce a
specific benchmarking protocol that was already executed on an Apple M3
GPU, so that the two sets of numbers can be compared apples-to-apples.

Do not improvise the methodology — follow it exactly, because the whole
point is comparability. Make the scripts run, capture the numbers in
the format specified at the bottom, and report back.

---

## Part 1 — Baseline protocol (M3-comparable)

### Goal

On the local GPU, measure **steady-state single-frame inference latency**
for two models at fixed input sizes:

| Model | Source | Input | Precision | Batch |
|---|---|---|---|---|
| YOLOv5x | `torch.hub.load("ultralytics/yolov5", "yolov5x", autoshape=False, pretrained=True)` | 384 × 640 | fp32 | 1 |
| CLIP ViT-L/14 | `open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", force_image_size=224)` then `.visual` | 224 × 224 | fp16 | 1 |

Report steady-state **min, mean, median, p95, std** in ms, dropping the
first 20 iterations of a 200-iteration trace.

---

### Why the protocol is the way it is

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

### Pre-flight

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

### Run (baseline)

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

### What to report (baseline)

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

### Sanity checks before reporting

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

### Reference numbers (Apple M3 GPU via MPS, for sanity only)

These are what the original run produced. Your numbers on a discrete
GPU should be substantially lower — that's the whole point.

| Model | Config | Steady mean (M3) |
|---|---|---:|
| YOLOv5x | 384 × 640 fp32 | 69.41 ms |
| CLIP ViT-L/14 | 224 × 224 fp16 | 85.05 ms |

---

### Notes / known noise (baseline)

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

---

## Part 2 — Optimized protocol (maximum speed)

This section documents the full optimization stack applied after the
baseline. The goal is minimum latency and maximum FPS — M3 comparability
is no longer the constraint.

### Additional dependencies

```bash
pip install --quiet tensorrt torchao
```

- `tensorrt`: TRT Python bindings. **Version must match** the TRT
  library on the system — do not let pip pick a different version.
  Check with `python3 -c "import tensorrt; print(tensorrt.__version__)"`.
- `torchao`: fp8 dynamic quantization for the PyTorch path.
  Some `.so` extensions may fail to load on mismatched Python versions
  (harmless warnings); the fp8 quantization API still works.

> **TRT version lock.** TRT engines are tied to the exact library
> version that built them. After any `pip install` that touches
> `tensorrt`, verify the version hasn't changed and rebuild any engines
> that were already on disk. Engines built with a different minor version
> will fail to load silently (return `None`) or raise an error.

---

### Optimization stack applied

| Technique | Script flag | Models | Notes |
|---|---|---|---|
| `torch.backends.cudnn.benchmark` | `--cudnn-benchmark` | both | Auto-tunes conv algorithms for fixed input size |
| `torch.compile(mode="default")` | `--compile` | YOLOv5x | `reduce-overhead` (CUDA graphs) breaks YOLOv5 detection head — use `default` |
| `torch.compile(mode="reduce-overhead")` | `--compile` | CLIP | CUDA graphs work fine for ViT |
| Channels-last (NHWC) | `--channels-last` | YOLOv5x | Biggest single PyTorch win; ~1.6× on conv-heavy models |
| fp8 dynamic quantization (torchao) | `--fp8` | CLIP | Requires `--half`; uses `Float8DynamicActivationFloat8WeightConfig` |
| TensorRT FP16 | `yolo_trt.py` / `clip_trt.py` | both | Build from ONNX; best absolute latency for YOLOv5 |
| TensorRT FP8 | `clip_trt_fp8.py` | CLIP | FP8+FP16 flags + entropy calibrator; beats torchao fp8 path |

---

### Run (optimized — PyTorch path)

```bash
# YOLOv5x — fp16 + cudnn.benchmark + torch.compile + channels-last
python3 yolo_trace.py --iterations 200 --cutoff 20 --half \
    --cudnn-benchmark --compile --channels-last \
    --no-show --outdir trace_yolo_opt

# CLIP ViT-L/14 — fp16 + cudnn.benchmark + torch.compile + fp8
python3 latency_trace.py --iterations 200 --cutoff 20 --half \
    --cudnn-benchmark --compile --fp8 \
    --no-show --outdir trace_clip_opt
```

`--compile` triggers a pre-warmup (5 iters outside the timed loop) to
absorb compilation time before the 200-iteration trace begins.

---

### Run (optimized — TensorRT path)

#### Build YOLOv5x TRT FP16 engine

`yolov5x.onnx` is included in the repo (opset 18, static shape
`[1, 3, 384, 640]`). Build once; reuse across runs. Takes ~3–4 min.

```bash
python3 - <<'EOF'
import tensorrt as trt, time
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
parser = trt.OnnxParser(network, logger)
with open("yolov5x.onnx", "rb") as f:
    parser.parse(f.read())
config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.FP16)
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4*(1024**3))
serialized = builder.build_serialized_network(network, config)
with open("yolov5x_fp16.engine", "wb") as f:
    f.write(serialized)
print("done")
EOF
```

#### Build CLIP TRT FP16 engine (export ONNX + build)

```bash
python3 clip_trt.py --no-show   # exports clip_vit_l14.onnx, builds clip_vit_l14_fp16.engine
```

First run exports ONNX (~2 min) then builds the engine (~10 min).
Subsequent runs with `--skip-build` load the cached engine directly.

#### Build CLIP TRT FP8 engine

Requires the ONNX from the previous step. Uses an entropy calibrator
with synthetic random data (fine for latency measurement).

```bash
python3 clip_trt_fp8.py --no-show   # builds clip_vit_l14_fp8.engine
```

#### Run TRT benchmarks

```bash
python3 yolo_trt.py --engine yolov5x_fp16.engine --no-show
python3 clip_trt.py --skip-build --no-show
python3 clip_trt_fp8.py --skip-build --no-show
```

---

### Run (pipeline benchmark)

Runs YOLOv5x → CLIP sequentially per frame using both TRT engines,
reports per-model breakdown, total latency, and effective FPS.

```bash
python3 pipeline_bench.py \
    --yolo-engine yolov5x_fp16.engine \
    --clip-engine clip_vit_l14_fp8.engine \
    --iterations 200 --cutoff 20
```

---

### Results — NVIDIA RTX 500 Ada Generation Laptop GPU (CUDA, torch 2.11.0)

#### Per-model latency (steady-state mean, 180 iters after cutoff=20)

**YOLOv5x (384 × 640):**

| Config | Mean | vs baseline |
|---|---:|---:|
| Baseline fp32, PyTorch | 37.19 ms | 1.0× |
| fp16 + compile + cudnn.benchmark | 17.88 ms | 2.1× |
| fp16 + compile + cudnn.benchmark + channels-last | 11.09 ms | 3.4× |
| TRT fp16 | 9.26 ms | 4.0× |

**CLIP ViT-L/14 (224 × 224):**

| Config | Mean | vs baseline |
|---|---:|---:|
| Baseline fp16, PyTorch | 16.63 ms | 1.0× |
| fp16 + compile + cudnn.benchmark + fp8 (torchao) | 12.78 ms | 1.3× |
| TRT fp16 | 14.43 ms | 1.15× |
| TRT fp8 | 11.15 ms | 1.49× |

#### Full pipeline (YOLOv5x TRT fp16 → CLIP TRT fp8, sequential)

| | YOLOv5x | CLIP | Total |
|---|---:|---:|---:|
| Steady min | 9.00 ms | 11.01 ms | 20.02 ms |
| Steady mean | 9.26 ms | 11.15 ms | 20.41 ms |
| Steady median | 9.29 ms | 11.17 ms | 20.47 ms |
| Steady p95 | 9.43 ms | 11.25 ms | 20.69 ms |
| Steady std | 0.12 ms | 0.07 ms | 0.19 ms |

**Effective FPS: ~49 FPS** (mean), **48.3 FPS** at p95 latency.

---

### Optimization notes and gotchas

- **Channels-last on YOLOv5x.** The detection head (`Detect`) stores 5D
  `grid` and `anchor_grid` buffers that cannot be converted to the
  4D-only channels-last format. The script clears them before calling
  `.to(memory_format=torch.channels_last)` and restores them after.
  The head re-populates the grid on the first forward pass as normal.

- **torch.compile mode for YOLOv5x.** `reduce-overhead` (CUDA graphs)
  fails because the detection head conditionally rebuilds its coordinate
  grid when input shape changes. Use `mode="default"` instead; it still
  applies kernel fusion without graph capture.

- **TRT FP8 calibration API.** `clip_trt_fp8.py` uses `IInt8EntropyCalibrator2`
  with random data to provide scale hints. This API is deprecated in
  TRT 10.1 (superseded by explicit Q/DQ quantization via ModelOpt) but
  still functional. If TRT prints a deprecation warning, it can be ignored.

- **torch-tensorrt not usable here.** The pip wheel requires
  `libcudart.so.13` but this system has CUDA 12.8 (`libcudart.so.12`).
  Build from source against the installed CUDA if needed.

- **TRT engine version lock.** Running `pip install torch-tensorrt`
  downgraded the TRT Python bindings from 10.16 → 10.15 on this system,
  invalidating any engines built before that. Always rebuild engines after
  any pip operation that touches `tensorrt`.

- **TRT dedicated stream.** Pass a non-default `torch.cuda.Stream` to
  `execute_async_v3`. Using the default stream triggers an extra
  `cudaStreamSynchronize` call inside TRT and inflates latency slightly.
