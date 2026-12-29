import argparse
import copy
import json
from pathlib import Path
from statistics import median

import torch
from check import check
from model import Renderer


def measure(step, repeats, warmup):
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        step()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if min(args.batch, args.repeats, args.warmup) < 1:
        parser.error("Batch size, repeats and warm-up must be positive")
    error = check()
    torch.manual_seed(7)
    xy = torch.rand(args.batch, 2, device="cuda")
    target = torch.rand(args.batch, 3, device="cuda")
    initial = Renderer().cuda()
    rows = {}
    for mode in ["Inference", "Training step"]:
        rows[mode] = {}
        for backend in ["torch", "fused"]:
            model = copy.deepcopy(initial)
            optimizer = torch.optim.Adam(model.parameters())

            def step():
                if mode == "Inference":
                    with torch.no_grad():
                        model(xy, backend)
                    return
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.mse_loss(model(xy, backend), target)
                loss.backward()
                optimizer.step()

            rows[mode][backend] = measure(step, args.repeats, args.warmup)
    gpu = torch.cuda.get_device_name()
    report = {"gpu": gpu, "torch": str(torch.__version__), "cuda": torch.version.cuda,
              "dtype": "float32", "batch": args.batch, "warmup": args.warmup,
              "repeats": args.repeats, "max_abs_rgb_error": error, "samples_ms": rows}
    lines = ["### GPU benchmark", "",
             f"{gpu} · FP32 · {args.batch:,} coordinates per batch · PyTorch {torch.__version__} · CUDA {torch.version.cuda}",
             "", "| Workload | Eager PyTorch | Fused forward | Speedup |",
             "|---|---:|---:|---:|"]
    for mode, samples in rows.items():
        baseline, fused = (median(samples[b]) for b in ("torch", "fused"))
        lines.append(f"| {mode} | {baseline:.3f} ms | {fused:.3f} ms | {baseline / fused:.2f}× |")
    lines.extend(["", f"Median of {args.repeats} batches after {args.warmup} warm-ups. "
                  f"Max absolute RGB error across parity cases: {error:.3g}.",
                  "Training includes MSE loss, backward, and Adam. The fused path recomputes the forward pass in PyTorch for backward.",
                  "The timing loop uses synthetic GPU-resident inputs and excludes image loading and rendering to disk.",
                  "", "[Raw samples](cuda_renderer/results/benchmark.json)"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    summary = "\n".join(lines) + "\n"
    (args.out / "table.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
