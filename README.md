# Coordinate-Based Image Diffusion - Reconstructs RGB images from pixel coordinates using a single CUDA C++ forward kernel, with a PyTorch baseline for benchmarking.

![Mona Lisa beside its reconstruction over 1,800 training steps](mona_lisa_training.gif)

Left: the original painting. Right: predictions from a CPU reference run of the Fourier-feature MLP.

## Build and run

From the repository root, enter `cuda_renderer/`. The original painting demo still runs from the root. This directory is a standalone RGB version with a second backend.

Use Linux, a CUDA-enabled PyTorch build with T4 support, a matching CUDA toolkit with nvcc, a supported C++17 host compiler, and Ninja. For the T4, use a toolkit that can compile for SM 7.5. The first fused call builds the extension and caches it. In the same Python environment as PyTorch, run:

```bash
cd cuda_renderer
python -m pip install ninja numpy pillow
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
nvcc --version
python check.py
python benchmark.py --batch 4096 --warmup 10 --repeats 50
```

The benchmark runs the checks first. It writes every timing to `results/benchmark.json` and a compact table to `results/table.md`. On a T4, replace the pending GPU benchmark section at the top of the repository README with the contents of that table. Commit the JSON alongside it. Use the actual GPU name when publishing results from another card. A speedup below 1 means the eager model was faster.

## Render a painting

Supply a local image. The example below assumes your original demo has downloaded `mona_lisa.jpg` to the repository root.

```bash
python render.py ../mona_lisa.jpg --backend torch --output reference.png
python render.py ../mona_lisa.jpg --backend fused --output fused.png
```

Both commands fit the painting from scratch. For a direct numerical comparison with identical weights, use `check.py`. It checks RGB outputs, input gradients, and parameter gradients, including a batch ending in a partially filled CUDA block. The training backward pass rebuilds the hidden activations in PyTorch.

## Profile the weight loads

On a machine with Nsight Compute and access to GPU performance counters, run these from the same directory. Each command skips one warm-up launch of the matching kernel. Both variants use identical weights, coordinates, and batch size.

```bash
mkdir -p results
ncu -k 'regex:render_pixels' --launch-skip 1 --launch-count 1 --section SpeedOfLight --section MemoryWorkloadAnalysis -o results/staged python profile.py staged
ncu -k 'regex:render_pixels' --launch-skip 1 --launch-count 1 --section SpeedOfLight --section MemoryWorkloadAnalysis -o results/direct python profile.py direct
ncu --import results/staged.ncu-rep --page details
ncu --import results/direct.ncu-rep --page details
```

Record kernel duration, DRAM bytes read, and DRAM throughput for each variant, with units. Check the Memory Workload Analysis details for cache and global-load activity as well. Weight reuse inside a block can change global loads even if cache hits keep DRAM reads similar. Report the observed direction and keep the two profiler reports with the result. Use the benchmark script for full training-step times.

## Implementation notes

The encoder uses 16 frequencies for each axis, with sine and cosine at each frequency. That gives 64 inputs. Three 128-unit ReLU layers feed a linear RGB output. In the CUDA kernel, one block keeps intermediate features in shared memory and stages 16-by-16 tiles of weights. The direct-load variant uses the same layout and reads weights directly for the comparison.

The implementation follows the tiled matrix multiplication and block synchronization pattern in NVIDIA's [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/). See the [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) for counters and [PyTorch C++ extensions](https://docs.pytorch.org/docs/stable/cpp_extension.html) for the build interface.
