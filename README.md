# gpu-perf-lab

Hand-written CUDA kernels benchmarked against PyTorch.

## SwiGLU

`Y = up * silu(gate)`. The fp32 kernel uses `float4` loads and stores and a grid-stride loop. If a pointer isn't 16-byte aligned, the launcher in `Swiglu.cu` falls back to a scalar kernel.

| File | Purpose |
|---|---|
| `Swiglu.cu` | Standalone kernel and CPU validation |
| `swiglu_ext.py` | Builds the kernel as a PyTorch extension via `load_inline` |
| `swiglu_op.py` | Registers the kernel as `torch.library` custom op `swiglu::forward_fp32` |
| `bench_vs_pytorch.py` | Checks correctness and benchmarks against eager PyTorch |

Run with:

```bash
cd SwiGLU
python bench_vs_pytorch.py
```

### Results: RTX 4060 Laptop GPU, fp32

Each time is the average of 100 iterations after 20 warm-up runs, measured with CUDA events. Bandwidth counts `3 * n * 4` bytes per call: two inputs read and one output written.

| n | torch eager (ms) | custom (ms) | speedup | custom GB/s |
|---|---|---|---|---|
| 65,536 | 0.0213 | 0.0158 | 1.35× | 50 |
| 131,072 | 0.0212 | 0.0159 | 1.33× | 99 |
| 262,144 | 0.0211 | 0.0157 | 1.34× | 200 |
| 524,288 | 0.0215 | 0.0059 | 3.61× | 1058* |
| 1,048,576 | 0.0175 | 0.0096 | 1.82× | 1306* |
| 2,097,152 | 0.0399 | 0.0171 | 2.33× | 1472* |
| 4,194,304 | 0.3506 | 0.2381 | 1.47× | 211 |
| 8,388,608 | 0.8369 | 0.4280 | 1.96× | 235 |
| 16,777,216 | 1.4544 | 0.8458 | 1.72× | 238 |
| 33,554,432 | 2.9071 | 1.7353 | 1.68× | 232 |
| 67,108,864 | 5.8272 | 3.5142 | 1.66× | 229 |

\* At these sizes the inputs and output fit in the GPU's 32 MB L2 cache and stay there between timing runs. These figures measure cache bandwidth, not memory (DRAM) bandwidth.

- **Large tensors:** the kernel holds about 230 GB/s. That's roughly 90% of the GPU's peak memory bandwidth (about 256 GB/s), so the kernel is limited by memory speed, not computation. Eager PyTorch runs two kernels, one for `silu` and one for the multiply, and moves more data, so it reaches about 138 GB/s.
- **Small tensors (≤256K elements):** both versions take 15–20 µs, which is mostly the fixed cost of launching a kernel.
- **Not yet compared:** `torch.compile`, because it failed to import in this environment. A compiled version would merge the two steps into one kernel and be a stronger baseline.
