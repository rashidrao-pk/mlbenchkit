# MachineLearningBenchMarkingToolkit

Cross-platform machine-learning benchmarking toolkit to compare **Windows** PCs and **MacBook (Pro/Air)** machines.
It reports **system specs** (CPU cores/frequency, RAM) and runs **lightweight ML-style benchmarks** on:

- **CPU** (always)
- **NVIDIA CUDA GPU** (Windows/Linux, if available)
- **Apple Silicon GPU via MPS** (macOS, if available)

Outputs are saved as JSON files so you can easily compare multiple machines.

## Features

- ✅ Machine specs: hostname, OS, CPU model, cores, CPU freq, RAM totals/available
- ✅ Accelerator info:
  - CUDA: GPU name, total VRAM, compute capability
  - MPS: Apple Silicon (unified memory note)
- ✅ Benchmarks:
  - PyTorch matmul on CPU
  - PyTorch matmul on CUDA/MPS (if available)
  - Optional: scikit-learn RandomForest training benchmark

## Installation

### Minimal
```bash
pip install mlbenchkit
```

### With PyTorch benchmarks
```bash
pip install "mlbenchkit[torch]"
```
### With scikit-learn benchmark

```bash
pip install "mlbenchkit[sklearn]"
```
### Install with Everything

```bash
pip install "mlbenchkit[torch,sklearn]"
```

## How to use it?

```bash
mlbench specs
```

### Run benchmark suite (saves a JSON file):

```bash
mlbench run
```

### Run with sklearn benchmark:
```bash
mlbench run --with-sklearn
```

### Customize workload:
```bash
mlbench run --cpu-N 2048 --gpu-N 4096 --iters 50 --warmup 20 --gpu-dtype float16
```

### GET SPECS
```bash
mlbench specs
mlbench specs --full
mlbench specs --full --disk-size-mb 2048
```

### RUN TEST
```bash
mlbench run --with-sklearn --with-disk
```

### SCORE IT

```bash
mlbench score bench_outputs/mlbench_<hostname>_<timestamp>.json
```

### COMPARE REPORTS FROM MACHINES
```bash
mlbench compare file1.json file2.json file3.json
mlbench compare file1.json file2.json file3.json --out compare_report.json
mlbench compare file1.json file2.json file3.json --baselines baselines.json --weights weights.json
```

