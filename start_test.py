import json
import platform
import socket
import time

import psutil
import cpuinfo
import torch


def bytes_to_gb(x: int) -> float:
    return x / (1024 ** 3)


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_name(device: str):
    if device == "cuda":
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        return props.name
    if device == "mps":
        return "Apple Silicon (MPS)"
    return "CPU"


def sync_device(device: str):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        # MPS has no explicit synchronize; force sync by a blocking transfer
        torch.empty(1, device="mps").cpu()


def bench_matmul(device: str, N: int, dtype, warmup=20, iters=50):
    a = torch.randn((N, N), device=device, dtype=dtype)
    b = torch.randn((N, N), device=device, dtype=dtype)

    for _ in range(warmup):
        _ = a @ b
    sync_device(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a @ b
    sync_device(device)
    t1 = time.perf_counter()

    avg_ms = (t1 - t0) * 1000 / iters

    # FLOPs for GEMM: 2*N^3
    flops = 2 * (N ** 3)
    t_sec = (t1 - t0) / iters
    tflops = (flops / t_sec) / 1e12

    return {"N": N, "dtype": str(dtype).replace("torch.", ""), "avg_ms": avg_ms, "tflops": tflops}


def cpu_details():
    ci = cpuinfo.get_cpu_info()
    freq = psutil.cpu_freq()

    return {
        "cpu_model": ci.get("brand_raw", "Unknown CPU"),
        "cpu_advertised": ci.get("hz_advertised_friendly", None) or ci.get("hz_actual_friendly", "Unknown"),
        "cores_physical": psutil.cpu_count(logical=False),
        "cores_logical": psutil.cpu_count(logical=True),
        "cpu_freq_current_mhz": round(freq.current, 1) if freq else None,
        "cpu_freq_max_mhz": round(freq.max, 1) if (freq and freq.max) else None,
        "cpu_freq_min_mhz": round(freq.min, 1) if (freq and freq.min) else None,
    }


def ram_details():
    vm = psutil.virtual_memory()
    return {
        "ram_total_gb": round(bytes_to_gb(vm.total), 2),
        "ram_available_gb": round(bytes_to_gb(vm.available), 2),
        "ram_used_gb": round(bytes_to_gb(vm.used), 2),
        "ram_percent": vm.percent,
    }


def system_specs():
    specs = {
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()}",
        "os_version": platform.version(),
        "architecture": platform.machine(),
    }
    specs.update(cpu_details())
    specs.update(ram_details())
    return specs


def cuda_gpu_details():
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)

    details = {
        "device_index": idx,
        "name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "vram_total_gb": round(props.total_memory / (1024 ** 3), 2),
        "multi_processor_count": getattr(props, "multi_processor_count", None),
        "max_threads_per_multiprocessor": getattr(props, "max_threads_per_multi_processor", None),
        "max_threads_per_block": getattr(props, "max_threads_per_block", None),
        "warp_size": getattr(props, "warp_size", None),
        "clock_rate_khz": getattr(props, "clock_rate", None),          # may be None on some platforms
        "memory_clock_rate_khz": getattr(props, "memory_clock_rate", None),
        "memory_bus_width_bits": getattr(props, "memory_bus_width", None),
    }

    # runtime memory usage (best-effort)
    details["vram_allocated_gb"] = round(torch.cuda.memory_allocated(idx) / (1024 ** 3), 4)
    details["vram_reserved_gb"] = round(torch.cuda.memory_reserved(idx) / (1024 ** 3), 4)

    return details


def mps_gpu_details():
    # Apple Silicon uses unified memory; VRAM isn't exposed like CUDA.
    # We report MPS availability + note unified memory.
    return {
        "name": "Apple Silicon (MPS)",
        "note": "Apple GPU uses unified memory; dedicated VRAM size is not exposed via PyTorch.",
        "unified_memory_total_gb": None,  # not directly available; use system RAM fields in specs
    }


def main():
    results = {"specs": system_specs()}

    device = pick_device()
    results["accelerator"] = {
        "device": device,
        "name": device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda if hasattr(torch.version, "cuda") else None,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }

    # Add GPU details
    if device == "cuda":
        results["accelerator"]["gpu_details"] = cuda_gpu_details()
    elif device == "mps":
        results["accelerator"]["gpu_details"] = mps_gpu_details()
    else:
        results["accelerator"]["gpu_details"] = {"name": "None (CPU-only)"}

    print("---------------------- Specs ----------------------")
    print(json.dumps(results["specs"], indent=2))

    print("\n---------------------- Accelerator ----------------------")
    print(json.dumps(results["accelerator"], indent=2))

    # Benchmarks
    results["benchmarks"] = {}

    # CPU matmul
    results["benchmarks"]["cpu_matmul"] = bench_matmul("cpu", N=2048, dtype=torch.float32)

    # GPU matmul
    if device in ("cuda", "mps"):
        # for MPS/CUDA, float16 is typical for ML-like speed
        gpu_dtype = torch.float16
        results["benchmarks"]["gpu_matmul"] = bench_matmul(device, N=4096, dtype=gpu_dtype)

        # After benchmark, re-read CUDA mem usage peak (optional)
        if device == "cuda":
            torch.cuda.synchronize()
            results["accelerator"]["gpu_details"]["vram_max_allocated_gb"] = round(
                torch.cuda.max_memory_allocated() / (1024 ** 3), 4
            )
            results["accelerator"]["gpu_details"]["vram_max_reserved_gb"] = round(
                torch.cuda.max_memory_reserved() / (1024 ** 3), 4
            )

    # Save
    out = "benchmark_results.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n---------------------- Benchmarks ----------------------")
    print(json.dumps(results["benchmarks"], indent=2))
    print(f"\nSaved: {out}")

if __name__ == "__main__":
    main()
