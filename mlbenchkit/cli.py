import argparse
import json
import os
from datetime import datetime, timezone

from .specs import system_specs, torch_accelerator_details
from .benchmarks import torch_matmul_bench, sklearn_rf_train_bench

# ✅ NEW imports (used for --full)
from .storage import disk_benchmark
from .hwinfo import memory_hardware_details
from .cacheinfo import cpu_cache_details

from .score import compute_scores

###########
from .compare import compare_files, print_compare_table, save_report
###########
# If you store version in __init__.py as __version__ = "0.1.0"
try:
    from . import __version__ as PKG_VERSION
except Exception:
    PKG_VERSION = "N/A"


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _naify_dict(d: dict) -> dict:
    """
    Replace None values with 'N/A' so JSON schema stays consistent.
    """
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = _naify_dict(v)
        elif isinstance(v, list):
            out[k] = v  # keep lists as is (may contain dicts)
        else:
            out[k] = "N/A" if v is None else v
    return out


def _with_required_acc_fields(acc: dict) -> dict:
    """
    Make sure accelerator dict always has all expected keys with N/A.
    """
    required = {
        "device": "none",
        "name": None,
        "torch_version": None,
        "cuda_version": None,
        "cudnn_version": None,
        "device_index": None,
        "compute_capability": None,
        "vram_total_gb": None,
        "multi_processor_count": None,
        "warp_size": None,
        "note": None,
    }
    merged = {**required, **(acc or {})}
    return _naify_dict(merged)


def _pick_torch_device(acc):
    d = (acc or {}).get("device", "none")
    if d in ("cuda", "mps"):
        return d
    return "cpu"


def cmd_specs(args):
    specs = _naify_dict(system_specs())
    acc = _with_required_acc_fields(torch_accelerator_details())

    out = {
        "tool": {"name": "mlbenchkit", "version": PKG_VERSION},
        "timestamp": _utc_now_iso(),
        "specs": specs,
        "accelerator": acc,
    }

    # ✅ --full adds extra best-effort hardware profiling
    if args.full:
        full = {
            "cpu_cache": {"source": "N/A", "caches": "N/A", "error": "N/A"},
            "memory_hardware": {"source": "N/A", "raw": "N/A", "note": "N/A"},
            "disk_benchmark": {"name": "N/A"},
        }

        # CPU cache info (best effort)
        try:
            full["cpu_cache"] = _naify_dict(cpu_cache_details())
            # ensure keys exist
            for k in ("source", "caches", "error"):
                full["cpu_cache"].setdefault(k, "N/A")
        except Exception as e:
            full["cpu_cache"] = {"source": "N/A", "caches": "N/A", "error": str(e)}

        # RAM hardware details (best effort)
        try:
            full["memory_hardware"] = _naify_dict(memory_hardware_details())
            for k in ("source", "raw", "note"):
                full["memory_hardware"].setdefault(k, "N/A")
        except Exception as e:
            full["memory_hardware"] = {"source": "N/A", "raw": "N/A", "note": str(e)}

        # Disk benchmark (optional, can be slow) – only run if requested or full
        try:
            full["disk_benchmark"] = _naify_dict(
                disk_benchmark(
                    file_size_mb=args.disk_size_mb,
                    block_size_kb=args.disk_block_kb,
                    do_fsync=not args.disk_no_fsync,
                    directory=args.disk_dir,
                )
            )
        except Exception as e:
            full["disk_benchmark"] = {"name": "disk_benchmark", "error": str(e)}

        out["full"] = full

    print(json.dumps(out, indent=2))

###############################
def cmd_run(args):
    specs = _naify_dict(system_specs())
    acc = _with_required_acc_fields(torch_accelerator_details())
    device = _pick_torch_device(acc)

    results = {
        "tool": {"name": "mlbenchkit", "version": PKG_VERSION},
        "timestamp": _utc_now_iso(),
        "specs": specs,
        "accelerator": acc,
        "benchmarks": [],
    }

    # Torch benchmarks (if torch installed)
    if acc.get("device") != "none":
        results["benchmarks"].append(
            torch_matmul_bench(N=args.cpu_N, dtype="float32", device="cpu", warmup=args.warmup, iters=args.iters)
        )

        if device in ("cuda", "mps"):
            results["benchmarks"].append(
                torch_matmul_bench(N=args.gpu_N, dtype=args.gpu_dtype, device=device, warmup=args.warmup, iters=args.iters)
            )

    if args.with_sklearn:
        try:
            results["benchmarks"].append(
                sklearn_rf_train_bench(
                    n_samples=args.rf_samples,
                    n_features=args.rf_features,
                    n_estimators=args.rf_estimators,
                    random_state=0,
                )
            )
        except Exception as e:
            results["benchmarks"].append({"name": "sklearn_rf_train", "error": str(e)})
    if args.with_disk:
        try:
            results["benchmarks"].append(
                disk_benchmark(
                file_size_mb=args.disk_size_mb,
                block_size_kb=args.disk_block_kb,
                do_fsync=not args.disk_no_fsync,
                directory=args.disk_dir,
                )
            )
        except Exception as e:
            results["benchmarks"].append({"name": "disk_benchmark", "error": str(e)})

    # Save JSON
    os.makedirs(args.out_dir, exist_ok=True)
    fname = args.out_file
    if not fname:
        host = specs.get("hostname", "machine")
        fname = f"mlbench_{host}_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.json"
    path = os.path.join(args.out_dir, fname)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Saved: {path}")
    print(json.dumps(results["benchmarks"], indent=2))
##################################
def cmd_score(args):
    import json

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    baselines = None
    if args.baselines:
        with open(args.baselines, "r", encoding="utf-8") as f:
            baselines = json.load(f)

    weights = None
    if args.weights:
        with open(args.weights, "r", encoding="utf-8") as f:
            weights = json.load(f)

    s = compute_scores(data, baselines=baselines, weights=weights)
    print(json.dumps(s, indent=2))
######################################
def cmd_compare(args):
    import json

    baselines = None
    if args.baselines:
        with open(args.baselines, "r", encoding="utf-8") as f:
            baselines = json.load(f)

    weights = None
    if args.weights:
        with open(args.weights, "r", encoding="utf-8") as f:
            weights = json.load(f)

    report = compare_files(args.files, baselines=baselines, weights=weights)
    print_compare_table(report)

    if args.out:
        save_report(report, args.out)
        print(f"\nSaved compare report: {args.out}")

############################################
def main():
    p = argparse.ArgumentParser(prog="mlbench", description="Cross-platform ML benchmarking toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_specs = sub.add_parser("specs", help="Print machine specs + accelerator info")
    p_specs.add_argument("--full", action="store_true", help="Include cache/RAM-hardware info and disk benchmark")

    # Disk options for --full
    p_specs.add_argument("--disk-size-mb", type=int, default=1024, help="Disk test file size (MB)")
    p_specs.add_argument("--disk-block-kb", type=int, default=1024, help="Disk IO block size (KB)")
    p_specs.add_argument("--disk-no-fsync", action="store_true", help="Disable fsync (faster but may use OS cache)")
    p_specs.add_argument("--disk-dir", default=None, help="Directory to run disk test in (default temp dir)")
    p_specs.set_defaults(func=cmd_specs)

    p_run = sub.add_parser("run", help="Run benchmark suite and save JSON")
    p_run.add_argument("--out-dir", default="bench_outputs", help="Output directory for JSON results")
    p_run.add_argument("--out-file", default=None, help="Optional output filename (default auto)")
    p_run.add_argument("--warmup", type=int, default=20, help="Warmup iterations for torch benchmarks")
    p_run.add_argument("--iters", type=int, default=50, help="Measured iterations for torch benchmarks")
    p_run.add_argument("--cpu-N", dest="cpu_N", type=int, default=2048, help="CPU matmul matrix size")
    p_run.add_argument("--gpu-N", dest="gpu_N", type=int, default=4096, help="GPU matmul matrix size")
    p_run.add_argument("--gpu-dtype", default="float16", choices=["float16", "float32", "bfloat16"], help="GPU dtype")

    p_run.add_argument("--with-sklearn", action="store_true", help="Also run sklearn RandomForest training benchmark")
    p_run.add_argument("--rf-samples", type=int, default=5000)
    p_run.add_argument("--rf-features", type=int, default=50)
    p_run.add_argument("--rf-estimators", type=int, default=200)

    p_run.add_argument("--with-disk", action="store_true", help="Also run disk read/write benchmark")
    p_run.add_argument("--disk-size-mb", type=int, default=1024)
    p_run.add_argument("--disk-block-kb", type=int, default=1024)
    p_run.add_argument("--disk-no-fsync", action="store_true")
    p_run.add_argument("--disk-dir", default=None)

    p_run.set_defaults(func=cmd_run)

    p_score = sub.add_parser("score", help="Compute MLBench score from a run JSON")
    p_score.add_argument("input", help="Path to mlbench JSON output")
    p_score.add_argument("--baselines", default=None, help="Optional JSON file with baseline values")
    p_score.add_argument("--weights", default=None, help="Optional JSON file with weights")
    p_score.set_defaults(func=cmd_score)

    p_compare = sub.add_parser("compare", help="Compare multiple mlbench run JSON files and rank them")
    p_compare.add_argument("files", nargs="+", help="Paths to mlbench JSON output files")
    p_compare.add_argument("--baselines", default=None, help="Optional JSON file with baseline values")
    p_compare.add_argument("--weights", default=None, help="Optional JSON file with weights")
    p_compare.add_argument("--out", default=None, help="Optional output JSON report path")
    p_compare.set_defaults(func=cmd_compare)




    args = p.parse_args()
    args.func(args)
