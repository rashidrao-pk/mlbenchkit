def _clamp(x, lo=0.0, hi=100.0):
    return max(lo, min(hi, x))


def _score_ratio(value, baseline, cap=100.0):
    """
    Score where higher is better.
    score = 100 * value / baseline, capped.
    """
    if value is None or baseline is None or baseline <= 0:
        return None
    return _clamp(100.0 * (value / baseline), 0.0, cap)


def _score_inverse(seconds, baseline_seconds, cap=100.0):
    """
    Score where lower time is better.
    score = 100 * baseline_time / time, capped.
    """
    if seconds is None or baseline_seconds is None or seconds <= 0 or baseline_seconds <= 0:
        return None
    return _clamp(100.0 * (baseline_seconds / seconds), 0.0, cap)


from typing import Optional, Dict, Any

def compute_scores(
    results_json: Dict[str, Any],
    baselines: Optional[Dict[str, float]] = None,
    weights: Optional[Dict[str, float]] = None,
    ):
    """
    Compute sub-scores and an overall MLBench score from a run JSON.

    baselines: dict controlling normalization:
      {
        "cpu_tflops": 1.0,
        "gpu_tflops": 10.0,
        "disk_read_mb_s": 1000.0,
        "disk_write_mb_s": 1000.0,
        "rf_seconds": 5.0
      }

    weights:
      {"cpu":0.3, "gpu":0.5, "disk":0.1, "ml":0.1}
    """
    if baselines is None:
        baselines = {
            "cpu_tflops": 1.0,
            "gpu_tflops": 10.0,
            "disk_read_mb_s": 1000.0,
            "disk_write_mb_s": 1000.0,
            "rf_seconds": 5.0,
        }

    if weights is None:
        weights = {"cpu": 0.30, "gpu": 0.50, "disk": 0.10, "ml": 0.10}

    # Helper: find benchmark by name
    bms = results_json.get("benchmarks", [])
    def find_bm(name):
        for b in bms:
            if b.get("name") == name:
                return b
        return None

    cpu_mm = find_bm("torch_matmul")  # there may be two; pick cpu one
    cpu_tflops = None
    gpu_tflops = None

    # If you store multiple torch_matmul entries, distinguish by device
    for b in bms:
        if b.get("name") == "torch_matmul" and b.get("device") == "cpu":
            cpu_tflops = b.get("tflops")
        if b.get("name") == "torch_matmul" and b.get("device") in ("cuda", "mps"):
            gpu_tflops = b.get("tflops")

    disk = find_bm("disk_benchmark")
    rf = find_bm("sklearn_rf_train")

    # Subscores
    cpu_score = _score_ratio(cpu_tflops, baselines["cpu_tflops"])
    gpu_score = _score_ratio(gpu_tflops, baselines["gpu_tflops"])

    # Disk: average read/write if available
    disk_score = None
    if disk and ("read_mb_s" in disk or "write_mb_s" in disk):
        r = disk.get("read_mb_s")
        w = disk.get("write_mb_s")
        r_score = _score_ratio(r, baselines["disk_read_mb_s"])
        w_score = _score_ratio(w, baselines["disk_write_mb_s"])
        vals = [v for v in [r_score, w_score] if v is not None]
        disk_score = sum(vals) / len(vals) if vals else None

    ml_score = None
    if rf and "seconds" in rf:
        ml_score = _score_inverse(rf.get("seconds"), baselines["rf_seconds"])

    subs = {
        "cpu": cpu_score,
        "gpu": gpu_score,
        "disk": disk_score,
        "ml": ml_score,
    }

    # Weighted overall with only available subscores
    total_w = 0.0
    total = 0.0
    for k, w in weights.items():
        s = subs.get(k)
        if s is None:
            continue
        total_w += w
        total += w * s

    overall = (total / total_w) if total_w > 0 else None

    return {
        "subscores": subs,
        "weights": weights,
        "baselines": baselines,
        "overall": overall,
        "raw": {
            "cpu_tflops": cpu_tflops,
            "gpu_tflops": gpu_tflops,
            "disk_read_mb_s": disk.get("read_mb_s") if disk else None,
            "disk_write_mb_s": disk.get("write_mb_s") if disk else None,
            "rf_seconds": rf.get("seconds") if rf else None,
        }
    }
