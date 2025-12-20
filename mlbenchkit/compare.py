from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from .score import compute_scores


def _safe_get(d: dict, path: List[str], default=None):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _fmt(x, nd=2):
    if x is None:
        return "N/A"
    if isinstance(x, (int, float)):
        return f"{x:.{nd}f}"
    return str(x)


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compare_files(
    files: List[str],
    baselines: Optional[dict] = None,
    weights: Optional[dict] = None,
) -> Dict[str, Any]:
    rows = []
    for fp in files:
        data = _load_json(fp)
        score = compute_scores(data, baselines=baselines, weights=weights)

        host = _safe_get(data, ["specs", "hostname"], "N/A")
        os_name = _safe_get(data, ["specs", "os"], "N/A")
        cpu = _safe_get(data, ["specs", "cpu_model"], "N/A")
        acc = _safe_get(data, ["accelerator", "name"], "N/A")
        device = _safe_get(data, ["accelerator", "device"], "N/A")

        rows.append({
            "file": fp,
            "name": os.path.basename(fp),
            "hostname": host,
            "os": os_name,
            "cpu": cpu,
            "accelerator": acc,
            "device": device,
            "score": score,  # includes subscores + overall + raw
        })

    # Rank by overall (descending), None goes to bottom
    def sort_key(r):
        ov = r["score"].get("overall")
        return (-ov) if isinstance(ov, (int, float)) else float("inf")

    ranked = sorted(rows, key=sort_key)

    return {
        "ranked": ranked,
        "baselines": baselines,
        "weights": weights,
    }


def print_compare_table(report: Dict[str, Any]) -> None:
    ranked = report["ranked"]

    headers = [
        "Rank", "Hostname", "OS", "Device", "Accelerator",
        "Overall", "CPU", "GPU", "Disk", "ML"
    ]

    # Prepare rows for widths
    table_rows: List[List[str]] = []
    for i, r in enumerate(ranked, start=1):
        subs = r["score"].get("subscores", {}) or {}
        table_rows.append([
            str(i),
            str(r.get("hostname", "N/A"))[:20],
            str(r.get("os", "N/A"))[:18],
            str(r.get("device", "N/A")),
            str(r.get("accelerator", "N/A"))[:24],
            _fmt(r["score"].get("overall")),
            _fmt(subs.get("cpu")),
            _fmt(subs.get("gpu")),
            _fmt(subs.get("disk")),
            _fmt(subs.get("ml")),
        ])

    # Column widths
    cols = list(zip(headers, *table_rows)) if table_rows else [(h,) for h in headers]
    widths = [max(len(str(c)) for c in col) for col in cols]

    def line(sep="-"):
        return sep.join(sep * (w + 2) for w in widths)

    def fmt_row(row: List[str]):
        return " | ".join(f" {cell:<{w}} " for cell, w in zip(row, widths))

    print(fmt_row(headers))
    print(line("-"))

    for row in table_rows:
        print(fmt_row(row))

    print("\nNotes:")
    print("- Scores are normalized to baselines (default or provided). Missing benchmarks show as N/A.")
    print("- Overall is a weighted average of available subscores (CPU/GPU/Disk/ML).")


def save_report(report: Dict[str, Any], out_path: str) -> None:
    # Remove raw loaded benchmark payload to keep report lightweight? keep it for transparency.
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
