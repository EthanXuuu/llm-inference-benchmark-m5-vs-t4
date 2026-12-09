#!/usr/bin/env python3
"""pd-bench: Deterministically aggregate raw_runs.jsonl into results.csv and summary.csv."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def fmt(val: float | None, digits: int = 3) -> str:
    if val is None:
        return ""
    return f"{val:.{digits}f}"


def compute_stats(values: list[float]) -> tuple[float | None, float | None, float | None, float | None]:
    if not values:
        return None, None, None, None
    med = statistics.median(values)
    vmin = min(values)
    vmax = max(values)
    jitter_pct = ((vmax - vmin) / med * 100.0) if med > 0 else 0.0
    return med, vmin, vmax, jitter_pct


def metal_alloc_mib(record: dict[str, Any]) -> float | None:
    observed = (record.get("server_config") or {}).get("runtime_observed") or {}
    return observed.get("metal_alloc_mib")


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate pd-bench raw_runs.jsonl into CSV tables")
    parser.add_argument("--input", type=Path, required=True, help="Path to results/raw_runs.jsonl")
    parser.add_argument("--results-csv", type=Path, required=True, help="Per-run CSV output")
    parser.add_argument("--summary-csv", type=Path, required=True, help="Per-prompt summary CSV output")
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Overwrite existing output files, including the tracked reference CSVs. Normal "
            "runs must write into a fresh directory; --force is for verification only."
        ),
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    tracked_outputs = {
        (repo_root / rel).resolve()
        for rel in (
            "results/results.csv",
            "results/summary.csv",
            "results/colab-t4/results.csv",
            "results/colab-t4/summary.csv",
        )
    }

    def _check_output(path: Path, what: str) -> None:
        resolved = path.resolve()
        if resolved in tracked_outputs and not args.force:
            raise SystemExit(
                f"Refusing to write tracked reference CSV {path} ({what}); pass --force to override."
            )
        if path.exists() and not args.force:
            raise SystemExit(
                f"Refusing to overwrite existing {what} {path}; choose a fresh path or pass --force."
            )

    if args.results_csv.resolve() == args.summary_csv.resolve():
        raise SystemExit("--results-csv and --summary-csv must point at different files.")
    _check_output(args.results_csv, "results CSV")
    _check_output(args.summary_csv, "summary CSV")

    records: list[dict[str, Any]] = []
    for line in args.input.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))

    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    open_mode = "w" if args.force else "x"

    run_fields = [
        "project",
        "hw",
        "backend",
        "model",
        "quant",
        "prompt_id",
        "category",
        "prompt_len",
        "prompt_tokens_actual",
        "run_id",
        "is_warmup",
        "ttft_ms",
        "server_prompt_ms",
        "gen_tps",
        "gen_tps_client",
        "peak_mem_gb",
        "peak_rss_gb",
        "metal_alloc_gb",
        "lifetime_max_mem_gb",
        "gen_tokens",
        "stop_reason",
        "tokens_cached",
        "swap_before_mb",
        "swap_after_mb",
        "swap_mb",
        "valid",
        "invalid_reasons",
    ]

    with args.results_csv.open(open_mode, newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=run_fields)
        writer.writeheader()
        for r in records:
            mem = r.get("memory", {}) or {}
            metal_mib = metal_alloc_mib(r)
            metal_gb = (metal_mib / 1024.0) if metal_mib is not None else None
            swap_before = r.get("swap_before_mb")
            swap_after = r.get("swap_after_mb")
            swap_vals = [v for v in (swap_before, swap_after) if v is not None]
            swap_mb = max(swap_vals) if swap_vals else None
            writer.writerow(
                {
                    "project": r.get("project", "pd-bench"),
                    "hw": r.get("hw", ""),
                    "backend": r.get("backend", ""),
                    "model": r.get("model", ""),
                    "quant": r.get("quant", ""),
                    "prompt_id": r.get("prompt_id", ""),
                    "category": r.get("category", ""),
                    "prompt_len": r.get("prompt_len_target", ""),
                    "prompt_tokens_actual": r.get("tokens_evaluated", ""),
                    "run_id": r.get("run_id", ""),
                    "is_warmup": str(bool(r.get("is_warmup", False))).lower(),
                    "ttft_ms": fmt(r.get("ttft_ms"), 3),
                    "server_prompt_ms": fmt(r.get("server_prompt_ms"), 3),
                    "gen_tps": fmt(r.get("server_gen_tps"), 3),
                    "gen_tps_client": fmt(r.get("client_gen_tps"), 3),
                    "peak_mem_gb": fmt(mem.get("peak_phys_footprint_gb"), 4),
                    "peak_rss_gb": fmt(mem.get("peak_rss_gb"), 4),
                    "metal_alloc_gb": fmt(metal_gb, 3),
                    "lifetime_max_mem_gb": fmt(mem.get("lifetime_max_phys_footprint_gb"), 4),
                    "gen_tokens": r.get("tokens_predicted", ""),
                    "stop_reason": r.get("stop_reason", ""),
                    "tokens_cached": r.get("tokens_cached", ""),
                    "swap_before_mb": fmt(swap_before, 2),
                    "swap_after_mb": fmt(swap_after, 2),
                    "swap_mb": fmt(swap_mb, 2),
                    "valid": str(bool(r.get("valid", False))).lower(),
                    "invalid_reasons": ";".join(r.get("invalid_reasons", [])),
                }
            )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for r in records:
        if r.get("is_warmup"):
            continue
        pid = r["prompt_id"]
        if pid not in grouped:
            order.append(pid)
        grouped[pid].append(r)

    summary_fields = [
        "project",
        "hw",
        "backend",
        "model",
        "quant",
        "prompt_id",
        "category",
        "prompt_len_target",
        "prompt_tokens_actual",
        "measured_runs",
        "valid_runs",
        "ttft_median_ms",
        "ttft_min_ms",
        "ttft_max_ms",
        "ttft_jitter_pct",
        "server_prompt_median_ms",
        "gen_tps_median",
        "gen_tps_min",
        "gen_tps_max",
        "gen_tps_jitter_pct",
        "gen_tps_client_median",
        "peak_mem_median_gb",
        "peak_mem_min_gb",
        "peak_mem_max_gb",
        "peak_rss_median_gb",
        "metal_alloc_gb",
        "gen_tokens_values",
        "stop_reasons",
        "max_tokens_cached",
        "max_swap_mb",
        "invalid_reasons",
    ]

    summary_rows: list[dict[str, Any]] = []
    for pid in order:
        runs = grouped[pid]
        # A valid measured TTFT is enough for inclusion. Historical rows may omit the
        # event count, and one-token runs have no client decode throughput.
        valid_runs = [
            r
            for r in runs
            if r.get("valid")
            and r.get("ttft_ms") is not None
            and math.isfinite(r["ttft_ms"])
            and r["ttft_ms"] >= 0
            and (r.get("sse_token_count", 1) or 0) > 0
        ]
        first = runs[0]
        ttfts = [r["ttft_ms"] for r in valid_runs]
        srv_prompts = [
            r["server_prompt_ms"] for r in valid_runs if r.get("server_prompt_ms") is not None
        ]
        tps_srv = [r["server_gen_tps"] for r in valid_runs if r.get("server_gen_tps") is not None]
        tps_cli = [r["client_gen_tps"] for r in valid_runs if r.get("client_gen_tps") is not None]
        mems = [
            r["memory"]["peak_phys_footprint_gb"]
            for r in valid_runs
            if (r.get("memory") or {}).get("peak_phys_footprint_gb") is not None
        ]
        rss_vals = [
            r["memory"]["peak_rss_gb"]
            for r in valid_runs
            if (r.get("memory") or {}).get("peak_rss_gb") is not None
        ]
        metal_mib = next(
            (mib for r in valid_runs if (mib := metal_alloc_mib(r)) is not None),
            None,
        )
        metal_gb = (metal_mib / 1024.0) if metal_mib is not None else None
        swaps = [
            v
            for r in valid_runs
            for v in (r.get("swap_before_mb"), r.get("swap_after_mb"))
            if v is not None
        ]
        cached = [r["tokens_cached"] for r in valid_runs if r.get("tokens_cached") is not None]

        ttft_med, ttft_min, ttft_max, ttft_jit = compute_stats(ttfts)
        srv_p_med, _, _, _ = compute_stats(srv_prompts)
        tps_med, tps_min, tps_max, tps_jit = compute_stats(tps_srv)
        tpsc_med, _, _, _ = compute_stats(tps_cli)
        mem_med, mem_min, mem_max, _ = compute_stats(mems)
        rss_med, _, _, _ = compute_stats(rss_vals)

        reasons = sorted({x for r in runs for x in r.get("invalid_reasons", [])})
        row = {
            "project": first.get("project", "pd-bench"),
            "hw": first.get("hw", ""),
            "backend": first.get("backend", ""),
            "model": first.get("model", ""),
            "quant": first.get("quant", ""),
            "prompt_id": pid,
            "category": first.get("category", ""),
            "prompt_len_target": first.get("prompt_len_target", ""),
            "prompt_tokens_actual": ",".join(
                str(r.get("tokens_evaluated", "")) for r in valid_runs
            ),
            "measured_runs": len(runs),
            "valid_runs": len(valid_runs),
            "ttft_median_ms": fmt(ttft_med, 2),
            "ttft_min_ms": fmt(ttft_min, 2),
            "ttft_max_ms": fmt(ttft_max, 2),
            "ttft_jitter_pct": fmt(ttft_jit, 2),
            "server_prompt_median_ms": fmt(srv_p_med, 2),
            "gen_tps_median": fmt(tps_med, 2),
            "gen_tps_min": fmt(tps_min, 2),
            "gen_tps_max": fmt(tps_max, 2),
            "gen_tps_jitter_pct": fmt(tps_jit, 2),
            "gen_tps_client_median": fmt(tpsc_med, 2),
            "peak_mem_median_gb": fmt(mem_med, 3),
            "peak_mem_min_gb": fmt(mem_min, 3),
            "peak_mem_max_gb": fmt(mem_max, 3),
            "peak_rss_median_gb": fmt(rss_med, 3),
            "metal_alloc_gb": fmt(metal_gb, 3),
            "gen_tokens_values": ",".join(str(r.get("tokens_predicted", "")) for r in valid_runs),
            "stop_reasons": ",".join(str(r.get("stop_reason", "")) for r in valid_runs),
            "max_tokens_cached": max(cached) if cached else "",
            "max_swap_mb": fmt(max(swaps), 2) if swaps else "",
            "invalid_reasons": ";".join(reasons),
        }
        summary_rows.append(row)

    with args.summary_csv.open(open_mode, newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n| Prompt | Tokens | TTFT median (min–max) ms | Gen tok/s median (min–max) | Peak Mem GB | Gen Tokens | Stop | Cache | Max Swap MB | Valid |")
    print("|---|---:|---:|---:|---:|---|---|---:|---:|---|")
    for row in summary_rows:
        print(
            f"| {row['prompt_id']} ({row['category']}) | {row['prompt_len_target']} "
            f"| {row['ttft_median_ms']} ({row['ttft_min_ms']}–{row['ttft_max_ms']}) "
            f"| {row['gen_tps_median']} ({row['gen_tps_min']}–{row['gen_tps_max']}) "
            f"| {row['peak_mem_median_gb']} ({row['peak_mem_min_gb']}–{row['peak_mem_max_gb']}) "
            f"| {row['gen_tokens_values']} | {row['stop_reasons']} | {row['max_tokens_cached']} "
            f"| {row['max_swap_mb']} | {row['valid_runs']}/{row['measured_runs']} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
