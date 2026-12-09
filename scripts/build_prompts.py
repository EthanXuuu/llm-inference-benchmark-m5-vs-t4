#!/usr/bin/env python3
"""pd-bench: Build and hash-lock exact-length (128 / 1024 / 4096 token) prompts using llama-tokenize."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def tokenize_count(llama_tokenize: Path, model_path: Path, text: str) -> int:
    """Return exact token count (including model default BOS) via llama-tokenize --ids."""
    proc = subprocess.run(
        [str(llama_tokenize), "-m", str(model_path), "--stdin", "--ids"],
        input=text,
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout.strip()
    start = out.rfind("[")
    end = out.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise RuntimeError(f"Unexpected llama-tokenize output: {out[:200]}")
    ids = json.loads(out[start : end + 1])
    return len(ids)


def adjust_to_exact_tokens(
    llama_tokenize: Path,
    model_path: Path,
    prefix: str,
    body_units: list[str],
    suffix: str,
    target: int,
    joiner: str = "\n\n",
) -> tuple[str, int]:
    """Assemble prefix + body + suffix and tune to exact target token count."""
    # Start with enough body units to meet or exceed target
    chosen: list[str] = []
    idx = 0
    while True:
        candidate = prefix + (joiner.join(chosen) if chosen else "") + suffix
        cnt = tokenize_count(llama_tokenize, model_path, candidate)
        if cnt >= target:
            break
        chosen.append(body_units[idx % len(body_units)])
        idx += 1

    # Remove last unit if we overshot, then binary-search words in that unit
    if cnt > target and chosen:
        overflow_unit = chosen.pop()
        base_body = joiner.join(chosen)
        sep = joiner if chosen else ""
        words = overflow_unit.split(" ")
        lo, hi = 0, len(words)
        best_k = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            part = " ".join(words[:mid])
            cand = prefix + base_body + (sep + part if part else "") + suffix
            c = tokenize_count(llama_tokenize, model_path, cand)
            if c <= target:
                best_k = mid
                lo = mid + 1
            else:
                hi = mid - 1
        part = " ".join(words[:best_k])
        text = prefix + base_body + (sep + part if part else "") + suffix
    else:
        text = prefix + joiner.join(chosen) + suffix

    # Fine-tune exact remaining delta (typically 0..5 tokens) using clean single-token filler words inside body
    cur = tokenize_count(llama_tokenize, model_path, text)
    if cur < target:
        body_part = text[: len(text) - len(suffix)]
        # Insert clean context words right before suffix
        pad_tokens = [
            " Note:",
            " keep",
            " analysis",
            " concrete",
            " and",
            " quantitative",
            " across",
            " all",
            " sections",
            " without",
            " omitting",
            " edge",
            " cases.",
        ]
        # Build a clean padding string one word at a time
        pad = ""
        p_idx = 0
        while cur < target:
            w = pad_tokens[p_idx % len(pad_tokens)]
            cand_pad = pad + w
            cand_cnt = tokenize_count(llama_tokenize, model_path, body_part + cand_pad + suffix)
            if cand_cnt <= target:
                pad = cand_pad
                cur = cand_cnt
                p_idx += 1
            else:
                # Try single-token safe words
                fitted = False
                for single in (" a", " in", " of", " to", " for", " on", " by", "."):
                    c2 = tokenize_count(llama_tokenize, model_path, body_part + pad + single + suffix)
                    if c2 <= target:
                        pad += single
                        cur = c2
                        fitted = True
                        break
                if not fitted:
                    break
        text = body_part + pad + suffix

    # If still off by >0 due to BPE merge, trim characters from end of body_part until <= target then re-pad
    cur = tokenize_count(llama_tokenize, model_path, text)
    if cur != target:
        raise RuntimeError(f"Failed to hit exact token target {target}: got {cur}")
    return text, cur


QA_PREFIX = (
    "You are a senior systems engineer writing a comprehensive technical reference note. "
    "Answer the following question in deep, structured detail with at least 600 words, covering "
    "hardware mechanics, mathematical formulas, and concrete numerical examples across multiple numbered sections.\n\n"
    "Question: Explain the performance differences between the prefill phase and the autoregressive decode phase "
    "of transformer LLM inference. Specifically cover:\n"
)

QA_UNITS = [
    "1. Arithmetic intensity (FLOPs per byte) of batched matrix multiplication during prefill versus matrix-vector multiplication during single-request decode.",
    "2. How KV cache size scales with sequence length, layer count, hidden dimension, grouped-query attention (GQA), and precision (FP16 vs Q8_0).",
    "3. Why unified memory architectures on Apple Silicon behave differently from discrete HBM2 GPUs under memory-bandwidth pressure and memory allocation limits.",
    "4. Practical measurement pitfalls in local LLM benchmarking, including prompt cache reuse, early EOS stopping, swap thrashing, and warmup effects.",
]

QA_SUFFIX = "\n\nProvide a thorough, multi-section technical answer starting with Section 1:\n"


SUMMARY_PREFIX = (
    "You are an inference infrastructure architect. Read the technical design document below carefully and write "
    "an exhaustive, structured engineering summary of at least 600 words organized into five numbered sections: "
    "(1) System Architecture, (2) Prefill vs Decode Bottlenecks, (3) Memory & KV Cache Management, "
    "(4) Quantization & Determinism Controls, and (5) Benchmark Methodology & Validity Gates.\n\n"
    "--- BEGIN TECHNICAL DOCUMENT ---\n"
)

SUMMARY_UNITS = [
    (
        "Section A — Serving Execution Model: Modern autoregressive language model serving splits each request "
        "into two distinct phases. During prefill, all input prompt tokens are processed in parallel through the "
        "transformer stack, turning linear projections into dense GEMM operations with high arithmetic intensity. "
        "During decode, tokens are generated sequentially one step at a time per active sequence; at batch size 1, "
        "each linear layer becomes a GEMV operation that must stream the entire model weight matrix from memory "
        "for a single token, making latency strongly sensitive to effective memory bandwidth rather than peak "
        "matrix-multiply throughput."
    ),
    (
        "Section B — KV Cache Footprint and Context Scaling: Every attention layer caches key and value tensors "
        "for previously processed tokens so subsequent decode steps avoid recomputing past projections. With "
        "grouped-query attention (GQA), the number of key-value heads is reduced relative to query heads, lowering "
        "KV memory growth per token, yet long context windows such as 8192 tokens still require hundreds of "
        "megabytes to multiple gigabytes depending on layer count, head dimension, and KV storage dtype (FP16, "
        "BF16, or quantized KV). Sliding-window attention layers bound local KV growth, while global attention "
        "layers grow linearly across the full context window."
    ),
    (
        "Section C — Unified Memory vs Discrete VRAM: On Apple Silicon machines with 16 GB of unified memory, "
        "the operating system, background processes, Metal compute buffers, model weights, and KV cache share a "
        "single physical memory pool. When total resident and wired allocations approach physical capacity, macOS "
        "compresses inactive pages and spills anonymous pages to SSD swap. Even moderate swap activity introduces "
        "severe tail latency jitter and invalidates hardware-level inference measurements. Verifying zero swap "
        "via sysctl vm.swapusage and sampling process physical footprint via libproc rusage counters provides "
        "auditable proof that weights and activations stayed resident in memory."
    ),
    (
        "Section D — Quantization Trade-offs: Four-bit block-wise quantization formats such as Q4_K_M compress "
        "12-billion-parameter models from roughly 24 GB in BF16 down to approximately 7.1 to 7.7 GB on disk. "
        "This reduction both fits comfortably inside 16 GB unified memory with full GPU layer offload and cuts "
        "the bytes transferred per decode token by roughly three- to four-fold. However, quantization alters "
        "dequantization kernel overhead, numerical precision, and attention dynamics, so cross-hardware comparisons "
        "must pin the exact GGUF file SHA-256 hash, repository revision, and inference engine commit SHA."
    ),
    (
        "Section E — Measurement Hygiene and Validity Gates: Reliable single-request end-to-end benchmarks "
        "separate model loading from request execution, discard an explicit warmup pass, and collect multiple "
        "measured iterations summarized by median and min-max range rather than unsupported tail percentiles "
        "when sample count is small. Client-side TTFT should be recorded with a monotonic clock over loopback "
        "from request dispatch to the first non-empty streamed token, cross-checked against server-reported "
        "prompt evaluation time. Prompt caching must be disabled both at the server level and per request, and "
        "verified by checking tokens_cached == 0 on every run. Fixed-length decode measurements must verify "
        "that the target token count was reached via length limit rather than premature EOS termination."
    ),
    (
        "Section F — Reproducibility and Audit Trail: Every benchmark publication should expose version-controlled "
        "scripts, SHA-256-locked prompt files, exact server CLI arguments, observed GPU layer offload logs, "
        "per-run raw JSONL records with SSE timestamps, and a deterministic aggregation script that regenerates "
        "summary CSV tables without manual editing. Invalid runs caused by swap usage, thermal throttling, "
        "truncation, or cache hits must remain visible in the raw log and be flagged transparently rather than "
        "silently filtered out."
    ),
]

SUMMARY_SUFFIX = "\n--- END TECHNICAL DOCUMENT ---\n\nNow write the comprehensive five-section technical summary:\n"


CODE_PREFIX = (
    "You are a principal performance engineer reviewing a Python inference benchmark and KV-cache simulator. "
    "Analyze the code below thoroughly and write a detailed review of at least 600 words covering: "
    "(1) Correctness bugs and subtle edge cases, (2) Timing and memory accounting flaws, "
    "(3) Algorithmic and data-structure bottlenecks, and (4) A clean refactored design with concrete code.\n\n"
    "```python\n"
)

CODE_UNITS = [
    '''from dataclasses import dataclass, field
import math
import time
from typing import Dict, List, Optional, Tuple


@dataclass
class BlockSlot:
    block_id: int
    tokens: List[int] = field(default_factory=list)
    ref_count: int = 0
    last_access_ns: int = 0
    pinned: bool = False


class NaiveBlockPool:
    """Fixed-size KV block pool with linear free-list scan and naive LRU eviction."""

    def __init__(self, num_blocks: int, block_size: int = 16) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.blocks: List[BlockSlot] = [BlockSlot(block_id=i) for i in range(num_blocks)]
        self.prefix_index: Dict[Tuple[int, ...], int] = {}

    def allocate(self, prefix_key: Optional[Tuple[int, ...]] = None) -> BlockSlot:
        if prefix_key is not None and prefix_key in self.prefix_index:
            slot = self.blocks[self.prefix_index[prefix_key]]
            slot.ref_count += 1
            slot.last_access_ns = time.time_ns()
            return slot
        for slot in self.blocks:
            if slot.ref_count == 0 and not slot.tokens:
                slot.ref_count = 1
                slot.last_access_ns = time.time_ns()
                if prefix_key is not None:
                    self.prefix_index[prefix_key] = slot.block_id
                return slot
        victim = self._evict_lru()
        victim.tokens.clear()
        victim.ref_count = 1
        victim.last_access_ns = time.time_ns()
        return victim

    def _evict_lru(self) -> BlockSlot:
        candidates = [b for b in self.blocks if b.ref_count == 0 and not b.pinned]
        if not candidates:
            raise MemoryError("KV cache exhausted: no evictable blocks available")
        candidates.sort(key=lambda b: b.last_access_ns)
        return candidates[0]

    def release(self, block_id: int) -> None:
        slot = self.blocks[block_id]
        if slot.ref_count > 0:
            slot.ref_count -= 1''',
    '''@dataclass
class SequenceState:
    seq_id: str
    prompt_tokens: List[int]
    max_new_tokens: int
    generated: List[int] = field(default_factory=list)
    block_ids: List[int] = field(default_factory=list)
    prefill_done: bool = False
    arrival_wall_s: float = field(default_factory=time.time)
    first_token_wall_s: Optional[float] = None
    finish_wall_s: Optional[float] = None
    finish_reason: Optional[str] = None


class ContinuousBatchScheduler:
    """Prototype scheduler mixing prefill and decode steps with fixed token budget."""

    def __init__(self, pool: NaiveBlockPool, max_batch_tokens: int = 2048, max_seqs: int = 16) -> None:
        self.pool = pool
        self.max_batch_tokens = max_batch_tokens
        self.max_seqs = max_seqs
        self.waiting: List[SequenceState] = []
        self.running: List[SequenceState] = []
        self.finished: List[SequenceState] = []

    def submit(self, seq: SequenceState) -> None:
        self.waiting.append(seq)

    def step(self) -> Tuple[List[SequenceState], int]:
        token_budget = self.max_batch_tokens
        scheduled: List[SequenceState] = []

        # Prioritize running decode sequences first
        for seq in list(self.running):
            if token_budget <= 0:
                break
            scheduled.append(seq)
            token_budget -= 1

        # Admit waiting prefill sequences if whole prompt fits
        admitted: List[SequenceState] = []
        for seq in list(self.waiting):
            if len(self.running) + len(admitted) >= self.max_seqs:
                break
            prompt_len = len(seq.prompt_tokens)
            if prompt_len <= token_budget:
                blocks_needed = math.ceil(prompt_len / self.pool.block_size)
                try:
                    for _ in range(blocks_needed):
                        blk = self.pool.allocate()
                        seq.block_ids.append(blk.block_id)
                except MemoryError:
                    break
                admitted.append(seq)
                scheduled.append(seq)
                token_budget -= prompt_len

        for seq in admitted:
            self.waiting.remove(seq)
            self.running.append(seq)

        return scheduled, self.max_batch_tokens - token_budget''',
    '''class TelemetryCollector:
    """Collects per-request TTFT, ITL, and throughput metrics."""

    def __init__(self) -> None:
        self.records: List[Dict[str, float]] = []

    def record_sequence(self, seq: SequenceState) -> None:
        if seq.first_token_wall_s is None or seq.finish_wall_s is None:
            return
        ttft_ms = (seq.first_token_wall_s - seq.arrival_wall_s) * 1000.0
        total_ms = (seq.finish_wall_s - seq.arrival_wall_s) * 1000.0
        decode_ms = (seq.finish_wall_s - seq.first_token_wall_s) * 1000.0
        gen_count = len(seq.generated)
        tps = (gen_count / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0
        self.records.append(
            {
                "prompt_tokens": float(len(seq.prompt_tokens)),
                "gen_tokens": float(gen_count),
                "ttft_ms": ttft_ms,
                "total_ms": total_ms,
                "decode_tps": tps,
            }
        )

    def percentile(self, key: str, pct: float) -> float:
        vals = sorted(r[key] for r in self.records)
        if not vals:
            return 0.0
        idx = int(len(vals) * pct / 100.0)
        return vals[min(idx, len(vals) - 1)]

    def summary(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for k in ("ttft_ms", "decode_tps", "total_ms"):
            out[k] = {
                "p50": self.percentile(k, 50.0),
                "p95": self.percentile(k, 95.0),
                "p99": self.percentile(k, 99.0),
            }
        return out''',
    '''class RooflineEstimator:
    """Rough analytical model for estimating prefill vs decode latency bounds."""

    def __init__(
        self,
        peak_tflops_fp16: float,
        mem_bw_gbps: float,
        num_layers: int,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        weight_bits: float = 4.5,
    ) -> None:
        self.peak_flops = peak_tflops_fp16 * 1e12
        self.mem_bw_bytes = mem_bw_gbps * 1e9
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.weight_bits = weight_bits

    def active_weight_bytes(self) -> float:
        head_dim = self.hidden_size // self.num_heads
        q_proj = self.hidden_size * self.hidden_size
        kv_proj = 2 * self.hidden_size * (self.num_kv_heads * head_dim)
        o_proj = self.hidden_size * self.hidden_size
        mlp = 3 * self.hidden_size * self.intermediate_size
        params_per_layer = q_proj + kv_proj + o_proj + mlp
        total_params = params_per_layer * self.num_layers
        return total_params * (self.weight_bits / 8.0)

    def kv_bytes_per_token(self, kv_dtype_bytes: int = 2) -> float:
        head_dim = self.hidden_size // self.num_heads
        return 2.0 * self.num_layers * self.num_kv_heads * head_dim * kv_dtype_bytes

    def estimate_step_ms(self, batch_tokens: int, context_len: int) -> Dict[str, float]:
        weight_bytes = self.active_weight_bytes()
        kv_bytes = self.kv_bytes_per_token() * context_len
        total_bytes = weight_bytes + kv_bytes
        flops = 2.0 * (weight_bytes * 8.0 / self.weight_bits) * batch_tokens
        compute_ms = (flops / self.peak_flops) * 1000.0
        memory_ms = (total_bytes / self.mem_bw_bytes) * 1000.0
        return {
            "compute_bound_ms": compute_ms,
            "memory_bound_ms": memory_ms,
            "roofline_ms": max(compute_ms, memory_ms),
            "arithmetic_intensity": flops / total_bytes if total_bytes > 0 else 0.0,
        }''',
    '''class StreamParser:
    """Incremental Server-Sent Events parser for OpenAI/llama.cpp HTTP streams."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.events: List[Tuple[float, str]] = []

    def feed(self, chunk: bytes) -> List[str]:
        self._buf.extend(chunk)
        emitted: List[str] = []
        while b"\\n" in self._buf:
            nl = self._buf.index(b"\\n")
            line = bytes(self._buf[:nl]).decode("utf-8", errors="ignore").strip()
            del self._buf[: nl + 1]
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload and payload != "[DONE]":
                    self.events.append((time.time(), payload))
                    emitted.append(payload)
        return emitted''',
    '''def simulate_workload(
    scheduler: ContinuousBatchScheduler,
    estimator: RooflineEstimator,
    collector: TelemetryCollector,
    requests: List[Tuple[str, List[int], int]],
) -> Dict[str, Dict[str, float]]:
    for seq_id, tokens, max_new in requests:
        scheduler.submit(SequenceState(seq_id=seq_id, prompt_tokens=tokens, max_new_tokens=max_new))

    step_idx = 0
    while scheduler.waiting or scheduler.running:
        scheduled, batch_tokens = scheduler.step()
        if not scheduled:
            break
        avg_ctx = sum(len(s.prompt_tokens) + len(s.generated) for s in scheduled) // len(scheduled)
        est = estimator.estimate_step_ms(batch_tokens, avg_ctx)
        step_s = est["roofline_ms"] / 1000.0
        now = time.time() + step_s
        for seq in list(scheduled):
            if not seq.prefill_done:
                seq.prefill_done = True
                seq.first_token_wall_s = now
            seq.generated.append(step_idx)
            if len(seq.generated) >= seq.max_new_tokens:
                seq.finish_wall_s = now
                seq.finish_reason = "length"
                for bid in seq.block_ids:
                    scheduler.pool.release(bid)
                scheduler.running.remove(seq)
                scheduler.finished.append(seq)
                collector.record_sequence(seq)
        step_idx += 1

    return collector.summary()''',
]

CODE_SUFFIX = "\n```\n\nProvide your thorough four-part engineering review starting with (1) Correctness bugs:\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build exact-length locked prompts for pd-bench")
    parser.add_argument("--llama-tokenize", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    specs = [
        ("qa_128", "qa", 128, QA_PREFIX, QA_UNITS, QA_SUFFIX, "\n"),
        ("summary_1024", "summarization", 1024, SUMMARY_PREFIX, SUMMARY_UNITS, SUMMARY_SUFFIX, "\n\n"),
        ("code_4096", "code", 4096, CODE_PREFIX, CODE_UNITS, CODE_SUFFIX, "\n\n"),
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prompts_file = args.output_dir / "prompts.jsonl"
    sha_file = args.output_dir / "prompts.sha256"

    lines: list[str] = []
    for pid, cat, target, prefix, units, suffix, joiner in specs:
        text, actual = adjust_to_exact_tokens(
            args.llama_tokenize, args.model, prefix, units, suffix, target, joiner=joiner
        )
        item_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        rec = {
            "id": pid,
            "category": cat,
            "target_tokens": target,
            "verified_tokens": actual,
            "prompt_sha256": item_sha,
            "prompt": text,
        }
        lines.append(json.dumps(rec, ensure_ascii=False))
        print(f"[build_prompts] {pid} ({cat}): verified_tokens={actual}, sha256={item_sha[:12]}...")

    content = "\n".join(lines) + "\n"
    prompts_file.write_text(content, encoding="utf-8")
    file_sha = hashlib.sha256(prompts_file.read_bytes()).hexdigest()
    sha_file.write_text(f"{file_sha}  prompts.jsonl\n", encoding="utf-8")
    print(f"[build_prompts] Wrote {prompts_file} (sha256={file_sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
