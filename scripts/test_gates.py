#!/usr/bin/env python3
"""Regression tests for the pd-bench validity gates.

Run with ``python3 scripts/test_gates.py``. Covers the GPU-offload device-source gate
(accept/reject matrix), the first-token gate, and the summarize ``valid_runs`` semantics.
On macOS, pass ``--launcher`` to include run_local.sh with a loopback server fixture.

These tests exercise the shipped gate code; they do not touch the committed reference
raw runs or CSVs.
"""

from __future__ import annotations

import csv
import hashlib
import http.server
import json
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import bench  # noqa: E402

CUDA = "llama.cpp CUDA"
METAL = "llama.cpp Metal"

_FAILURES = 0


def _report(name: str, ok: bool, detail: str) -> None:
    global _FAILURES
    if not ok:
        _FAILURES += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  ->  {detail}")


def _gate(log: str | None, meta: dict | None, backend: str) -> list[str]:
    evidence = bench.collect_gpu_offload_evidence(log, meta)
    return bench.evaluate_gpu_offload_gate(evidence, backend, False)


def _expect_verdict(name: str, reasons: list[str], expect_valid: bool) -> None:
    ok = (len(reasons) == 0) == expect_valid
    _report(name, ok, f"reasons={reasons}")


T4_DEVICE = "- CUDA0   : Tesla T4 (14912 MiB, 14807 MiB free)"
MTL_DEVICE = "|   - MTL0 (Apple M5)    | 12124 = 12123 + (7514 =  6776 +     608 +     129) +       -7513 |"
MTL_LOG_LINE = f"common_memory_breakdown_print: {MTL_DEVICE}"
NVIDIA_SMI = (
    "name, compute_cap, memory.total [MiB], driver_version\n"
    "Tesla T4, 7.5, 15360 MiB, 580.82.07"
)
REQUEST = "slot launch_slot_: id  0 | task 0 | processing task, is_child = 0"
OFFLOAD = "load_tensors: offloaded 49/49 layers to GPU"


def test_device_source_matrix() -> None:
    # (a) server log has offload but no device line; metadata carries an nvidia-smi list.
    _expect_verdict(
        "a: offload-only log + nvidia-smi metadata -> invalid",
        _gate(
            "load_tensors: offloaded 49/49 layers to GPU\n",
            {"nvidia_smi_gpu_csv": NVIDIA_SMI},
            CUDA,
        ),
        expect_valid=False,
    )

    # (b) server log has a proper CUDA0 device line before the first request -> valid.
    _expect_verdict(
        "b: log with CUDA0 device line -> valid",
        _gate(
            f"{T4_DEVICE}\nload_tensors: offloaded 49/49 layers to GPU\n",
            None,
            CUDA,
        ),
        expect_valid=True,
    )

    # (c) 49/49 followed by a partial line -> invalid (conflicting/partial).
    _expect_verdict(
        "c: 49/49 followed by partial -> invalid",
        _gate(
            f"{T4_DEVICE}\n"
            "load_tensors: offloaded 49/49 layers to GPU\n"
            "load_tensors: offloaded 10/49 layers to GPU\n",
            None,
            CUDA,
        ),
        expect_valid=False,
    )

    # (d) nvidia-smi list alone (with only offload from runtime_observed) -> invalid.
    _expect_verdict(
        "d: runtime_observed offload + nvidia-smi metadata, no log -> invalid",
        _gate(
            None,
            {
                "runtime_observed": {"offloaded_layers": 49, "total_layers": 49},
                "nvidia_smi_gpu_csv": NVIDIA_SMI,
            },
            CUDA,
        ),
        expect_valid=False,
    )

    # (e) device line appears only AFTER the first request -> not trustworthy -> invalid.
    _expect_verdict(
        "e: device line after first request -> invalid",
        _gate(
            "load_tensors: offloaded 49/49 layers to GPU\n"
            f"{REQUEST}\n"
            f"{T4_DEVICE}\n",
            None,
            CUDA,
        ),
        expect_valid=False,
    )

    # (f) Metal device line (memory-breakdown) before the first request -> valid.
    _expect_verdict(
        "f: Metal MTL0 device line -> valid",
        _gate(
            f"{MTL_DEVICE}\nload_tensors: offloaded 49/49 layers to GPU\n",
            None,
            METAL,
        ),
        expect_valid=True,
    )


def test_metadata_excerpt_marker() -> None:
    excerpt = [T4_DEVICE, "load_tensors: offloaded 49/49 layers to GPU"]
    # Without the marker the excerpt is not a trusted device source.
    _expect_verdict(
        "g: metadata excerpt without marker -> invalid",
        _gate(None, {"startup_evidence": excerpt}, CUDA),
        expect_valid=False,
    )
    # With the marker it is accepted as a server-log excerpt.
    _expect_verdict(
        "h: metadata excerpt with marker -> valid",
        _gate(
            None,
            {
                "startup_evidence_source": "llama-server-log",
                "startup_evidence": excerpt,
            },
            CUDA,
        ),
        expect_valid=True,
    )


def _excerpt(*lines: str) -> dict:
    return {
        "startup_evidence_source": "llama-server-log",
        "startup_evidence": list(lines),
    }


def test_mixed_device_sources() -> None:
    early = f"{T4_DEVICE}\n{OFFLOAD}\n{REQUEST}"
    late = f"{OFFLOAD}\n{REQUEST}\n{T4_DEVICE}"
    _expect_verdict("late CUDA0 in full log and marked excerpt", _gate(late, _excerpt(T4_DEVICE), CUDA), False)
    _expect_verdict("matching full log and excerpt", _gate(early, _excerpt(T4_DEVICE, OFFLOAD), CUDA), True)
    other_device = "- CUDA0 : NVIDIA A100 (40960 MiB)"
    _expect_verdict("conflicting full log and excerpt device", _gate(early, _excerpt(other_device), CUDA), False)
    _expect_verdict("conflicting offload across sources", _gate(early, _excerpt("offloaded 10/49 layers to GPU"), CUDA), False)
    _expect_verdict(
        "conflicting runtime offload counts",
        _gate(early, {"runtime_observed": {"offloaded_layers": 10, "total_layers": 49}}, CUDA),
        False,
    )
    _expect_verdict("explicit request boundary in excerpt", _gate(None, _excerpt(OFFLOAD, REQUEST, T4_DEVICE), CUDA), False)
    _expect_verdict("empty supplied log takes precedence", _gate("", _excerpt(T4_DEVICE, OFFLOAD), CUDA), False)
    for stats in (
        "| - CUDA0 | 14912 = 14807 + (0 = 0 + 0 + 0) |",
        "| - CUDA0 (Tesla T4) | 14912 = 14807 + (0 = 0 + 0 + 0) |",
        "| - CUDA0 (Tesla T4) | 14912 = 14807 + (20 = 0 + 10 + 10) |",
    ):
        _expect_verdict(f"unallocated GPU statistics: {stats}", _gate(f"{OFFLOAD}\n{stats}", None, CUDA), False)
    excerpt_with_late_offload = bench.extract_startup_evidence(
        f"{early}\nload_tensors: offloaded 10/49 layers to GPU"
    )
    _expect_verdict("excerpt retains conflicting post-request offload",
                    _gate(None, excerpt_with_late_offload, CUDA), False)


class _FinalStatsOnlyHandler(http.server.BaseHTTPRequestHandler):
    """Serve an SSE stream whose only frame is the final stats block (no token event)."""

    BODY = (
        b'data: {"stop": true, "tokens_predicted": 256, "tokens_evaluated": 128,'
        b' "timings": {"prompt_n": 128, "predicted_n": 256, "prompt_ms": 10.0,'
        b' "predicted_ms": 100.0, "predicted_per_second": 25.6}}\n\n'
    )

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(self.BODY)))
        self.end_headers()
        self.wfile.write(self.BODY)

    def log_message(self, *args: object) -> None:  # silence request logging
        pass


class _TokenStreamHandler(http.server.BaseHTTPRequestHandler):
    """Serve an SSE stream with real token frames followed by the final stats block."""

    BODY = (
        b'data: {"content": "hello"}\n\n'
        b'data: {"content": " world"}\n\n'
        b'data: {"stop": true, "tokens_predicted": 2, "tokens_evaluated": 128,'
        b' "stop_type": "limit", "timings": {"prompt_n": 128, "predicted_n": 2,'
        b' "prompt_ms": 10.0, "predicted_ms": 100.0, "predicted_per_second": 20.0}}\n\n'
    )

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(self.BODY)))
        self.end_headers()
        self.wfile.write(self.BODY)

    def log_message(self, *args: object) -> None:
        pass


def _serve(handler_cls) -> tuple[http.server.HTTPServer, int]:
    server = http.server.HTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


def test_first_token_gate() -> None:
    # A stream that only carries the final stats frame must yield no first-token event.
    server, port = _serve(_FinalStatsOnlyHandler)
    try:
        result = bench.run_single_completion(
            host="127.0.0.1", port=port, prompt_text="hi", n_predict=256,
            temperature=0.0, seed=42, timeout=10.0,
        )
    finally:
        server.shutdown()
    reasons = bench.first_token_gate_reasons(result)
    ok = (
        result.get("sse_token_count") == 0
        and result.get("ttft_ms") is None
        and reasons == ["no_first_token_event"]
    )
    _report(
        "i: final-stats-only stream -> no_first_token_event",
        ok,
        f"sse_token_count={result.get('sse_token_count')} ttft={result.get('ttft_ms')} reasons={reasons}",
    )

    # A normal stream with token frames must produce a TTFT and no first-token reason.
    server, port = _serve(_TokenStreamHandler)
    try:
        result = bench.run_single_completion(
            host="127.0.0.1", port=port, prompt_text="hi", n_predict=2,
            temperature=0.0, seed=42, timeout=10.0,
        )
    finally:
        server.shutdown()
    reasons = bench.first_token_gate_reasons(result)
    ok = (
        result.get("sse_token_count", 0) > 0
        and result.get("ttft_ms") is not None
        and reasons == []
    )
    _report(
        "j: token stream -> TTFT present, no reason",
        ok,
        f"sse_token_count={result.get('sse_token_count')} ttft={result.get('ttft_ms')} reasons={reasons}",
    )


def _record(run_id: str, *, valid: bool, ttft, sse_tokens: int) -> dict:
    return {
        "project": "pd-bench",
        "hw": "Apple M5 16GB",
        "backend": "llama.cpp Metal",
        "model": "gemma-4-12b-it",
        "quant": "Q4_K_M",
        "prompt_id": "qa_128",
        "category": "qa",
        "prompt_len_target": 128,
        "tokens_evaluated": 128,
        "run_id": run_id,
        "is_warmup": run_id.startswith("warmup"),
        "ttft_ms": ttft,
        "server_prompt_ms": 100.0 if ttft is not None else None,
        "server_gen_tps": 15.0 if ttft is not None else None,
        "client_gen_tps": 15.0 if ttft is not None else None,
        "tokens_predicted": 256,
        "stop_reason": "limit",
        "tokens_cached": 0,
        "swap_before_mb": 0.0,
        "swap_after_mb": 0.0,
        "sse_token_count": sse_tokens,
        "memory": {},
        "valid": valid,
        "invalid_reasons": [] if valid else ["no_first_token_event"],
    }


def _summarize(raw: Path) -> tuple[list[dict], dict]:
    results_csv = raw.with_suffix(".results.csv")
    summary_csv = raw.with_suffix(".summary.csv")
    subprocess.run(
        [
            sys.executable, str(ROOT / "scripts" / "summarize.py"),
            "--input", str(raw), "--results-csv", str(results_csv),
            "--summary-csv", str(summary_csv),
        ],
        check=True, capture_output=True, text=True,
    )
    with results_csv.open(newline="", encoding="utf-8") as fh:
        run_rows = list(csv.DictReader(fh))
    with summary_csv.open(newline="", encoding="utf-8") as fh:
        return run_rows, next(csv.DictReader(fh))


def test_summarize_valid_runs() -> None:
    historical = _record("2", valid=True, ttft=520.0, sse_tokens=256)
    del historical["sse_token_count"], historical["client_gen_tps"]
    historical["server_prompt_ms"] = 60.0
    historical["server_gen_tps"] = 30.0
    records = [
        _record("warmup_1", valid=True, ttft=500.0, sse_tokens=256),
        _record("1", valid=True, ttft=510.0, sse_tokens=256),
        historical,
        dict(_record("3", valid=True, ttft=530.0, sse_tokens=1),
             tokens_predicted=1, server_prompt_ms=None, server_gen_tps=None, client_gen_tps=None),
        dict(_record("4", valid=True, ttft=None, sse_tokens=0), server_gen_tps=1000.0),
        _record("5", valid=True, ttft=999.0, sse_tokens=0),
        _record("6", valid=False, ttft=999.0, sse_tokens=256),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw_runs.jsonl"
        raw.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        run_rows, summary = _summarize(raw)
    expected = {
        "measured_runs": "6", "valid_runs": "3", "ttft_median_ms": "520.00",
        "server_prompt_median_ms": "80.00", "gen_tps_median": "22.50",
        "gen_tps_client_median": "15.00",
    }
    actual = {key: summary[key] for key in expected}
    _report("summary uses available samples from valid measured TTFT runs",
            actual == expected and run_rows[2]["gen_tps_client"] == "", str(actual))


class _BenchFixture(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path != "/health":
            self.send_error(404)
            return
        self._respond("application/json", b'{"status":"ok"}')

    def do_POST(self) -> None:  # noqa: N802
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/completion" or payload["n_predict"] != 1:
            self.send_error(400)
            return
        seq = getattr(self.server, "completion_count", 0) + 1
        self.server.completion_count = seq
        token = b'data: {"content":"hello"}\n\n' if seq % 3 else b""
        self._respond(
            "text/event-stream",
            token + (
                b'data: {"stop":true,"tokens_predicted":1,"tokens_evaluated":128,'
                b'"stop_type":"limit","timings":{"cache_n":0,"prompt_ms":10.0,'
                b'"predicted_per_second":20.0}}\n\n'
            ),
        )

    def _respond(self, content_type: str, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


def _fixture_prompts(directory: Path) -> tuple[Path, Path]:
    prompts = directory / "prompts.jsonl"
    prompts.write_text(
        '{"id":"qa_128","category":"qa","target_tokens":128,"prompt":"hi"}\n',
        encoding="utf-8",
    )
    sha = directory / "prompts.sha256"
    sha.write_text(f"{hashlib.sha256(prompts.read_bytes()).hexdigest()}  {prompts.name}\n",
                   encoding="utf-8")
    return prompts, sha


def _run_bench(
    port: int, prompts: Path, sha: Path, raw: Path, backend: str, *extra: str,
) -> list[dict]:
    subprocess.run(
        [
            sys.executable, str(ROOT / "scripts" / "bench.py"),
            "--port", str(port), "--prompts", str(prompts), "--prompts-sha256", str(sha),
            "--output", str(raw), "--n-predict", "1", "--warmup-runs", "0",
            "--measured-runs", "3", "--cooldown-sec", "0", "--swap-source", "none",
            "--backend", backend, *extra,
        ],
        check=True, timeout=20,
    )
    return [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]


def test_bench_cli() -> None:
    server, port = _serve(_BenchFixture)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            prompts, sha = _fixture_prompts(directory)
            log = directory / "server.log"
            meta = directory / "server_metadata.json"
            meta.write_text(json.dumps(_excerpt(T4_DEVICE, OFFLOAD)), encoding="utf-8")
            log.write_text(f"{OFFLOAD}\n{REQUEST}\n{T4_DEVICE}\n", encoding="utf-8")
            late = _run_bench(port, prompts, sha, directory / "late.jsonl", CUDA,
                              "--server-log", str(log), "--server-metadata", str(meta))
            _report("bench CLI rejects late CUDA0 repeated in metadata",
                    all("cuda_device_missing" in r["invalid_reasons"] for r in late),
                    str([r["invalid_reasons"] for r in late]))

            log.write_text(f"{T4_DEVICE}\n{OFFLOAD}\n{REQUEST}\n", encoding="utf-8")
            raw = directory / "early.jsonl"
            early = _run_bench(port, prompts, sha, raw, CUDA,
                               "--server-log", str(log), "--server-metadata", str(meta))
            _, summary = _summarize(raw)
            device = early[0]["gpu_offload"].get("device")
            _report("bench CLI records startup CUDA0 and its source",
                    device is not None and device["id"] == "CUDA0" and device["name"] == "Tesla T4"
                    and device["line"] == T4_DEVICE and device["source"] == "server-log", str(device))
            _report("bench CLI one-token TTFT and stats-only SSE",
                    all(r["valid"] and r["ttft_ms"] is not None and r["sse_token_count"] == 1
                        and r["client_gen_tps"] is None for r in early[:2])
                    and not early[2]["valid"] and early[2]["ttft_ms"] is None
                    and early[2]["invalid_reasons"] == ["no_first_token_event"]
                    and summary["valid_runs"] == "2" and bool(summary["ttft_median_ms"])
                    and summary["gen_tps_client_median"] == "",
                    f"valid_runs={summary['valid_runs']} ttft_median_ms={summary['ttft_median_ms']}")
    finally:
        server.shutdown()
        server.server_close()


def _launcher_server() -> int:
    port = int(sys.argv[sys.argv.index("--port") + 1])
    late = os.environ["PD_BENCH_FIXTURE_LATE"] == "1"
    print(OFFLOAD, flush=True)
    for line in (REQUEST, MTL_LOG_LINE) if late else (MTL_LOG_LINE, REQUEST):
        print(line, flush=True)
    with http.server.HTTPServer(("127.0.0.1", port), _BenchFixture) as server:
        server.serve_forever()
    return 0


def test_launcher_excerpt() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        prompts, sha = _fixture_prompts(directory)
        model = directory / "fixture.gguf"
        model.touch()
        launcher = directory / "llama-server"
        launcher.write_text(
            f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(__file__)} "
            '--fixture-server "$@"\n',
            encoding="utf-8",
        )
        launcher.chmod(0o700)
        for late in (False, True):
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            output = directory / ("late" if late else "early")
            subprocess.run(
                [str(ROOT / "scripts" / "run_local.sh")],
                env={
                    **os.environ, "LLAMA_SERVER": str(launcher), "MODEL_PATH": str(model),
                    "LLAMA_REPO": str(directory), "PROMPTS_FILE": str(prompts),
                    "PROMPTS_SHA": str(sha), "RESULTS_DIR": str(output), "TMPDIR": tmp,
                    "HOST": "127.0.0.1", "PORT": str(port), "N_PREDICT": "1",
                    "WARMUP_RUNS": "0", "MEASURED_RUNS": "1", "COOLDOWN_SEC": "0",
                    "ALLOW_NONZERO_SWAP": "1", "PD_BENCH_FIXTURE_LATE": str(int(late)),
                },
                check=True, timeout=25,
            )
            raw = json.loads((output / "raw_runs.jsonl").read_text(encoding="utf-8"))
            metadata = output / "server_metadata.json"
            excerpt = json.loads(metadata.read_text(encoding="utf-8"))["sanitized_startup_evidence"]
            server, replay_port = _serve(_BenchFixture)
            try:
                replay = _run_bench(replay_port, prompts, sha, output / "metadata-only.jsonl",
                                    METAL, "--server-metadata", str(metadata))
            finally:
                server.shutdown()
                server.server_close()
            reasons = ["metal_device_missing"] if late else []
            launch_gate = raw["gpu_offload"]["gate_reasons"]
            launch_device = raw["gpu_offload"].get("device")
            replay_gate = replay[0]["gpu_offload"]["gate_reasons"]
            device = replay[0]["gpu_offload"].get("device")
            _report(
                f"normal launcher and metadata-only replay ({'late' if late else 'early'} Metal)",
                launch_gate == replay_gate == reasons
                and any("processing task" in line for line in excerpt)
                and (MTL_LOG_LINE in excerpt) == (not late)
                and (launch_device is None if late else launch_device is not None
                     and launch_device["line"] == MTL_LOG_LINE and launch_device["source"] == "server-log")
                and (device is None if late else device is not None
                     and device["name"] == "Apple M5" and device["source"] == "server-metadata-excerpt"),
                f"launcher={launch_gate} replay={replay_gate} excerpt={excerpt} device={device}",
            )


def main() -> int:
    test_device_source_matrix()
    test_metadata_excerpt_marker()
    test_mixed_device_sources()
    test_first_token_gate()
    test_summarize_valid_runs()
    test_bench_cli()
    if "--launcher" in sys.argv:
        test_launcher_excerpt()
    print()
    if _FAILURES:
        print(f"{_FAILURES} failure(s)")
        return 1
    print("all gate regression checks passed")
    return 0


if __name__ == "__main__":
    if "--fixture-server" in sys.argv:
        raise SystemExit(_launcher_server())
    raise SystemExit(main())
