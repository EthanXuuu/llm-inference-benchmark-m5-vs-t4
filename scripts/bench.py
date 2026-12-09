#!/usr/bin/env python3
"""pd-bench: End-to-end single-request LLM inference benchmark harness (Mac Metal / CUDA)."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import http.client
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class _RusageInfoV4(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


_LIBPROC = None
if sys.platform == "darwin":
    try:
        _LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib")
    except OSError:
        _LIBPROC = None


def read_darwin_proc_mem(pid: int) -> dict[str, float] | None:
    """Return physical footprint, lifetime max physical footprint, and RSS in GB via libproc."""
    if _LIBPROC is None or pid <= 0:
        return None
    info = _RusageInfoV4()
    ret = _LIBPROC.proc_pid_rusage(pid, 4, ctypes.byref(info))
    if ret != 0:
        return None
    gib = 1024.0 ** 3
    return {
        "phys_footprint_gb": info.ri_phys_footprint / gib,
        "lifetime_max_phys_footprint_gb": info.ri_lifetime_max_phys_footprint / gib,
        "rss_gb": info.ri_resident_size / gib,
    }


_NO_SWAP = {"raw": "", "total_mb": None, "used_mb": None, "free_mb": None}


def _read_swap_darwin() -> dict[str, Any]:
    """Query macOS sysctl vm.swapusage and parse total/used/free in MB."""
    proc = subprocess.run(
        ["/usr/sbin/sysctl", "vm.swapusage"],
        capture_output=True,
        text=True,
        check=True,
    )
    raw = proc.stdout.strip()
    def _parse(key: str) -> float | None:
        m = re.search(rf"{key}\s*=\s*([0-9.]+)([KMG])", raw)
        if not m:
            return None
        val = float(m.group(1))
        unit = m.group(2)
        if unit == "G":
            return val * 1024.0
        if unit == "K":
            return val / 1024.0
        return val

    return {
        "raw": raw,
        "total_mb": _parse("total"),
        "used_mb": _parse("used"),
        "free_mb": _parse("free"),
    }


def _read_swap_linux() -> dict[str, Any]:
    """Read Linux swap from /proc/meminfo (SwapTotal/SwapFree), falling back to /proc/swaps.

    Both total and free are reported directly in kB, so used = total - free; values are
    returned in the same total/used/free MB shape as the macOS reader.
    """
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        text = meminfo.read_text(encoding="utf-8", errors="replace")
        def _kv(key: str) -> float | None:
            m = re.search(rf"^{key}:\s*(\d+)\s*kB", text, re.MULTILINE)
            return round(float(m.group(1)) / 1024.0, 3) if m else None
        total = _kv("SwapTotal")
        free = _kv("SwapFree")
        raw_lines = [
            ln.strip()
            for ln in text.splitlines()
            if ln.startswith("SwapTotal:") or ln.startswith("SwapFree:")
        ]
        if total is not None and free is not None:
            return {
                "raw": "\n".join(raw_lines),
                "total_mb": total,
                "used_mb": round(total - free, 3),
                "free_mb": free,
            }

    swaps = Path("/proc/swaps")
    if swaps.exists():
        text = swaps.read_text(encoding="utf-8", errors="replace")
        total_kb = used_kb = 0.0
        for ln in text.splitlines()[1:]:
            parts = ln.split()
            if len(parts) >= 4:
                total_kb += float(parts[2])
                used_kb += float(parts[3])
        return {
            "raw": text.strip(),
            "total_mb": round(total_kb / 1024.0, 3),
            "used_mb": round(used_kb / 1024.0, 3),
            "free_mb": round((total_kb - used_kb) / 1024.0, 3),
        }

    return dict(_NO_SWAP)


def read_swap_usage(source: str = "auto") -> dict[str, Any]:
    """Return swap total/used/free in MB for the selected source.

    source: "auto" (darwin -> sysctl, linux -> /proc), "darwin", "linux", or "none".
    "none" disables the swap gate and returns unreadable values; callers must treat that
    as an explicitly documented mode rather than an invalid run.
    """
    if source == "none":
        return dict(_NO_SWAP)
    chosen = source
    if chosen == "auto":
        if sys.platform == "darwin":
            chosen = "darwin"
        elif sys.platform.startswith("linux"):
            chosen = "linux"
        else:
            return dict(_NO_SWAP)
    if chosen == "darwin" and sys.platform == "darwin":
        return _read_swap_darwin()
    if chosen == "linux" and sys.platform.startswith("linux"):
        return _read_swap_linux()
    return dict(_NO_SWAP)


def read_nvidia_vram() -> dict[str, Any] | None:
    """Sample device VRAM via nvidia-smi when available; returns None if it cannot be read."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    first = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
    m = re.match(r"\s*(\d+)\s*,\s*(\d+)", first)
    if not m:
        return None
    return {"device_used_mib": int(m.group(1)), "device_total_mib": int(m.group(2))}


_OFFLOAD_LAYERS_RE = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU")
_DEVICE_LINE_RE = re.compile(r"-\s*((?:CUDA|MTL)\d+)\s*:\s*(.+)$")
_USING_DEVICE_RE = re.compile(r"using device\s+((?:CUDA|MTL)\d+)\s*\(([^)]*)\)")
# First line that proves the server has begun serving a request. Device identity must be
# established from lines strictly before this, i.e. during startup, not from a later
# memory print or a host-side enumeration.
_FIRST_REQUEST_RE = re.compile(
    r"processing task|new prompt,|server_strea|POST /completion"
)
# Exact marker a metadata excerpt must carry to be trusted as a server-log excerpt.
_SERVER_LOG_EXCERPT_MARKER = "llama-server-log"
_MEM_BREAKDOWN_RE = re.compile(
    r"\|\s*-\s*(CUDA\d+|MTL\d+)(?:\s*\(([^)]*)\))?"
    r"\s*\|\s*(\d+)\s*=\s*(\d+)\s*\+\s*\(\s*(\d+)\s*=\s*(\d+)\s*\+\s*(\d+)\s*\+\s*(\d+)\s*\)"
)
_MIB_RE = re.compile(r"(\d+)\s*MiB")
_STARTUP_CONFIG_RE = re.compile(
    r"llama_context:\s+(?:n_ctx|n_batch|n_ubatch|flash_attn)\s*=|"
    r"(?:CPU|MTL0) (?:model|KV|compute) buffer size|"
    r"common_memory_breakdown_print|load_model: initializing",
    re.IGNORECASE,
)


def _first_positive_mib(text: str | None) -> int | None:
    """Return the first MiB figure greater than zero in a device line, or None."""
    for m in _MIB_RE.finditer(text or ""):
        val = int(m.group(1))
        if val > 0:
            return val
    return None


def _first_request_index(lines: list[str]) -> int:
    return next(
        (i for i, line in enumerate(lines) if _FIRST_REQUEST_RE.search(line)),
        len(lines),
    )


def _sanitize_log_line(line: str) -> str:
    return re.sub(r"/Users/[^/\s]+", "<HOME>", line).strip()


def extract_startup_evidence(log_text: str) -> dict[str, Any]:
    """Keep device/config lines from startup, the request marker, and all offload counts."""
    lines = log_text.splitlines()
    boundary = _first_request_index(lines)
    excerpt = []
    for i, line in enumerate(lines):
        if i == boundary:
            # Keep the marker without any request payload or other request-time content.
            excerpt.append(_FIRST_REQUEST_RE.search(line).group())
        if _OFFLOAD_LAYERS_RE.search(line) or (
            i < boundary
            and any(pattern.search(line) for pattern in (
                _DEVICE_LINE_RE, _USING_DEVICE_RE, _MEM_BREAKDOWN_RE, _STARTUP_CONFIG_RE,
            ))
        ):
            excerpt.append(_sanitize_log_line(line))
    return {
        "sanitized_startup_evidence": excerpt,
        "startup_evidence_source": _SERVER_LOG_EXCERPT_MARKER,
    }


def collect_gpu_offload_evidence(
    log_text: str | None, metadata: dict[str, Any] | None
) -> dict[str, Any]:
    """Extract GPU-offload evidence from a captured llama-server log and/or metadata JSON.

    Device identity -- the ``CUDA0`` / ``MTL0`` line naming the device this ``llama-server``
    process put the model on -- is accepted ONLY from a server-log source, and only when the
    line is a startup line (strictly before the first request):

    - ``- CUDA0 : Tesla T4 (14912 MiB, 14807 MiB free)`` (``common_param``) and
      ``using device CUDA0 (Tesla T4) (0000:00:04.0) - 14807 MiB free`` -- a CUDA device line.
    - ``| - MTL0 (Apple M5) | 12124 = 12123 + (7514 = ...)``
      (``common_memory_breakdown_print``) and ``using device MTL0 (Apple M5) ... MiB free``
      -- a Metal/``MTL0`` device line plus the ``self``/allocation memory figure.

    The full ``--server-log`` takes precedence for device identity. A marked metadata
    excerpt may stand in when no log is supplied. When both are present, each startup device
    line in the excerpt must also occur before the first request in the full log.

    Host-side enumeration is telemetry only and is never sufficient for the gate. In
    particular ``nvidia_smi_gpu_csv`` (an ``nvidia-smi`` listing, whose last row was formerly
    mistaken for a device line), ``nvidia_smi_compute_apps`` and the ``device_vram_*`` samples
    record VRAM use but do not prove that this process offloaded onto ``CUDA0``.

    ``offloaded X/Y layers to GPU`` lines are the authoritative offload counts and are
    collected from every line of the log (not just the startup region), so a later conflicting
    or partial start cannot be hidden behind an earlier valid one. Any offload counts in
    ``runtime_observed`` must also agree.

    A device counts as visible only for the expected backend id (``CUDA0`` for CUDA, ``MTL0``
    for Metal), when it appears before the first request, and when it reports a MiB figure
    greater than zero. A memory breakdown row must name the device and show a positive
    model allocation. ``runtime_observed.metal_alloc_mib`` is a memory value, not a device
    line: a value of ``0`` is rejected outright and a positive value still needs a real
    ``MTL0`` identity line.
    """
    evidence: dict[str, Any] = {
        "sources": [],
        "offload_pairs": [],
        "offloaded_layers": None,
        "total_layers": None,
        "full_offload": None,
        "devices": [],
        "device_conflicting": False,
        "vram_samples": {},
        "metadata_full_offload": None,
        "metal_alloc_mib": None,
    }

    def _add_source(name: str) -> None:
        if name not in evidence["sources"]:
            evidence["sources"].append(name)

    def _scan(lines: list[str], source: str) -> list[dict[str, Any]]:
        devices = []
        boundary = _first_request_index(lines)
        for i, line in enumerate(lines):
            # Offload counts are scanned across the whole log so a later conflicting or
            # partial line cannot hide behind an earlier valid startup line.
            for om in _OFFLOAD_LAYERS_RE.finditer(line):
                evidence["offload_pairs"].append((int(om.group(1)), int(om.group(2))))
                _add_source(source)
            bm = _MEM_BREAKDOWN_RE.search(line)
            if bm:
                dev_id = bm.group(1)
                total_mib = int(bm.group(3))
                self_mib = int(bm.group(5))
                # VRAM breakdown is telemetry and is recorded wherever it appears.
                evidence["vram_samples"].setdefault(dev_id, []).append(
                    {
                        "total_mib": total_mib,
                        "free_mib": int(bm.group(4)),
                        "self_mib": self_mib,
                        "model_mib": int(bm.group(6)),
                        "context_mib": int(bm.group(7)),
                        "compute_mib": int(bm.group(8)),
                    }
                )
                _add_source(source)
            if i >= boundary:
                continue
            dm = _DEVICE_LINE_RE.search(line)
            um = _USING_DEVICE_RE.search(line)
            if um:
                dev_id, name = um.groups()
                memory_mib = _first_positive_mib(line)
            elif dm:
                dev_id, descriptor = dm.groups()
                name = re.split(r"\(\s*\d+\s*MiB", descriptor, maxsplit=1)[0]
                memory_mib = _first_positive_mib(descriptor)
            elif bm and int(bm.group(5)) > 0 and int(bm.group(6)) > 0:
                dev_id = bm.group(1)
                name = bm.group(2) or ""
                memory_mib = int(bm.group(3)) or int(bm.group(5))
            else:
                continue
            if name.strip() and memory_mib:
                devices.append({
                    "id": dev_id,
                    "name": name.strip(),
                    "memory_mib": memory_mib,
                    "line": _sanitize_log_line(line),
                    "source": source,
                })
                _add_source(source)
        return devices

    if log_text is not None:
        evidence["devices"] = _scan(log_text.splitlines(), "server-log")

    if metadata:
        runtime_observed = metadata.get("runtime_observed") or {}
        meta_lines = (
            metadata.get("sanitized_startup_evidence")
            or metadata.get("startup_evidence")
            or []
        )
        # A metadata excerpt can stand in for the server log only when it explicitly
        # declares that it was extracted from it. Without the marker it is not a trusted
        # device-identity source (it may be a hand-assembled or nvidia-smi-derived listing).
        excerpt_is_server_log = (
            metadata.get("startup_evidence_source") == _SERVER_LOG_EXCERPT_MARKER
        )
        if isinstance(meta_lines, list) and meta_lines and excerpt_is_server_log:
            excerpt_devices = _scan(
                "\n".join(str(item) for item in meta_lines).splitlines(),
                "server-metadata-excerpt",
            )
            if log_text is None:
                evidence["devices"] = excerpt_devices
            else:
                startup_lines = {device["line"] for device in evidence["devices"]}
                evidence["device_conflicting"] = any(
                    device["line"] not in startup_lines for device in excerpt_devices
                )

        if (
            runtime_observed.get("offloaded_layers") is not None
            and runtime_observed.get("total_layers") is not None
        ):
            evidence["offload_pairs"].append(
                (
                    int(runtime_observed["offloaded_layers"]),
                    int(runtime_observed["total_layers"]),
                )
            )
            _add_source("server-metadata")
        if runtime_observed.get("gpu_offload_full") is False:
            evidence["metadata_full_offload"] = False
            _add_source("server-metadata")

        # metal_alloc_mib is a memory value, not a device line: a zero is rejected and a
        # positive value still needs a real MTL0 device identity line to satisfy the gate.
        metal_alloc = runtime_observed.get("metal_alloc_mib")
        if metal_alloc is not None:
            evidence["metal_alloc_mib"] = metal_alloc
            _add_source("server-metadata")

        for key in (
            "device_vram_before_server",
            "device_vram_after_startup",
            "device_vram_after_benchmark",
        ):
            sample = metadata.get(key)
            if isinstance(sample, dict) and sample.get("device_total_mib"):
                evidence["vram_samples"][key] = sample
                _add_source("server-metadata")

        # nvidia-smi listings (``nvidia_smi_gpu_csv`` / ``nvidia_smi_compute_apps``) are
        # host-side telemetry: they show what GPUs exist and how much VRAM they use, but not
        # that this llama-server process offloaded onto CUDA0. They are deliberately not a
        # device-identity source; a run that needs one must supply a server-log device line.

    distinct_pairs = list(dict.fromkeys(evidence["offload_pairs"]))
    if distinct_pairs:
        x, y = distinct_pairs[0]
        evidence["offloaded_layers"] = x
        evidence["total_layers"] = y
        evidence["full_offload"] = (
            len(distinct_pairs) == 1
            and x == y
            and y > 0
            and evidence["metadata_full_offload"] is not False
        )
    elif evidence["metadata_full_offload"] is False:
        evidence["full_offload"] = False

    evidence["cuda_visible"] = any(d["id"] == "CUDA0" for d in evidence["devices"])
    evidence["metal_visible"] = any(d["id"] == "MTL0" for d in evidence["devices"])
    return evidence


def _backend_device_id(backend: str) -> str | None:
    label = (backend or "").lower()
    if "cuda" in label:
        return "CUDA0"
    if "metal" in label:
        return "MTL0"
    return None


def evaluate_gpu_offload_gate(
    evidence: dict[str, Any], backend: str, gpu_offload_verified: bool
) -> list[str]:
    """Return invalid reasons for the GPU-offload gate (empty list means verified).

    A run is valid only when captured evidence proves full offload on a live device:

    - at least one ``offloaded X/Y layers to GPU`` line with ``Y > 0`` and ``X == Y``;
    - every offload line in the log agrees on one X/Y pair -- a second distinct pair is
      ``gpu_offload_conflicting``, a partial line is ``gpu_offload_partial:X/Y`` and a
      non-positive line (e.g. ``0/0``) is ``gpu_offload_nonpositive:X/Y``;
    - a device line for the declared backend (``CUDA0`` for CUDA, ``MTL0`` for Metal)
      reporting a memory figure greater than zero, taken from a trusted server-log source
      strictly before the first request (see ``collect_gpu_offload_evidence``). Host-side
      ``nvidia-smi`` listings are telemetry and never satisfy this check.

    Missing evidence keeps the historical codes (``gpu_offload_unverified`` /
    ``gpu_offload_verified_without_evidence`` / ``gpu_offload_evidence_missing`` /
    ``cuda_device_missing`` / ``metal_device_missing``); a bare ``--gpu-offload-verified``
    assertion without evidence is explicitly rejected.
    """
    if not evidence["sources"]:
        return ["gpu_offload_verified_without_evidence"] if gpu_offload_verified else ["gpu_offload_unverified"]

    reasons: list[str] = []
    pairs = evidence.get("offload_pairs") or []
    distinct_pairs = list(dict.fromkeys(pairs))

    if not pairs:
        reasons.append("gpu_offload_evidence_missing")
    else:
        if len(distinct_pairs) > 1:
            reasons.append("gpu_offload_conflicting")
        for x, y in distinct_pairs:
            if y <= 0:
                reasons.append(f"gpu_offload_nonpositive:{x}/{y}")
            elif x != y:
                reasons.append(f"gpu_offload_partial:{x}/{y}")
        if evidence.get("metadata_full_offload") is False and not any(
            reason.startswith("gpu_offload_partial") for reason in reasons
        ):
            reasons.append("gpu_offload_partial")

    if evidence["device_conflicting"]:
        reasons.append("gpu_device_conflicting")

    device_id = _backend_device_id(backend)
    if device_id == "CUDA0":
        if not evidence["cuda_visible"]:
            reasons.append("cuda_device_missing")
    elif device_id == "MTL0":
        if not evidence["metal_visible"]:
            reasons.append("metal_device_missing")
        if evidence.get("metal_alloc_mib") == 0:
            reasons.append("metal_device_missing")
    elif not (evidence["cuda_visible"] or evidence["metal_visible"]):
        reasons.append("gpu_device_missing")

    return list(dict.fromkeys(reasons))


def first_token_gate_reasons(result: dict[str, Any]) -> list[str]:
    """Return a ``no_first_token_event`` reason when the SSE stream lacked a usable first token.

    A response whose only SSE frame is the final stats block carries no generated token, so
    ``sse_token_count`` is 0 and ``ttft_ms`` is undefined. Such a run must not be counted as a
    valid latency sample even though it may report plausible server-side timings.
    """
    if int(result.get("sse_token_count") or 0) < 1 or result.get("ttft_ms") is None:
        return ["no_first_token_event"]
    return []


class MemorySampler:
    """Background sampler polling server process physical footprint on macOS."""

    def __init__(self, pid: int, interval_sec: float = 0.1) -> None:
        self.pid = pid
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_phys_footprint_gb = 0.0
        self.lifetime_max_phys_footprint_gb = 0.0
        self.peak_rss_gb = 0.0
        self.samples = 0

    def _sample_once(self) -> None:
        snap = read_darwin_proc_mem(self.pid)
        if snap is None:
            return
        self.samples += 1
        self.peak_phys_footprint_gb = max(self.peak_phys_footprint_gb, snap["phys_footprint_gb"])
        self.lifetime_max_phys_footprint_gb = max(
            self.lifetime_max_phys_footprint_gb, snap["lifetime_max_phys_footprint_gb"]
        )
        self.peak_rss_gb = max(self.peak_rss_gb, snap["rss_gb"])

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_sec)

    def start(self) -> None:
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()
        if self.samples == 0:
            # No process-memory backend on this platform (e.g. Linux libproc); report
            # nulls rather than fabricating zero-valued footprints.
            return {
                "peak_phys_footprint_gb": None,
                "lifetime_max_phys_footprint_gb": None,
                "peak_rss_gb": None,
                "sample_count": 0,
            }
        return {
            "peak_phys_footprint_gb": round(self.peak_phys_footprint_gb, 4),
            "lifetime_max_phys_footprint_gb": round(self.lifetime_max_phys_footprint_gb, 4),
            "peak_rss_gb": round(self.peak_rss_gb, 4),
            "sample_count": self.samples,
        }


def verify_prompts_hash(prompts_path: Path, sha256_path: Path) -> str:
    """Verify prompts.jsonl against prompts.sha256 and return computed sha256."""
    actual = hashlib.sha256(prompts_path.read_bytes()).hexdigest()
    if not sha256_path.exists():
        raise FileNotFoundError(f"Missing prompt hash lock file: {sha256_path}")
    expected_line = sha256_path.read_text(encoding="utf-8").strip().splitlines()[0]
    expected = expected_line.split()[0].strip().lower()
    if actual != expected:
        raise ValueError(
            f"Prompt SHA-256 mismatch for {prompts_path.name}: expected {expected}, got {actual}"
        )
    return actual


def load_prompts(prompts_path: Path) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    for line in prompts_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        prompts.append(json.loads(line))
    return prompts


def http_get_json(host: str, port: int, path: str, timeout: float = 10.0) -> dict[str, Any]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"GET {path} returned HTTP {resp.status}: {body[:200]}")
        return json.loads(body)
    finally:
        conn.close()


def run_single_completion(
    host: str,
    port: int,
    prompt_text: str,
    n_predict: int,
    temperature: float,
    seed: int,
    timeout: float,
) -> dict[str, Any]:
    """Stream a single /completion request over loopback and record monotonic SSE timestamps."""
    payload = {
        "prompt": prompt_text,
        "n_predict": n_predict,
        "temperature": temperature,
        "seed": seed,
        "cache_prompt": False,
        "stream": True,
    }
    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
    }

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t_req_ns = time.monotonic_ns()
    t_first_token_ns: int | None = None
    t_done_ns: int | None = None
    token_rel_ms: list[float] = []
    chunks_text: list[str] = []
    final_obj: dict[str, Any] = {}
    sse_data_events = 0

    try:
        conn.request("POST", "/completion", body=body_bytes, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"POST /completion returned HTTP {resp.status}: {err_body[:300]}")

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            now_ns = time.monotonic_ns()
            obj = json.loads(data_str)
            sse_data_events += 1

            piece = obj.get("content", "")
            tokens_field = obj.get("tokens")
            has_token = bool(piece) or (isinstance(tokens_field, list) and len(tokens_field) > 0)

            if has_token:
                if t_first_token_ns is None:
                    t_first_token_ns = now_ns
                token_rel_ms.append(round((now_ns - t_req_ns) / 1e6, 3))
                if piece:
                    chunks_text.append(piece)

            if obj.get("stop") is True:
                t_done_ns = now_ns
                final_obj = obj
    finally:
        conn.close()

    if t_done_ns is None:
        t_done_ns = time.monotonic_ns()

    ttft_ms = (
        round((t_first_token_ns - t_req_ns) / 1e6, 3) if t_first_token_ns is not None else None
    )
    e2e_ms = round((t_done_ns - t_req_ns) / 1e6, 3)
    decode_window_ms = (
        round((t_done_ns - t_first_token_ns) / 1e6, 3) if t_first_token_ns is not None else None
    )

    timings = final_obj.get("timings", {}) or {}
    tokens_evaluated = final_obj.get("tokens_evaluated")
    if tokens_evaluated is None:
        tokens_evaluated = timings.get("prompt_n")
    tokens_predicted = final_obj.get("tokens_predicted")
    if tokens_predicted is None:
        tokens_predicted = timings.get("predicted_n")
    # In llama-server /completion, timings.cache_n is the true prompt-cache hit count
    # (prompt_n + cache_n == tokens_evaluated). Top-level tokens_cached is total KV tokens in slot.
    prompt_cache_hit_tokens = timings.get("cache_n")
    slot_tokens_cached = final_obj.get("tokens_cached")

    stopped_eos = bool(final_obj.get("stopped_eos", False))
    stopped_limit = bool(final_obj.get("stopped_limit", False))
    stopped_word = bool(final_obj.get("stopped_word", False))
    stop_type = final_obj.get("stop_type")
    if stop_type:
        stop_reason = str(stop_type)
    elif stopped_limit:
        stop_reason = "limit"
    elif stopped_eos:
        stop_reason = "eos"
    elif stopped_word:
        stop_reason = "word"
    else:
        stop_reason = "unknown"

    client_gen_tps = None
    if (
        tokens_predicted is not None
        and tokens_predicted > 1
        and decode_window_ms is not None
        and decode_window_ms > 0
    ):
        client_gen_tps = round((tokens_predicted - 1) / (decode_window_ms / 1000.0), 3)

    full_text = "".join(chunks_text)
    return {
        "t_req_mono_ns": t_req_ns,
        "t_first_token_mono_ns": t_first_token_ns,
        "t_done_mono_ns": t_done_ns,
        "ttft_ms": ttft_ms,
        "e2e_ms": e2e_ms,
        "decode_window_ms": decode_window_ms,
        "client_gen_tps": client_gen_tps,
        "server_prompt_n": timings.get("prompt_n"),
        "server_prompt_ms": timings.get("prompt_ms"),
        "server_prompt_tps": timings.get("prompt_per_second"),
        "server_predicted_n": timings.get("predicted_n"),
        "server_predicted_ms": timings.get("predicted_ms"),
        "server_gen_tps": timings.get("predicted_per_second"),
        "server_cache_n": prompt_cache_hit_tokens,
        "tokens_evaluated": tokens_evaluated,
        "tokens_predicted": tokens_predicted,
        "tokens_cached": prompt_cache_hit_tokens,
        "slot_tokens_cached": slot_tokens_cached,
        "stop_reason": stop_reason,
        "stopped_eos": stopped_eos,
        "stopped_limit": stopped_limit,
        "stopped_word": stopped_word,
        "sse_data_events": sse_data_events,
        "sse_token_count": len(token_rel_ms),
        "sse_token_rel_ms": token_rel_ms,
        "output_chars": len(full_text),
        "output_preview": full_text[:240],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="pd-bench end-to-end inference benchmark")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--server-pid", type=int, default=0)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--prompts-sha256", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata-json", type=Path, default=None)
    parser.add_argument("--hw", default="Apple M5 16GB")
    parser.add_argument("--backend", default="llama.cpp Metal")
    parser.add_argument("--model", default="gemma-4-12b-it")
    parser.add_argument("--quant", default="Q4_K_M")
    parser.add_argument("--model-repo", default="unsloth/gemma-4-12b-it-GGUF")
    parser.add_argument("--model-revision", default="")
    parser.add_argument("--model-sha256", default="")
    parser.add_argument("--llama-cpp-commit", default="")
    parser.add_argument("--n-predict", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--measured-runs", type=int, default=3)
    parser.add_argument("--cooldown-sec", type=float, default=15.0)
    parser.add_argument(
        "--swap-source",
        choices=["auto", "darwin", "linux", "none"],
        default="auto",
        help=(
            "Swap gate source. auto picks sysctl on macOS and /proc on Linux. "
            "'none' disables the swap gate explicitly (documented mode; runs are not flagged)."
        ),
    )
    parser.add_argument("--timeout-sec", type=float, default=600.0)
    parser.add_argument("--prompt-token-tolerance", type=int, default=0)
    parser.add_argument(
        "--server-log",
        type=Path,
        default=None,
        help=(
            "Captured llama-server stdout/stderr log for this run. The GPU-offload gate takes "
            "the device identity (`- CUDA0 : ... MiB`, `using device CUDA0 ...` or the MTL0 "
            "equivalents) from startup lines before the first request, plus every "
            "`offloaded X/Y layers to GPU` line from the whole log. If this log is supplied, "
            "device lines in metadata must match the log's startup lines."
        ),
    )
    parser.add_argument(
        "--server-metadata",
        type=Path,
        default=None,
        help=(
            "Optional server metadata JSON. It may supply offload counts (`runtime_observed`) "
            "and VRAM telemetry, and it may stand in for `--server-log` ONLY when it contains a "
            "sanitised startup excerpt plus the marker "
            "`\"startup_evidence_source\": \"llama-server-log\"` (schema: that key, next to a "
            "`sanitized_startup_evidence` or `startup_evidence` array of server-log lines). "
            "Preserve the first request marker if present. `nvidia-smi` listings "
            "(`nvidia_smi_gpu_csv`) supply host telemetry."
        ),
    )
    parser.add_argument(
        "--gpu-offload-verified",
        action="store_true",
        help=(
            "Deprecated self-assertion. A valid GPU-offload gate now requires --server-log "
            "(and/or --server-metadata) evidence; passing this without evidence marks every run "
            "invalid with reason gpu_offload_verified_without_evidence."
        ),
    )
    args = parser.parse_args()

    prompts_sha256 = verify_prompts_hash(args.prompts, args.prompts_sha256)
    prompts = load_prompts(args.prompts)

    health = http_get_json(args.host, args.port, "/health")
    if health.get("status") != "ok":
        raise RuntimeError(f"llama-server /health not ok: {health}")

    server_meta: dict[str, Any] = {}
    if args.metadata_json and args.metadata_json.exists():
        server_meta = json.loads(args.metadata_json.read_text(encoding="utf-8"))

    server_log_text: str | None = None
    if args.server_log is not None:
        if not args.server_log.exists():
            raise FileNotFoundError(f"--server-log not found: {args.server_log}")
        server_log_text = args.server_log.read_text(encoding="utf-8", errors="replace")
    evidence_meta: dict[str, Any] | None = None
    if args.server_metadata is not None:
        if not args.server_metadata.exists():
            raise FileNotFoundError(f"--server-metadata not found: {args.server_metadata}")
        evidence_meta = json.loads(args.server_metadata.read_text(encoding="utf-8"))

    gpu_evidence = collect_gpu_offload_evidence(server_log_text, evidence_meta)
    gpu_gate_reasons = evaluate_gpu_offload_gate(
        gpu_evidence, args.backend, args.gpu_offload_verified
    )
    device = None
    if not gpu_gate_reasons:
        expected_id = _backend_device_id(args.backend)
        accepted_ids = (expected_id,) if expected_id else ("CUDA0", "MTL0")
        device = next(d for d in gpu_evidence["devices"] if d["id"] in accepted_ids)
    print(
        f"[pd-bench] GPU-offload evidence: offloaded={gpu_evidence['offloaded_layers']}/"
        f"{gpu_evidence['total_layers']} full={gpu_evidence['full_offload']} "
        f"cuda_visible={gpu_evidence['cuda_visible']} metal_visible={gpu_evidence['metal_visible']} "
        f"sources={gpu_evidence['sources']} -> "
        f"{'OK' if not gpu_gate_reasons else ','.join(gpu_gate_reasons)}",
        flush=True,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output {args.output}; write each run into a fresh, "
            "exclusive directory so prior raw runs are never destroyed."
        )

    total_runs = args.warmup_runs + args.measured_runs
    print(
        f"[pd-bench] Starting benchmark: {len(prompts)} prompts x "
        f"({args.warmup_runs} warmup + {args.measured_runs} measured), "
        f"prompts_sha256={prompts_sha256[:12]}..."
    )

    for p_idx, p in enumerate(prompts):
        prompt_id = p["id"]
        category = p["category"]
        target_tokens = int(p["target_tokens"])
        prompt_text = p["prompt"]

        for r_idx in range(total_runs):
            is_warmup = r_idx < args.warmup_runs
            run_id = f"warmup_{r_idx + 1}" if is_warmup else str(r_idx - args.warmup_runs + 1)

            swap_before = read_swap_usage(args.swap_source)
            vram_before = read_nvidia_vram()
            sampler = MemorySampler(args.server_pid, interval_sec=0.1)
            sampler.start()
            started_utc = datetime.now(timezone.utc).isoformat()
            error_msg = None
            result: dict[str, Any] = {}

            try:
                result = run_single_completion(
                    host=args.host,
                    port=args.port,
                    prompt_text=prompt_text,
                    n_predict=args.n_predict,
                    temperature=args.temperature,
                    seed=args.seed,
                    timeout=args.timeout_sec,
                )
            except Exception as exc:  # noqa: BLE001
                error_msg = str(exc)

            mem_stats = sampler.stop()
            swap_after = read_swap_usage(args.swap_source)
            vram_after = read_nvidia_vram()

            swap_before_mb = swap_before["used_mb"]
            swap_after_mb = swap_after["used_mb"]
            swap_delta_mb = (
                round(swap_after_mb - swap_before_mb, 3)
                if swap_before_mb is not None and swap_after_mb is not None
                else None
            )

            invalid_reasons: list[str] = []
            if error_msg is not None:
                invalid_reasons.append(f"request_error:{error_msg}")
            else:
                if args.swap_source != "none":
                    if swap_before_mb is None or swap_after_mb is None:
                        invalid_reasons.append("swap_unreadable")
                    else:
                        if swap_before_mb > 0.0 or swap_after_mb > 0.0:
                            invalid_reasons.append("nonzero_swap")
                        if swap_delta_mb is not None and swap_delta_mb > 0.0:
                            invalid_reasons.append("swap_increased")

                tc = result.get("tokens_cached")
                if tc is None or tc != 0:
                    invalid_reasons.append(f"cache_hit_or_unknown:{tc}")

                # A stream that only carries the final stats frame (no token-bearing event)
                # has no first-token timestamp, so its TTFT is undefined and must not be
                # treated as a valid latency sample.
                invalid_reasons.extend(first_token_gate_reasons(result))

                tp = result.get("tokens_predicted")
                if tp != args.n_predict:
                    invalid_reasons.append(f"gen_tokens_mismatch:{tp}!={args.n_predict}")

                if result.get("stop_reason") != "limit":
                    invalid_reasons.append(f"stop_reason:{result.get('stop_reason')}")

                te = result.get("tokens_evaluated")
                if te is None or abs(int(te) - target_tokens) > args.prompt_token_tolerance:
                    invalid_reasons.append(f"prompt_tokens_mismatch:{te}!={target_tokens}")

                invalid_reasons.extend(gpu_gate_reasons)
            record = {
                "project": "pd-bench",
                "timestamp_utc": started_utc,
                "os": platform.platform(),
                "hw": args.hw,
                "backend": args.backend,
                "model": args.model,
                "quant": args.quant,
                "model_repo": args.model_repo,
                "model_revision": args.model_revision,
                "model_sha256": args.model_sha256,
                "llama_cpp_commit": args.llama_cpp_commit,
                "prompts_sha256": prompts_sha256,
                "server_config": server_meta,
                "request_params": {
                    "n_predict": args.n_predict,
                    "temperature": args.temperature,
                    "seed": args.seed,
                    "cache_prompt": False,
                    "stream": True,
                },
                "prompt_id": prompt_id,
                "category": category,
                "prompt_len_target": target_tokens,
                "run_id": run_id,
                "is_warmup": is_warmup,
                "swap_before_mb": swap_before_mb,
                "swap_after_mb": swap_after_mb,
                "swap_delta_mb": swap_delta_mb,
                "swap_total_mb": swap_after["total_mb"],
                "swap_raw_before": swap_before["raw"],
                "swap_raw_after": swap_after["raw"],
                "swap_source": args.swap_source,
                "memory": mem_stats,
                "gpu_offload": {
                    "offloaded_layers": gpu_evidence["offloaded_layers"],
                    "total_layers": gpu_evidence["total_layers"],
                    "full_offload": gpu_evidence["full_offload"],
                    "cuda_visible": gpu_evidence["cuda_visible"],
                    "metal_visible": gpu_evidence["metal_visible"],
                    "device": device,
                    "evidence_sources": gpu_evidence["sources"],
                    "vram_samples": gpu_evidence["vram_samples"],
                    "gate_reasons": gpu_gate_reasons,
                },
                "valid": len(invalid_reasons) == 0,
                "invalid_reasons": invalid_reasons,
                "error": error_msg,
                **result,
            }
            if vram_before is not None or vram_after is not None:
                record["cuda_vram"] = {"before": vram_before, "after": vram_after}

            with args.output.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

            status_tag = "VALID" if record["valid"] else f"INVALID({','.join(invalid_reasons)})"
            peak_mem = mem_stats.get("peak_phys_footprint_gb")
            mem_label = f"{peak_mem:.2f}GB" if peak_mem is not None else "n/a"
            print(
                f"  [{prompt_id} | run={run_id}] "
                f"prompt_n={result.get('tokens_evaluated')} gen_n={result.get('tokens_predicted')} "
                f"stop={result.get('stop_reason')} cache={result.get('tokens_cached')} "
                f"TTFT={result.get('ttft_ms')}ms gen_tps(srv)={result.get('server_gen_tps')} "
                f"mem={mem_label} swap={swap_after_mb}MB -> {status_tag}",
                flush=True,
            )

            is_last_overall = (p_idx == len(prompts) - 1) and (r_idx == total_runs - 1)
            if not is_last_overall and args.cooldown_sec > 0:
                time.sleep(args.cooldown_sec)

    print(f"[pd-bench] Raw results written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
