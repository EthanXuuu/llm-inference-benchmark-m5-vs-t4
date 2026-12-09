#!/usr/bin/env bash
set -euo pipefail

# pd-bench: Local Mac (Apple Silicon Metal) single-request benchmark runner.
# Usage:
#   ./scripts/run_local.sh
#   RESULTS_DIR=results/rerun-20260101T000000Z-ab12cd ./scripts/run_local.sh
# Each run MUST write into a fresh, exclusive directory. If RESULTS_DIR is unset a
# unique `results/rerun-<UTC timestamp>-<random>` directory is created; an explicitly
# set RESULTS_DIR must not already exist. The runner refuses any tracked results path
# (the committed reference CSVs/raw runs are never overwritten). The GPU-offload gate
# parses the captured server log via `bench.py --server-log`; there is no self-asserted
# override.

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_SERVER="${LLAMA_SERVER:-${ROOT_DIR}/.local/llama.cpp/build/bin/llama-server}"
LLAMA_REPO="${LLAMA_REPO:-${ROOT_DIR}/.local/llama.cpp}"
MODEL_PATH="${MODEL_PATH:-${ROOT_DIR}/.local/models/gemma-4-12b-it-Q4_K_M.gguf}"
PROMPTS_FILE="${PROMPTS_FILE:-${ROOT_DIR}/prompts/prompts.jsonl}"
PROMPTS_SHA="${PROMPTS_SHA:-${ROOT_DIR}/prompts/prompts.sha256}"
RESULTS_DIR="${RESULTS_DIR:-}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18080}"
CTX_SIZE="${CTX_SIZE:-8192}"
NGL="${NGL:-99}"
SLOTS="${SLOTS:-1}"
N_PREDICT="${N_PREDICT:-256}"
TEMPERATURE="${TEMPERATURE:-0.0}"
SEED="${SEED:-42}"
WARMUP_RUNS="${WARMUP_RUNS:-1}"
MEASURED_RUNS="${MEASURED_RUNS:-3}"
COOLDOWN_SEC="${COOLDOWN_SEC:-15}"
MODEL_REPO="${MODEL_REPO:-unsloth/gemma-4-12b-it-GGUF}"
MODEL_REVISION="${MODEL_REVISION:-fc034cfff751157913579611efad8462ac1be606}"
ALLOW_NONZERO_SWAP="${ALLOW_NONZERO_SWAP:-0}"

for arg in "$@"; do
  case "${arg}" in
    -h|--help)
      echo "Usage: $0"
      echo "  Writes raw_runs.jsonl/results.csv/summary.csv under a fresh RESULTS_DIR."
      echo "  Set RESULTS_DIR to a new, non-existent path; the runner fails if it exists."
      echo "  Tracked reference results are never written to."
      exit 0
      ;;
    *)
      echo "[pd-bench] ERROR: unknown argument: ${arg}" >&2
      exit 1
      ;;
  esac
done

if [[ ! -x "${LLAMA_SERVER}" ]]; then
  echo "[pd-bench] ERROR: llama-server not found or not executable: ${LLAMA_SERVER}" >&2
  exit 1
fi
if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "[pd-bench] ERROR: model file not found: ${MODEL_PATH}" >&2
  exit 1
fi
if [[ ! -f "${PROMPTS_FILE}" || ! -f "${PROMPTS_SHA}" ]]; then
  echo "[pd-bench] ERROR: prompts.jsonl or prompts.sha256 missing under ${ROOT_DIR}/prompts" >&2
  exit 1
fi

# Resolve a fresh, exclusive output directory (never overwrite existing output).
if [[ -z "${RESULTS_DIR}" ]]; then
  RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
  RUN_SUFFIX="$(python3 -c 'import secrets; print(secrets.token_hex(3))')"
  RESULTS_DIR="${ROOT_DIR}/results/rerun-${RUN_STAMP}-${RUN_SUFFIX}"
fi

if [[ -e "${RESULTS_DIR}" ]]; then
  echo "[pd-bench] ERROR: RESULTS_DIR already exists: ${RESULTS_DIR}" >&2
  echo "[pd-bench] Each run needs a fresh directory. Do not reuse or overwrite prior output." >&2
  exit 3
fi

# Refuse to write into any tracked reference path (committed evidence is read-only).
refuse_if_tracked() {
  local target="$1" rel
  if [[ "${target}" == "${ROOT_DIR}/"* ]]; then
    rel="${target#${ROOT_DIR}/}"
  else
    rel="$(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "${target}" "${ROOT_DIR}")"
  fi
  if git -C "${ROOT_DIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    if git -C "${ROOT_DIR}" ls-files --error-unmatch -- "${rel}" >/dev/null 2>&1; then
      echo "[pd-bench] ERROR: ${target} is a tracked reference file; refusing to write into it." >&2
      exit 3
    fi
  else
    case "${rel}" in
      results/raw_runs.jsonl|results/results.csv|results/summary.csv|results/server_metadata.json|results/colab-t4/*)
        echo "[pd-bench] ERROR: ${target} is a tracked reference file; refusing to write into it." >&2
        exit 3
        ;;
    esac
  fi
}
for f in raw_runs.jsonl results.csv summary.csv server_metadata.json server.log; do
  refuse_if_tracked "${RESULTS_DIR}/${f}"
done

# Exclusive create: mkdir (no -p) fails if the path already exists.
if ! mkdir "${RESULTS_DIR}"; then
  echo "[pd-bench] ERROR: could not create fresh RESULTS_DIR: ${RESULTS_DIR}" >&2
  exit 3
fi
echo "[pd-bench] Writing fresh results to ${RESULTS_DIR}"

SWAP_LINE="$(/usr/sbin/sysctl vm.swapusage)"
echo "[pd-bench] Pre-flight ${SWAP_LINE}"
SWAP_USED_MB="$(python3 -c '
import re, sys
s = sys.argv[1]
m = re.search(r"used\s*=\s*([0-9.]+)([KMG])", s)
if not m:
    print("999999")
else:
    v, u = float(m.group(1)), m.group(2)
    print(v * 1024.0 if u == "G" else (v / 1024.0 if u == "K" else v))
' "${SWAP_LINE}")"
if [[ "${ALLOW_NONZERO_SWAP}" != "1" ]]; then
  if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > 0.0 else 1)" "${SWAP_USED_MB}"; then
    echo "[pd-bench] ERROR: Non-zero swap detected (${SWAP_USED_MB} MB). Clear swap or set ALLOW_NONZERO_SWAP=1 (runs will be flagged invalid)." >&2
    exit 2
  fi
fi

LLAMA_COMMIT="$(git -C "${LLAMA_REPO}" rev-parse HEAD 2>/dev/null || echo unknown)"
MODEL_SHA256="$(shasum -a 256 "${MODEL_PATH}" | awk '{print $1}')"
HW_CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')"
HW_MEM_GB="$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))"
HW_LABEL="${HW_CHIP} ${HW_MEM_GB}GB"

TMP_LOG="$(mktemp "${TMPDIR:-/tmp}/pd-bench-server.XXXXXX")"
META_JSON="${RESULTS_DIR}/server_metadata.json"
SERVER_LOG="${RESULTS_DIR}/server.log"
SERVER_PID=""

cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  rm -f "${TMP_LOG}"
}
trap cleanup EXIT INT TERM

echo "[pd-bench] Starting llama-server (commit=${LLAMA_COMMIT:0:12}, ngl=${NGL}, c=${CTX_SIZE}, np=${SLOTS}, cache-ram=0, sps=0.0, port=${PORT})..."
"${LLAMA_SERVER}" \
  -m "${MODEL_PATH}" \
  -c "${CTX_SIZE}" \
  -ngl "${NGL}" \
  -np "${SLOTS}" \
  --cache-ram 0 \
  -sps 0.0 \
  --log-verbosity 4 \
  --host "${HOST}" \
  --port "${PORT}" \
  --no-webui \
  --no-warmup \
  >"${TMP_LOG}" 2>&1 &
SERVER_PID=$!

# Wait for /health
READY=0
for _ in $(seq 1 120); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "[pd-bench] ERROR: llama-server exited prematurely. Tail of log:" >&2
    tail -n 40 "${TMP_LOG}" >&2
    exit 1
  fi
  if curl -fsS "http://${HOST}:${PORT}/health" 2>/dev/null | grep -q '"ok"'; then
    READY=1
    break
  fi
  sleep 1
done

if [[ "${READY}" != "1" ]]; then
  echo "[pd-bench] ERROR: llama-server failed to become healthy within 120s." >&2
  tail -n 40 "${TMP_LOG}" >&2
  exit 1
fi

# Use the same readiness snapshot for the metadata excerpt and the benchmark gate.
cp "${TMP_LOG}" "${SERVER_LOG}"
python3 -B - "${ROOT_DIR}/scripts" "${SERVER_LOG}" "${META_JSON}" "${LLAMA_COMMIT}" "${MODEL_REPO}" "${MODEL_REVISION}" "${MODEL_SHA256}" "${CTX_SIZE}" "${NGL}" "${SLOTS}" <<'PY'
import json, re, sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from bench import _first_request_index, collect_gpu_offload_evidence, extract_startup_evidence

log_text = Path(sys.argv[2]).read_text(encoding="utf-8", errors="replace")
out_path = Path(sys.argv[3])
llama_commit, model_repo, model_rev, model_sha, ctx, ngl, slots = sys.argv[4:11]

evidence = collect_gpu_offload_evidence(log_text, None)
offloaded_layers = evidence["offloaded_layers"]
total_layers = evidence["total_layers"]
gpu_offload_full = evidence["full_offload"]
lines = log_text.splitlines()
startup_text = "\n".join(lines[:_first_request_index(lines)])
fa_match = re.search(r"flash_attn\s*=\s*(\S+)", startup_text)
nb_match = re.search(r"n_batch\s*=\s*(\d+)", startup_text)
nub_match = re.search(r"n_ubatch\s*=\s*(\d+)", startup_text)
ctk_match = re.search(r"type_k\s*=\s*'?([A-Za-z0-9_]+)'?", startup_text)
ctv_match = re.search(r"type_v\s*=\s*'?([A-Za-z0-9_]+)'?", startup_text)
# Parse llama-server status_change JSON memory breakdown if logged
metal_alloc_mib = None
metal_model_mib = None
metal_kv_mib = None
metal_compute_mib = None
mb_match = re.search(
    r"MTL0\s*\([^)]+\)\s*\|\s*\d+\s*=\s*\d+\s*\+\s*\(\s*(\d+)\s*=\s*(\d+)\s*\+\s*(\d+)\s*\+\s*(\d+)\)",
    startup_text,
)
if mb_match:
    metal_alloc_mib = int(mb_match.group(1))
    metal_model_mib = int(mb_match.group(2))
    metal_kv_mib = int(mb_match.group(3))
    metal_compute_mib = int(mb_match.group(4))
else:
    st_match = re.search(
        r'"name":"MTL0","model":(\d+),"context":(\d+),"compute":(\d+)',
        startup_text,
    )
    if st_match:
        mib = 1024.0 * 1024.0
        metal_model_mib = round(int(st_match.group(1)) / mib, 1)
        metal_kv_mib = round(int(st_match.group(2)) / mib, 1)
        metal_compute_mib = round(int(st_match.group(3)) / mib, 1)
        metal_alloc_mib = round(metal_model_mib + metal_kv_mib + metal_compute_mib, 1)

meta = {
    "project": "pd-bench",
    "llama_cpp_commit": llama_commit,
    "model_repo": model_repo,
    "model_revision": model_rev,
    "model_sha256": model_sha,
    "cli_flags": {
        "c": int(ctx),
        "ngl": int(ngl),
        "np": int(slots),
        "cache_ram_mib": 0,
        "slot_prompt_similarity": 0.0,
        "cache_prompt": False,
        "no_warmup": True,
    },
    "runtime_observed": {
        "offloaded_layers": offloaded_layers,
        "total_layers": total_layers,
        "gpu_offload_full": gpu_offload_full,
        "n_batch": int(nb_match.group(1)) if nb_match else None,
        "n_ubatch": int(nub_match.group(1)) if nub_match else None,
        "flash_attn": fa_match.group(1) if fa_match else None,
        "kv_type_k": ctk_match.group(1) if ctk_match else "f16 (default)",
        "kv_type_v": ctv_match.group(1) if ctv_match else "f16 (default)",
        "metal_alloc_mib": metal_alloc_mib,
        "metal_model_mib": metal_model_mib,
        "metal_kv_mib": metal_kv_mib,
        "metal_compute_mib": metal_compute_mib,
    },
    **extract_startup_evidence(log_text),
}
out_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"[pd-bench] GPU offload check: {offloaded_layers}/{total_layers} layers (full={gpu_offload_full})")
PY

python3 "${ROOT_DIR}/scripts/bench.py" \
  --host "${HOST}" \
  --port "${PORT}" \
  --server-pid "${SERVER_PID}" \
  --prompts "${PROMPTS_FILE}" \
  --prompts-sha256 "${PROMPTS_SHA}" \
  --output "${RESULTS_DIR}/raw_runs.jsonl" \
  --metadata-json "${META_JSON}" \
  --server-log "${SERVER_LOG}" \
  --hw "${HW_LABEL}" \
  --backend "llama.cpp Metal" \
  --model "gemma-4-12b-it" \
  --quant "Q4_K_M" \
  --model-repo "${MODEL_REPO}" \
  --model-revision "${MODEL_REVISION}" \
  --model-sha256 "${MODEL_SHA256}" \
  --llama-cpp-commit "${LLAMA_COMMIT}" \
  --n-predict "${N_PREDICT}" \
  --temperature "${TEMPERATURE}" \
  --seed "${SEED}" \
  --warmup-runs "${WARMUP_RUNS}" \
  --measured-runs "${MEASURED_RUNS}" \
  --cooldown-sec "${COOLDOWN_SEC}"

python3 "${ROOT_DIR}/scripts/summarize.py" \
  --input "${RESULTS_DIR}/raw_runs.jsonl" \
  --results-csv "${RESULTS_DIR}/results.csv" \
  --summary-csv "${RESULTS_DIR}/summary.csv"

echo "[pd-bench] Done. Outputs in ${RESULTS_DIR}/"
