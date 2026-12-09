# LLM Inference Benchmark: Prefill/Decode — Apple M5 vs NVIDIA T4 (`llm-inference-benchmark-m5-vs-t4`)

## 1. TL;DR

- **The T4 measured lower latency and higher decode throughput on every prompt in this suite:** M5 TTFT is **1.5–2.5×** the T4, and T4 decode throughput is **22–38%** higher (medians of 3 measured runs per prompt).
- Same hash-locked `Q4_K_M` model and same `llama.cpp` commit, but the two machines differ in hardware, OS, driver, toolchain and backend build, and the three token budgets are filled with different content (a QA question, a summarization document, a code review). Read the comparison as a description of these two configurations, not as an isolated Metal-versus-CUDA result.

---

## 2. Experimental Setup (shared)

Both platforms ran the identical hash-locked model, prompts and request protocol, but they differ in hardware, OS, driver, toolchain and backend build. Platform-specific environment and memory accounting live in [§3](#3-apple-m5-16-gb-unified-memory-metal) and [§4](#4-nvidia-tesla-t4-google-colab-cuda).

| Component | Locked Value |
|---|---|
| Inference Engine | `llama.cpp` commit `d2640767401fd480bd939b18209b460b57a648a4` (2026-12-08) |
| Model Source | [`unsloth/gemma-4-12b-it-GGUF`](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF) |
| Model Revision | `fc034cfff751157913579611efad8462ac1be606` |
| Model File | `gemma-4-12b-it-Q4_K_M.gguf` (7,121,861,440 bytes / 7.12 GB; text-only, no `mmproj`) |
| Model SHA-256 | `0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42` |
| Prompts File | [`prompts/prompts.jsonl`](prompts/prompts.jsonl) (exact 128 / 1024 / 4096 tokens via `llama-tokenize`) |
| Prompts SHA-256 | `882d38db563001c2972984e19b1418520494b02a2cb7907e1e8dc683cefd5220` ([`prompts/prompts.sha256`](prompts/prompts.sha256)) |
| Runtime Config | `-c 8192 -ngl 99 -np 1 --cache-ram 0 -sps 0.0 --no-webui --no-warmup`, `n_batch=2048`, `n_ubatch=512`, `flash_attn=auto`, KV `f16` (default) |
| Decode Config | `n_predict=256`, `temperature=0`, `seed=42`, `cache_prompt=false` |
| Protocol | 1 warmup + 3 measured runs per prompt (15 s cooldown between runs) |

The three prompts are fixed-length synthetic performance payloads (a QA-style question, a summarization-style document, and a code-review-style snippet), truncated or padded to exactly 128 / 1024 / 4096 tokens with `llama-tokenize`; they are not writing-quality samples, and the generated output is not a writing or code-review sample.

### 2.1 Measurement Methodology & Formulas

1. **TTFT (`ttft_ms`):**
   Measured on the same host over loopback (`127.0.0.1`) using Python's monotonic clock (`time.monotonic_ns()`), excluding model load time and warmup:
   $$\text{TTFT}_{\text{ms}} = \frac{t_{\text{first\_token}} - t_{\text{req}}}{10^6}$$
   where $t_{\text{req}}$ is recorded immediately before writing the HTTP `POST /completion` request and $t_{\text{first\_token}}$ is recorded upon receiving the first SSE `data:` frame containing a generated token. Server-side `timings.prompt_ms` and per-token SSE arrival timestamps (`sse_token_rel_ms`) are logged in `results/raw_runs.jsonl` for auditing.

2. **Decode Throughput (`gen_tps`):**
   - Server-side: `timings.predicted_per_second` from `llama-server`.
   - Client-side cross-check:
     $$\text{gen\_tps}_{\text{client}} = \frac{N_{\text{gen}} - 1}{(t_{\text{done}} - t_{\text{first\_token}}) / 10^9}$$
   Both are stored in `results/results.csv` and `results/summary.csv`. Client decode throughput is blank when `--n-predict 1`.

### 2.2 Validity Gates

- Prompt caching is disabled at three layers: server `--cache-ram 0`, server `-sps 0.0`, and per-request `"cache_prompt": false`, then verified via `timings.cache_n == 0`.
- Swap is read before and after every individual request — via `/usr/sbin/sysctl vm.swapusage` on macOS and `/proc/meminfo` (falling back to `/proc/swaps`) on Linux; `--swap-source none` is an explicit, documented mode that skips the swap gate on platforms where it cannot be read. On CUDA, device VRAM is sampled with `nvidia-smi` before and after each request when available. Any run with non-zero swap, cache hits, early EOS, or unverified/self-asserted GPU offload is flagged `valid=false` with explicit `invalid_reasons`.
- Full GPU offload is **verified from captured evidence, not asserted**. `bench.py --server-log <llama-server.log>` reads **every** `offloaded X/Y layers to GPU` line (whole log) and requires `Y > 0` with `X == Y`; a second distinct X/Y pair is `gpu_offload_conflicting`, a partial line is `gpu_offload_partial:X/Y`, and a non-positive line (e.g. `0/0`) is `gpu_offload_nonpositive:X/Y`.
- **Device identity comes from the `llama-server` startup log.** The gate needs a line before the first request naming the backend device and reporting positive memory, such as `- CUDA0 : Tesla T4 (14912 MiB, …)`, `using device CUDA0 (…)`, or the `MTL0` equivalent. A memory breakdown row qualifies if it names the device and shows a positive model allocation. An absent or zero-memory device yields `cuda_device_missing` or `metal_device_missing`. `metal_alloc_mib: 0` also fails the Metal gate. `nvidia-smi` and `device_vram_*` samples provide telemetry. Each new raw run records the device accepted by the GPU gate under `gpu_offload.device`, with its ID, name, memory, log line and source.
- **A marked excerpt can supply device identity when the full log is unavailable.** For `--server-metadata`, preserve the startup lines in `sanitized_startup_evidence` or `startup_evidence` and set `"startup_evidence_source": "llama-server-log"`. The macOS launcher builds its excerpt from the same readiness snapshot that it passes as `--server-log`. The excerpt preserves the first request marker if present and all captured offload counts. With both inputs, a startup device line in the excerpt must match a startup line in the full log, after trimming whitespace and redacting user paths. A mismatch yields `gpu_device_conflicting`. Offload counts supplied in `runtime_observed` must also agree with the captured counts.
- A bare `--gpu-offload-verified` with no evidence, partial or conflicting offload, a missing device, or an unstarted (post-request-only) device line marks every run `valid=false` (`gpu_offload_verified_without_evidence`, `gpu_offload_partial:X/Y`, `cuda_device_missing`, …).
- Every run must contain at least one token-bearing SSE event and a computed TTFT. A stream carrying only the final stats frame yields `sse_token_count=0`, `ttft_ms=null`, and the reason `no_first_token_event`. In the summary CSV, `valid_runs` counts valid measured runs with TTFT, including one-token runs and older valid rows with TTFT that omit the event count. Each metric uses the available values from those runs. The per-run CSV preserves the validity flags recorded in the input.
- Exact fixed-length decode is verified against the requested token count (256 by default) and `stop_type == "limit"`.

---

## 3. Apple M5 (16 GB unified memory, Metal)

| Component | Locked Value |
|---|---|
| Hardware | Apple M5, 16 GB unified memory |
| GPU Working-Set Budget | `MTL0` recommended maximum working set `12,124 MiB` (llama.cpp log) |
| OS / Compiler | macOS Darwin arm64; exact Apple Clang version not captured in the committed build record |
| Build Flags | `-DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF` |

Shared model, prompts, runtime config and protocol: [§2](#2-experimental-setup-shared).

The M5 build is characterised by the recorded CMake flags and the `llama.cpp` commit only; no compiler-version or `cmake --version` line was committed for this machine, so an exact `AppleClang` version is deliberately not asserted here.

Values report **median (min–max)** across the 3 measured runs (`n=3`; tail percentiles such as p95 are intentionally omitted for `n=3`).

| Prompt (Category) | Input Tokens | TTFT ms<br>median (min–max) | Server Prefill ms<br>median | Gen tok/s<br>median (min–max) | Peak RSS GiB<br>median | Peak Dirty Footprint GiB<br>median (min–max) | Gen Tokens | Stop Reason | Cache Hits (`cache_n`) | Max Swap MB | Valid Runs |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|
| `qa_128` (QA) | 128 | **514.86** (506.40–515.57) | 506.37 | **15.64** (15.58–15.66) | 7.376 | 0.844 (0.844–0.844) | 256, 256, 256 | `limit` × 3 | 0 | 0.00 | 3/3 |
| `summary_1024` (Summarization) | 1024 | **3501.24** (3446.99–3817.65) | 3474.36 | **15.42** (14.87–15.76) | 7.785 | 1.288 (1.288–1.288) | 256, 256, 256 | `limit` × 3 | 0 | 0.00 | 3/3 |
| `code_4096` (Code Review) | 4096 | **16465.59** (16287.72–16576.57) | 16454.99 | **13.57** (13.52–13.86) | 7.954 | 1.456 (1.456–1.456) | 256, 256, 256 | `limit` × 3 | 0 | 0.00 | 3/3 |

### 3.1 macOS Memory Accounting

`llama.cpp` memory-maps (`mmap`) the 6.63 GiB GGUF file as clean read-only file-backed pages, while allocating KV cache and Metal compute scratchpads as dirty/anonymous/graphics memory. Three separate quantities are reported here and must not be conflated:

- **GPU working-set budget:** `llama.cpp` reports `MTL0`'s *recommended maximum working set* as `12,124 MiB` (the `MTL0` row of its memory-breakdown output). That is the driver's recommended upper bound on the process working set — not the machine's physical memory and not memory that was consumed.
- **Process footprints** (polled from the `llama-server` PID every 100 ms via macOS `libproc`, `proc_pid_rusage`, `RUSAGE_INFO_V4`):
  - **`peak_rss_gb` (`ri_resident_size`):** total resident working set including mmap'd model weights (`7.38–7.95 GiB`).
  - **`peak_mem_gb` (`ri_phys_footprint`):** dirty/anonymous + Metal graphics footprint, measured at `0.844 / 1.288 / 1.456 GiB` for the `128 / 1024 / 4096`-token prompts. Over the same three points `peak_rss_gb` reads `7.376 / 7.785 / 7.954 GiB`. Both quantities increase monotonically with prompt size; the data record that trend but do not by themselves establish what drives it (for example, KV-cache growth is a plausible but unverified explanation, not something these three points can confirm).
- **Server allocations:** `llama-server`'s self-reported Metal buffers total `7,514 MiB = 6,776 MiB` model `+ 608 MiB` KV cache (`128 MiB` global + `480 MiB` SWA) `+ 129 MiB` compute, recorded as `metal_alloc_gb` (`7.338 GiB`). This is the process's own allocation — not the working-set budget.

### 3.2 Data Hygiene & Jitter Observations

- **All hard validity gates passed (9/9 measured runs):**
  - Full GPU offload verified in startup logs: `offloaded 49/49 layers to GPU` on `MTL0 (Apple M5)` (`7514 MiB` total Metal allocation = `6776 MiB` model + `608 MiB` KV cache [`128 MiB` global + `480 MiB` SWA] + `129 MiB` compute).
  - Zero swap verified via `sysctl vm.swapusage` before and after every run (`total = 0.00M, used = 0.00M, free = 0.00M`).
  - Zero prompt cache reuse verified on every run (`timings.cache_n == 0`, `timings.prompt_n == tokens_evaluated`).
  - Exact fixed-length decode verified on every run (`256/256` tokens, `stop_type == "limit"`, no early EOS truncation).
  - Client loopback decode throughput (`gen_tps_client`) matched server-reported `timings.predicted_per_second` to within `0.001 tok/s` across all runs.
- **Jitter > 5% (preserved transparently, not filtered):**
  - `qa_128` jitter: TTFT `1.78%`, decode `0.48%`.
  - `code_4096` jitter: TTFT `1.75%`, decode `2.54%` (with gradual warmup-to-run drift `14.71 → 13.86 → 13.57 → 13.52 tok/s`).
  - `summary_1024` jitter: TTFT **`10.59%`** (`3446.99–3817.65 ms`) and decode **`5.79%`** (`14.87–15.76 tok/s`), driven by run 3 (`3817.65 ms` / `14.87 tok/s`). This pattern is consistent with sustained Metal GPU thermal throttling or transient OS background scheduling on a 16 GB laptop; all raw runs are retained unmodified in [`results/raw_runs.jsonl`](results/raw_runs.jsonl).

---

## 4. NVIDIA Tesla T4 (Google Colab, CUDA)

The identical locked artifacts (model SHA-256, prompts, `llama.cpp` commit `d264076…`) ran on a Google Colab **Tesla T4 (15,360 MiB, CUDA 13.0, `sm_75`)** on 2026-12-09 under the same runtime config and protocol as [§2](#2-experimental-setup-shared). All **9/9 measured runs were valid**, with **zero swap** and **`cache_n=0`** in every run.

| Component | Locked Value |
|---|---|
| Device | Tesla T4 (compute capability 7.5), 15,360 MiB VRAM, Google Colab hosted Linux |
| Host | Colab VM, 2 vCPU |
| OS / Toolchain | Linux x86_64, CUDA `13.0.88`, GCC `13.3.0`, NVIDIA driver `580.82.07` |
| Build Flags | `-DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF` |
| Binary Evidence | `cuobjdump` found 153 `sm_75` images |
| Model Offload | `49/49` layers on `CUDA0`, Flash Attention enabled |

The downloaded GGUF was `7,121,861,440` bytes and matched the same SHA-256 as the shared artifacts in [§2](#2-experimental-setup-shared).

Values report **median (min–max)** across the 3 measured runs (`n=3`). VRAM is sampled at request boundaries.

| Prompt | TTFT ms<br>median (min–max) | Gen tok/s<br>median (min–max) | VRAM MiB<br>before/after measured requests | Valid Runs |
|---|---:|---:|---:|---:|
| `qa_128` (128) | **349.58** (343.71–375.86) | **21.56** (20.38–22.29) | 7653–7667 | 3/3 |
| `summary_1024` (1024) | **1909.06** (1861.38–1920.20) | **18.90** (18.00–18.90) | 7671 | 3/3 |
| `code_4096` (4096) | **6636.30** (6602.09–6768.77) | **18.18** (18.12–18.52) | 7671 | 3/3 |

Peak request-boundary VRAM was **7,671 MiB of 15,360 MiB**, as recorded in the run logs; `nvidia-smi` confirmed the `llama-server` PID `29851`.

### 4.1 Data Hygiene & Observations

- All **9 measured requests and 3 warmups passed**: every T4 request had the exact locked input token count, 256 generated tokens and token-bearing SSE events, `stop=limit`, `cache_n=0`, zero swap before and after, and zero request errors.
- The largest absolute client/server throughput difference across the measured requests was `0.00353 tok/s`.
- TTFT jitter by prompt: `qa_128` `9.20%`, `summary_1024` `3.08%`, `code_4096` `2.51%`; decode jitter: `8.85%`, `4.75%`, `2.22%`. All runs are retained unmodified.
- CUDA and Metal outputs differed in each prompt cohort (generated characters per request: `1184 / 1441 / 1120` on T4 vs `850 / 1452 / 1141` on M5).
- The job ran on one hosted VM with two vCPUs; 1-, 5-, and 15-minute load averages were `1.83, 2.27, 2.50` when inference began and `0.89, 1.24, 1.95` at the end. The benchmark ran from `06:05:51` to about `06:11:50` UTC.

Full detail, raw runs and logs: [`results/colab-t4/`](results/colab-t4/).

---

## 5. Cross-Platform Comparison

Both columns use the same locked model, prompts and request protocol, but the machines differ in hardware, OS, driver, toolchain and backend build.

| Component | Apple M5 | NVIDIA Tesla T4 |
|---|---|---|
| Device | Apple M5 SoC (`MTL0`) | Tesla T4, compute capability 7.5 (Google Colab) |
| Memory | 16 GB unified memory (`MTL0` recommended maximum working set `12,124 MiB`) | 15,360 MiB VRAM (`llama.cpp` reports 14,912 MiB total) |
| Backend + Build Flags | `llama.cpp` Metal — `-DGGML_METAL=ON`, `-DCMAKE_BUILD_TYPE=Release` | `llama.cpp` CUDA — `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`, `-DCMAKE_BUILD_TYPE=Release` |
| OS / Driver / Toolchain | macOS Darwin arm64 (exact Apple Clang version not in committed build record) | Linux x86_64, CUDA `13.0.88`, GCC `13.3.0`, driver `580.82.07` |
| Host CPU | Apple M5 SoC (unified CPU/GPU memory) | 2 vCPU Colab VM |
| Model Offload | `49/49` layers on `MTL0` (`-ngl 99`) | `49/49` layers on `CUDA0` (`-ngl 99`), Flash Attention enabled |

| Prompt (Input Tokens) | M5 TTFT | M5 gen tok/s | T4 TTFT | T4 gen tok/s | T4 Valid Runs |
|---|---:|---:|---:|---:|---:|
| `qa_128` (128) | 515 ms | 15.6 | **350 ms** | **21.6** | 3/3 |
| `summary_1024` (1024) | 3.50 s | 15.4 | **1.91 s** | **18.9** | 3/3 |
| `code_4096` (4096) | 16.47 s | 13.6 | **6.64 s** | **18.2** | 3/3 |

Reading the table: the T4 measured lower TTFT and higher decode throughput on every prompt in this suite — M5 TTFT is **1.5–2.5×** the T4, and T4 decode throughput is **22–38%** higher per tier. The two systems differ in hardware, OS, driver, toolchain and backend build, and the three prompts differ in content as well as length, so these are descriptive ratios for these two configurations rather than a measurement of Metal-versus-CUDA in isolation. The T4 ran the full model with **49/49 layers offloaded**, Flash Attention enabled, and a maximum request-boundary VRAM of **7,671 MiB of 15,360 MiB**. The M5 numbers are the v1 Metal baseline from [§3](#3-apple-m5-16-gb-unified-memory-metal); both sides report the **median of 3 measured runs** (identical model, prompts and commit).

### 5.1 Three Prompt Sizes: Longer Prefill, Roughly Stable Decode

The three cohorts are distinct prompts of different length *and* content (a 128-token QA question, a 1024-token summarization document and a 4096-token code review), not points on one controlled scaling sweep. Across them, M5 TTFT rises `0.51 s → 3.50 s → 16.47 s` while M5 decode stays roughly flat (`15.64 → 15.42 → 13.57 tok/s`); the T4 shows the same qualitative pattern, with TTFT `350 ms → 1.91 s → 6.64 s` and decode in a narrow `18.2–21.6 tok/s` band. Whether prefill is compute-bound and decode is memory-bandwidth-bound remains a roofline *hypothesis*: this dataset contains no hardware GPU counters (utilization, memory-bus activity, achieved FLOPs) that could confirm or refute it, so no counter-verified claim is made about the cause of the TTFT growth.

### 5.2 What the Numbers Do and Don't Imply

These are single-concurrent-request results (one slot, `-np 1`; the `n_batch=2048` / `n_ubatch=512` values are decode micro-batch sizes, not concurrency) on two specific machines and toolchains, each measured 3 times. Because hardware, OS, driver, toolchain and backend build all differ between the two columns — while both platforms run the same three hash-locked prompts, whose content differs across the size groups (a QA question, a summarization document and a code review) — the comparison cannot attribute the gap to Metal versus CUDA or to any single factor. The roofline discussion in §5.1 is a hypothesis with no counter evidence collected, not a counter-verified finding. The numbers do not establish throughput under concurrent requests; they do support the narrower, descriptive claim that, for this model and these three prompts, the T4 configuration measured lower prefill latency and higher decode throughput than the M5 configuration.

---

## 6. Reproduction

### A. Regenerate CSV Tables from Raw Logs (No GPU Required)

Write regenerated tables to an exclusive `results/recompute-<UTC timestamp>/` directory and diff them against the committed CSVs — never overwrite the tracked reference files:

```bash
OUT="results/recompute-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$OUT" || exit 1   # exclusive; abort on collision so old data is never overwritten
python3 scripts/summarize.py \
  --input results/raw_runs.jsonl \
  --results-csv "$OUT/results.csv" \
  --summary-csv "$OUT/summary.csv"
python3 scripts/summarize.py \
  --input results/colab-t4/raw_runs.jsonl \
  --results-csv "$OUT/t4-results.csv" \
  --summary-csv "$OUT/t4-summary.csv"
diff results/results.csv "$OUT/results.csv"
diff results/summary.csv "$OUT/summary.csv"
diff results/colab-t4/results.csv "$OUT/t4-results.csv"
diff results/colab-t4/summary.csv "$OUT/t4-summary.csv"
```

All four `diff`s should be empty: `summarize.py` reproduces the committed CSVs byte-for-byte from the committed raw logs. It refuses to overwrite an existing output file, and refuses the four tracked reference CSVs (`results/results.csv`, `results/summary.csv`, `results/colab-t4/results.csv`, `results/colab-t4/summary.csv`) without `--force`; normal regeneration always targets a fresh directory.

### B. Full Local Rerun on Apple Silicon (Metal)

1. **Build `llama.cpp` at the pinned commit:**
   ```bash
   mkdir -p .local/models
   git clone https://github.com/ggml-org/llama.cpp.git .local/llama.cpp
   git -C .local/llama.cpp checkout d2640767401fd480bd939b18209b460b57a648a4
   cmake -S .local/llama.cpp -B .local/llama.cpp/build \
     -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
     -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF
   cmake --build .local/llama.cpp/build --config Release -j "$(sysctl -n hw.ncpu)" \
     --target llama-server llama-cli llama-tokenize
   ```

2. **Download and verify the GGUF model:**
   ```bash
   curl -fL -o .local/models/gemma-4-12b-it-Q4_K_M.gguf \
     "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-Q4_K_M.gguf"
   echo "0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42  .local/models/gemma-4-12b-it-Q4_K_M.gguf" | shasum -a 256 -c -
   ```

3. **Verify zero swap and execute the benchmark into a fresh, exclusive output directory:**
   ```bash
   sysctl vm.swapusage
   RESULTS_DIR="results/rerun-$(date -u +%Y%m%dT%H%M%SZ)-$(printf '%04x' "$RANDOM")" ./scripts/run_local.sh
   ```
   *(If `RESULTS_DIR` is left unset, `run_local.sh` creates a unique `results/rerun-<UTC timestamp>-<random>/` itself. Every run must use a directory that does not yet exist: creation is exclusive (`mkdir`, never `mkdir -p` over existing output) and the runner refuses any tracked results path, so the committed reference CSVs and raw runs are never overwritten — they are only regenerated into a separate directory from raw logs (§6A). The GPU-offload gate reads the captured `server.log` via `--server-log`; the deprecated `--gpu-offload-verified` flag is no longer passed. If macOS has residual swap from prior sessions, reboot and run before opening heavy apps so `vm.swapusage` reports `used = 0.00M`. Set `ALLOW_NONZERO_SWAP=1` only for diagnostic runs; those runs are automatically marked `valid=false`.)*

### C. Rerun on NVIDIA T4 (Google Colab, CUDA)

Same model, prompts and `llama.cpp` commit as [§2](#2-experimental-setup-shared), on the same T4 hardware described in [§4](#4-nvidia-tesla-t4-google-colab-cuda).

1. **Build `llama.cpp` with CUDA for `sm_75`:**
   ```bash
   git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
   git -C llama.cpp checkout d2640767401fd480bd939b18209b460b57a648a4
   cmake -S llama.cpp -B llama.cpp/build \
     -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
     -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF
   cmake --build llama.cpp/build --config Release -j"$(nproc)" \
     --target llama-server llama-cli llama-tokenize
   ```

2. **Download and verify the same GGUF:**
   ```bash
   mkdir -p model
   curl -fL -o model/gemma-4-12b-it-Q4_K_M.gguf \
     "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-Q4_K_M.gguf"
   echo "0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42  model/gemma-4-12b-it-Q4_K_M.gguf" | sha256sum -c -
   ```

3. **Start a fresh `llama-server`** (no warmup, no prompt cache, one slot), capturing its startup log to `server.log` — this log is the GPU-offload evidence:
   ```bash
   ./llama.cpp/build/bin/llama-server -m model/gemma-4-12b-it-Q4_K_M.gguf \
     -c 8192 -ngl 99 -np 1 -b 2048 -ub 512 -fa auto -ctk f16 -ctv f16 \
     --cache-ram 0 -sps 0.0 --log-verbosity 4 \
     --host 127.0.0.1 --port 18080 --no-webui --no-warmup \
     2>&1 | tee server.log
   ```
   *(Leave the server running in this shell. The next step reads the `offloaded X/Y layers to GPU` line and a `CUDA0` device line from before the first request. You can also supply a matching metadata JSON via `--server-metadata`. To use metadata on its own, follow the marked excerpt format in §2.2.)*

4. **Run the harness against it** (second shell; `bench.py` connects to the running server). Write to a fresh, exclusive directory so the tracked reference run in `results/colab-t4/` is never overwritten, and pass the captured server log as offload evidence:
   ```bash
   OUT="results/rerun-colab-$(date -u +%Y%m%dT%H%M%SZ)-$(printf '%04x' "$RANDOM")"
   mkdir "$OUT" || exit 1   # exclusive; abort on collision so old data is never overwritten
   python3 scripts/bench.py \
     --host 127.0.0.1 --port 18080 \
     --prompts prompts/prompts.jsonl --prompts-sha256 prompts/prompts.sha256 \
     --output "$OUT/raw_runs.jsonl" \
     --server-log server.log \
     --hw "Tesla T4" --backend "llama.cpp CUDA" \
     --model-sha256 0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42 \
     --llama-cpp-commit d2640767401fd480bd939b18209b460b57a648a4 \
     --cooldown-sec 15
   python3 scripts/summarize.py --input "$OUT/raw_runs.jsonl" \
     --results-csv "$OUT/results.csv" --summary-csv "$OUT/summary.csv"
   ```

   The GPU-offload gate is satisfied only when `server.log` shows every `offloaded X/Y` line agreeing on `Y > 0` with `X == Y` **and** a `CUDA0` device line from startup (before the first request) that reports non-zero memory; a missing/incomplete log, a partial or conflicting offload line, an absent/zero-memory CUDA device, or a device line that appears only after requests began marks every run `valid=false` instead of silently passing. `nvidia-smi` listings (`nvidia_smi_gpu_csv`) are telemetry and do not satisfy the device check. There is no self-asserted override. On Linux, `bench.py` reads swap from `/proc/meminfo` (falling back to `/proc/swaps`) and records it in the same total/used/free MB shape as macOS, so the swap gate is enforceable; `--swap-source none` is an explicit, documented mode that disables that gate. When `nvidia-smi` is present, device VRAM is sampled before and after every request and stored as `cuda_vram`. The `--cooldown-sec 15` matches the protocol in [§2](#2-experimental-setup-shared) (the default is also 15 s on both platforms).

   The reference run used one Colab T4 (2 vCPU, 15,360 MiB VRAM); the exact build log, server logs and per-request data are in [`results/colab-t4/`](results/colab-t4/).

---

## 7. Scope & Limitations

- **Single concurrent request, single slot (`-np 1`) only:** Results characterize single-user latency and decode speed on `llama.cpp` Metal (M5) and `llama.cpp` CUDA (T4) and do **not** extrapolate to multi-user serving throughput, continuous batching, or PagedAttention engines (vLLM / TensorRT-LLM). Here `n_batch=2048` / `n_ubatch=512` are the prompt/decode micro-batch sizes; they are not a concurrency setting.
- **Deferred to `v1.1`:** `Q8_0` / larger models, multi-slot concurrency, perplexity evaluation, and standalone `llama-bench` microbenchmarks.

---

## 8. License

The code and documentation in this repository are released under the [MIT License](LICENSE). The benchmarked artifacts keep their own licences: `llama.cpp` is MIT-licensed, and the pinned Gemma 4 model and its GGUF conversion are licensed under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) per the [model card](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/tree/fc034cfff751157913579611efad8462ac1be606) (the GGUF metadata records `general.license = apache-2.0`).

---

## Appendix: Repository Layout, Raw Data & Logs

```text
llm-inference-benchmark-m5-vs-t4/
├── prompts/
│   ├── prompts.jsonl          # Hash-locked 128 / 1024 / 4096 token workloads (QA, summarization, code)
│   └── prompts.sha256         # SHA-256 lock file verified at runtime
├── results/
│   ├── raw_runs.jsonl         # Sanitized per-run raw telemetry (warmup + measured, SSE timestamps)
│   ├── results.csv            # Per-run flat table generated from raw_runs.jsonl
│   ├── summary.csv            # Per-prompt median & min-max summary generated from raw_runs.jsonl
│   ├── server_metadata.json   # Sanitized startup config & GPU offload evidence
│   └── colab-t4/              # NVIDIA T4 (Colab) run: report, CSVs, raw runs, build/server logs
├── scripts/
│   ├── build_prompts.py       # Rebuilds/verifies exact token counts with llama-tokenize
│   ├── bench.py               # Loopback SSE benchmark runner + libproc memory & swap sampler
│   ├── summarize.py           # Deterministic aggregator: raw_runs.jsonl -> results.csv + summary.csv
│   ├── test_gates.py          # Regression checks for GPU-offload, first-token and summary gates
│   └── run_local.sh           # End-to-end macOS Metal benchmark runner
└── README.md
```

- **M5 raw data:** [`results/raw_runs.jsonl`](results/raw_runs.jsonl) · [`results/results.csv`](results/results.csv) · [`results/summary.csv`](results/summary.csv) · [`results/server_metadata.json`](results/server_metadata.json)
- **T4 raw data and logs:** [`results/colab-t4/report.md`](results/colab-t4/report.md) · [`results/colab-t4/raw_runs.jsonl`](results/colab-t4/raw_runs.jsonl) · [`results/colab-t4/results.csv`](results/colab-t4/results.csv) · [`results/colab-t4/summary.csv`](results/colab-t4/summary.csv) · [`results/colab-t4/server_metadata.json`](results/colab-t4/server_metadata.json) · [`results/colab-t4/benchmark.log`](results/colab-t4/benchmark.log) · [`results/colab-t4/prepare.log`](results/colab-t4/prepare.log) · [`results/colab-t4/server-full.log`](results/colab-t4/server-full.log) · [`results/colab-t4/cuda-binary.txt`](results/colab-t4/cuda-binary.txt)
- **Remote-archive manifest:** [`results/colab-t4/artifact-sha256.json`](results/colab-t4/artifact-sha256.json) records SHA-256 hashes for the downloaded Colab artifacts, including five files that are not committed to this repository (`prepare.pid`, `prepare.exit`, `benchmark.pid`, `benchmark.exit`, `smoke.exit`). It is a manifest for the remote archive, not a complete list of repository files.
