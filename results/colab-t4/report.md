# Google Colab T4 inference benchmark

The v1 workload completed on one Colab Tesla T4 on 2026-12-09. All nine measured requests and three warmups passed. The T4 values below describe this single-request deployment. The M5 columns reproduce the independent v1 reference on Metal. [T4 summary](summary.csv) · [M5 v1 summary](../summary.csv)

## Measurements

TTFT is timed with the monotonic clock over the Colab VM's loopback interface. Decode throughput is `llama-server`'s `timings.predicted_per_second`. Each cell gives the median and full measured range, excluding the warmup.

| Prompt | T4 TTFT (ms) | T4 decode (tok/s) | M5 v1 TTFT (ms) | M5 v1 decode (tok/s) | T4 valid |
|---|---:|---:|---:|---:|---:|
| `qa_128` | 349.58 (343.71–375.86) | 21.56 (20.38–22.29) | 514.86 (506.40–515.57) | 15.64 (15.58–15.66) | 3/3 |
| `summary_1024` | 1909.06 (1861.38–1920.20) | 18.90 (18.00–18.90) | 3501.24 (3446.99–3817.65) | 15.42 (14.87–15.76) | 3/3 |
| `code_4096` | 6636.30 (6602.09–6768.77) | 18.18 (18.12–18.52) | 16465.59 (16287.72–16576.57) | 13.57 (13.52–13.86) | 3/3 |

| Prompt size (tokens) | T4 VRAM (MiB, before/after measured requests) | Generated characters per T4 / M5 request |
|---:|---:|---:|
| 128 | 7653–7667 | 1184 / 850 |
| 1024 | 7671 | 1441 / 1452 |
| 4096 | 7671 | 1120 / 1141 |

The CUDA and Metal outputs differed in each prompt cohort. Every T4 request had the exact locked input token count, 256 generated tokens and token-bearing SSE events, `stop=limit`, `cache_n=0`, and zero swap before and after. There were zero request errors. The largest absolute client/server throughput difference across the measured requests was 0.00353 tok/s. [Raw runs](raw_runs.jsonl) · [Per-request CSV](results.csv) · [Benchmark log](benchmark.log)

## Runtime and protocol

- Colab reported one Tesla T4 with compute capability 7.5, 15,360 MiB of VRAM and driver `580.82.07`. The Release build used CUDA `13.0.88`, GCC `13.3.0` and `CMAKE_CUDA_ARCHITECTURES=75`. `cuobjdump` found 153 `sm_75` images. The actual `llama-server` PID `29851` appeared in `nvidia-smi`, the server log showed 49/49 layers offloaded and Flash Attention enabled, and the maximum observed request-boundary VRAM use was 7671 MiB of 15360 MiB. VRAM samples are taken at request boundaries. The M5 memory columns use the macOS `libproc` sampler. [Runtime metadata](server_metadata.json) · [Build and device log](prepare.log) · [CUDA binary evidence](cuda-binary.txt) · [Server log](server-full.log)
- The workload used the locked QA, summarization, and code-review prompts, targeting 128, 1,024, and 4,096 tokens respectively. `llama.cpp` was pinned to `d2640767401fd480bd939b18209b460b57a648a4`. The downloaded `gemma-4-12b-it-Q4_K_M.gguf` was 7,121,861,440 bytes. Both the remote artifact and the accepted Mac model matched SHA-256 `0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42`. The locked prompts matched SHA-256 `882d38db563001c2972984e19b1418520494b02a2cb7907e1e8dc683cefd5220`. [Model revision](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/tree/fc034cfff751157913579611efad8462ac1be606) · [Remote model check](model.sha256) · [Prompt lock](../../prompts/prompts.sha256)
- The smoke test ran on a separate server process on the same T4, generating 16 tokens from the 128-token prompt with a TTFT of 429.434 ms. The formal run used a fresh server with `-c 8192 -ngl 99 -np 1 -b 2048 -ub 512 -fa auto -ctk f16 -ctv f16 --cache-ram 0 -sps 0.0 --no-warmup`. The workload used `temperature=0`, `seed=42`, `n_predict=256`, `cache_prompt=false`, and one warmup plus three measured requests per prompt in v1 order, with 15 seconds between requests. [Smoke result](smoke.json) · [Runtime metadata](server_metadata.json)
- The job used one hosted VM with two vCPUs. The 1-, 5-, and 15-minute load averages were 1.83, 2.27, and 2.50 when inference began and 0.89, 1.24, and 1.95 at the end. The full benchmark ran from 06:05:51 to about 06:11:50 UTC. The results reflect this VM, CUDA backend, and sample of three measured requests per prompt. [Runtime metadata](server_metadata.json) · [Raw runs](raw_runs.jsonl)

## Colab usage and release

`google-colab-cli` `0.8.1` used a single T4 allocation request with capacity retries disabled. The pre-allocation check ran at 04:36:22 UTC and the session was stopped and released at 06:19:32 UTC. Eighteen remote files were downloaded and their SHA-256 hashes verified before `colab stop`. The subsequent server-side `colab sessions` and `colab usage` checks showed zero active assignments. [Before](colab-before.txt) · [After](colab-after.txt) · [Artifact SHA-256 manifest](artifact-sha256.json)
