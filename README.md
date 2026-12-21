# OpenCompiler

A model-agnostic, high-throughput, ultra-low-variance **continual AI inference compiler** reproducing and extending **Together Compiler (TKCC)** (`arXiv:2611.14681v1`) on **SGLang** + **Antigravity (`agy`) + Gemini Neon (`gemini-4-neon-high`)**.

Built around the **Bitter Lesson** first principles: no model-specific hacks, no prescribed optimization playbooks, and no rigid search DAGs—just unrestricted engine source access, sub-0.1% variance ground-truth measurement, crash-isolated kernel iteration, and high-frequency multi-agent collaboration.

---

## Key Capabilities & Verified Hardware Evolution (`v1 → v3 / gen-15`)

Measured on resident single-GPU **NVIDIA B300 SXM6 AC (`sm_103`)** Fast (`12L`) + Slow (`40L`) tiers targeting `Qwen4-35B-A3B` on real production MaaS traffic:

| Metric | v1 Baseline (Paper Repro) | v3 (`gen-15`) Current | Proof Receipt |
| :--- | :---: | :---: | :--- |
| **Slow Paired A-B-A Variance (`max CV`)** | `1.402%` (drift `1.765%`) | **`0.052%`** (drift `0.011%`, **27× lower**, 2.7× below paper's `0.14%`) | [`v2_gen13_low_variance_proof.json`](results/qwen4_35b_b300/v2_gen13_low_variance_proof.json) |
| **Fast Tier Queue Wait (median)** | `114.9s` (serial `nvcc` lock) | **`0.14s`–`0.20s`** (**575× faster**, 4-way CPU compile + `_YieldableGpuLock`) | [`v2_gen14_throughput_proof.json`](results/qwen4_35b_b300/v2_gen14_throughput_proof.json) |
| **Cold Custom CUDA Compile Time** | `~45s` (`load_inline`) | **`3.3s`** (**13× faster**, C-ABI `compile_cuda_raw` + shared GPFS CAS) | [`v2_gen14_throughput_proof.json`](results/qwen4_35b_b300/v2_gen14_throughput_proof.json) |
| **Fast / Slow Full Eval Wall Time** | `~28s` / `~64s` (paper ref) | **`9.3s`** (3.0×) / **`23.1s`** (2.8×) | [`v2_gen14_throughput_proof.json`](results/qwen4_35b_b300/v2_gen14_throughput_proof.json) |
| **Crash Isolation (`bench_kernel`)** | In-process (4 restarts / 38m) | **Subprocess-isolated (`0` SGLang restarts)** | [`kernel_bench.py`](src/opencompiler/engine/kernel_bench.py) |
| **Prefill Regression Protection** | Unchecked (allowed `-10.6%` Prefill regressions) | **Slow `Prefill >= 0.95×` hard gate + Champion `B∈{1,8,16,32}` snapshot** | [`v3_gen15_instruments_proof.json`](results/qwen4_35b_b300/v3_gen15_instruments_proof.json) |
| **Zero-Privilege Hardware Microscope** | None (`ncu` blocked by container perms) | **Warm/Cold-L2 + HBM GB/s + `ptxas` SM occupancy & limiter + SASS mix** | [`v3_gen15_instruments_proof.json`](results/qwen4_35b_b300/v3_gen15_instruments_proof.json) |
| **Critical-Path CUPTI Attribution** | Raw kernel totals | **Frontier-Sweep Critical Path (`inv_err=0.0ms`) + Contrastive `Δcritical_ms` Diff** | [`v3_gen15_instruments_proof.json`](results/qwen4_35b_b300/v3_gen15_instruments_proof.json) |

---

## Verified Reproduction Results (`Qwen4-35B-A3B` on B300 SM103)

Full v1 reproduction report: **[`docs/REPRODUCTION_REPORT.md`](docs/REPRODUCTION_REPORT.md)** · Archived v1 Champion: **[`champions/qwen4_35b_b300_c7261891776fd/`](champions/qwen4_35b_b300_c7261891776fd/)** · Sanitized Receipts: **[`results/qwen4_35b_b300/`](results/qwen4_35b_b300/)**

### 1. v3 (`gen-15`) Continual Compilation Milestone *(Active 10.5h Campaign — Pending Post-Run Locked Verification)*
- **Verified Lossless Slow 40L Champion `c-e31a60dc3d9f`** (passing Cold KV + Cached KV + `decode8_bs8` + `0`-Host-Node CUDA Graph audit + Prefill guard):
  - **Real MaaS 40L Decode**: **`1.4001×`** (`5.407 → 3.862 ms/step`, **`CV = 0.054%`**)
  - **Real MaaS 40L Prefill (`extend`)**: **`1.0048×`** (`239.16 → 238.02 ms`, zero regression)
  - **Multi-Concurrency 40L Snapshot**: **`B=1: 1.5113×`** (`2.48 ms`), **`B=8: 1.4695×`** (`3.03 ms`), **`B=16: 1.3528×`** (`3.93 ms`), **`B=32: 1.1567×`** (`5.97 ms`), **GeoMean = `1.3654×`**

### 2. v1 Locked Baseline Reproduction (M1, M2, M3 All Passed)
- **M1 Persistent Hot-Reload (`1×B300 Fast 12L + 1×B300 Slow 40L`)**: `direct_swap` + 10-bucket CUDA Graph recapture in **`2.39s` Fast** (`232×` vs. `555.7s` cold start) / **`4.83s` Slow** (`115×`); `1,185` weight tensors + `21` KV pool buffers 100% address-invariant, zero HBM leak.
- **M2 End-to-End Speedup (45-min, 4× Gemini Neon Workers)**: Undisputed Slow Champion `c-7261891776fd` achieved **`1.2081×`** (`5.533 → 4.580 ms/step`), `1.2068× ± 0.0015×` across 4 independent reloads, `100%` (32/32) cold & cached top-1 agreement, `1.100×–1.2454×` across `B=1..48`, and `1.141×` 256-token serving Output TPS (`2,062 → 2,352 tok/s/GPU` at `B=16`).
- **M3 Mechanism & Cost Model**: Pre-registered blind Cost Model (`SHA-256: e983cb3c...`) achieved **`4.29%` Median `|RelErr|`** (≤5% gate) and **`100.0%` (15/15) Pairwise Accuracy** (≥90% gate).

---

## Architecture

- **0-GPU Control Plane (CPU Host)** — [`src/opencompiler/harness/`](src/opencompiler/harness/)
  - Parallel `agy` workers on `gemini-4-neon-high` with transient OAuth retry & context rotation (`agy_session.py`, `orchestrator.py`).
  - Minimal 46-line Bitter-Lesson prompt (`prompt.py`) and 9 atomic tools (`tools.py`, `cli.py`): `protocol_status`, `profile_candidate`, `bench_kernel`, `publish_candidate`, `checkout_candidate`, `submit_candidate`, `experiment_result`, `board_post`, `board_read`.
  - Shared message board (`board.py`) with pinned rules and live Top-5 leaderboard / rejection feedback.
- **Persistent Dual-Tier Single-GPU Compute Plane (`1×Fast + 1×Slow`)** — [`src/opencompiler/engine/`](src/opencompiler/engine/)
  - **Zero-Patch SGLang Plugin** (`plugin.py`, `slot.py`, `patches.py`, `shadow_graph.py`, `graph_audit.py`, `scratch_arena.py`): transactional `replace_at_commit` / `replace_dict_item` hot-reload, `MemoryContract` address-invariance checks, `0`-Host-Node `libcudart` CUDA Graph audit, `StaticScratchArena`, and model-agnostic layer truncation (`layer_subset.py`).
  - **Ultra-Low-Variance Oracle & Self-Calibrating Gates** (`worker_server.py`, `gpu_timing.py`, `verifier.py`): GPU-only real-traffic Token Lock on timed arms + class-level pure `FullCudaGraphBackend.replay()` CUDA event bracketing + 10% trimmed mean; boot-time self-calibrating Cold/Cached KV, Fast last-layer hidden-state, Slow `decode8_bs8`, and Prefill non-regression (`>=0.95×`) gates with fail-fast ordering.
  - **High-Throughput Isolated Compiler & Microscope** (`jit_cas.py`, `kernel_bench.py`, `cupti_critical_path.py`): 4-way parallel CPU `nvcc` compilation with `_YieldableGpuLock`, subprocess-isolated GPU `bench_kernel`, lock-free shared GPFS CAS (`compile_cuda` & `compile_cuda_raw` C-ABI) with `ptxas` 0-spill / occupancy / `nm -D` 0-`STB_GNU_UNIQUE` / `cuobjdump` SASS mix audits, and Frontier-Sweep Critical-Path CUPTI with automatic contrastive diffs.

---

## Quick Verification (CPU, 0-GPU)

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
