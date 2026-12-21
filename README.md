# OpenCompiler

A minimal, model-agnostic, high-throughput, ultra-low-variance **continual AI inference compiler** reproducing and extending **Together Compiler (TKCC)** (`arXiv:2611.14681v1`) on **SGLang** + **Antigravity (`agy`) + Gemini Neon (`gemini-4-neon-high`)**.

Built around the **Bitter Lesson** first principles: zero model-specific hacks, zero hardcoded GPU architectures or personal paths, zero prescribed optimization playbooks, and zero redundant network/orchestration layers—just unrestricted engine source access, sub-0.06% variance ground-truth measurement, crash-isolated kernel iteration, and high-frequency multi-agent collaboration.

> **Paper Reproduction Tag**: The full multi-GPU paper reproduction snapshot (including the blind analytical Cost Model `4.29%` Med `|RelErr|` / `100%` Pairwise Accuracy) is preserved at git tag **`v1-paper-repro`**. `main` focuses on the lean, general-purpose single-GPU **v3.2 (`gen-20`)** compiler engine with configurable multi-BS/Prefill/Joint objectives.

---

## Verified Hardware Evolution (`v1 → v3.1 / gen-16`)

Measured on resident single-GPU **NVIDIA B300 SXM6 AC (`sm_103`)** Fast (`12L`) + Slow (`40L`) tiers targeting `Qwen4-35B-A3B` on real production MaaS traffic:

| Metric | v1 Baseline (Paper Repro) | v3.1 (`gen-16`) Current | Proof Receipt |
| :--- | :---: | :---: | :--- |
| **Slow Paired A-B-A Variance (`max CV`)** | `1.402%` (drift `1.765%`) | **`0.0456%`** (drift `0.0059%`, **30× lower**, 3× below paper's `0.14%`) | [`v31_gen16_slim_proof.json`](results/qwen4_35b_b300/v31_gen16_slim_proof.json) |
| **Locked Full-Model 40L Decode Speedup** | `1.2081×` (`4.580 ms/step`) | **`1.4245×`** (`3.7975 ms/step`, `CV ≤ 0.145%`, `drift ≤ 0.060%`) | [`v3_champion_locked_eval.json`](results/qwen4_35b_b300/v3_champion_locked_eval.json) |
| **Fast Tier Queue Wait (median)** | `114.9s` (serial `nvcc` lock) | **`0.13s`** (**880× faster**, 4-way CPU compile + `_YieldableGpuLock`) | [`v2_gen14_throughput_proof.json`](results/qwen4_35b_b300/v2_gen14_throughput_proof.json) |
| **Cold Custom CUDA Compile Time** | `~45s` (`load_inline`) | **`3.3s`** (**13× faster**, C-ABI `compile_cuda_raw` + unified CAS) | [`v2_gen14_throughput_proof.json`](results/qwen4_35b_b300/v2_gen14_throughput_proof.json) |
| **Crash Isolation (`bench_kernel`)** | In-process (4 restarts / 38m) | **Subprocess-isolated (`0` SGLang restarts)** | [`kernel_bench.py`](src/opencompiler/engine/kernel_bench.py) |
| **Prefill Regression Protection** | Unchecked (allowed `-10.6%` Prefill regressions) | **Slow `Prefill >= 0.95×` hard gate + Champion `B∈{1,8,16,32}` snapshot** | [`v3_gen15_instruments_proof.json`](results/qwen4_35b_b300/v3_gen15_instruments_proof.json) |
| **Zero-Privilege Hardware Microscope** | None (`ncu` blocked in non-privileged pods) | **Warm/Cold-L2 + auto `est_min_out_gbps` + `ptxas` SM occupancy/limiter + SASS mix** | [`v31_gen16_slim_proof.json`](results/qwen4_35b_b300/v31_gen16_slim_proof.json) |
| **Critical-Path CUPTI Attribution** | Raw kernel totals | **Phase- & BS-Aware (`phase='prefill'|'decode'`, `batch_size`) Frontier-Sweep (`inv_err=0.0ms`) + Contrastive Diff** | [`v32_configurable_objective_proof.json`](results/qwen4_35b_b300/v32_configurable_objective_proof.json) |
| **Workload Objective & Audit** | Fixed single `B=8` Decode only | **Config-driven `decode` (single/multi-BS `GeoMean`), `prefill`, `joint` (`Prefill^w × Decode^(1-w)`), single-GPU mode & `eval.audit`** | [`v32_configurable_objective_proof.json`](results/qwen4_35b_b300/v32_configurable_objective_proof.json) |
| **Core Footprint & Hardcodes** | 31 files / 6,575L + 8 env/HW hardcodes | **28 files / 6,179L, `0` personal path / GPU / model hardcodes** | [`tests/test_opencompiler_core.py`](tests/test_opencompiler_core.py) |

---

## Verified B300 SM103 Results (`Qwen4-35B-A3B`)

Full report: **[`docs/REPRODUCTION_REPORT.md`](docs/REPRODUCTION_REPORT.md)** · Archived v3 Champion: **[`champions/qwen4_35b_b300_c9ea51a0dd8a0/`](champions/qwen4_35b_b300_c9ea51a0dd8a0/)** · Archived v1 Champion: **[`champions/qwen4_35b_b300_c7261891776fd/`](champions/qwen4_35b_b300_c7261891776fd/)** · Receipts: **[`results/qwen4_35b_b300/`](results/qwen4_35b_b300/)**

- **v3 Locked Lossless 40L Champion `c-9ea51a0dd8a0`** ([`v3_champion_locked_eval.json`](results/qwen4_35b_b300/v3_champion_locked_eval.json)):
  - **2× Independent Locked Slow Reproducibility**: **`1.4234×` (`3.800 ms`, `CV=0.145%`, `drift=0.055%`)** and **`1.4255×` (`3.795 ms`, `CV=0.124%`, `drift=0.060%`)** → mean **`1.4245×`** (`3.7975 ms/step`)
  - **Prefill (`extend`)**: **`0.9789× – 1.0075×`** (passes `≥0.95×` non-regression gate across all runs)
  - **Multi-Concurrency 40L (`B=1..32`)**: **`B1: 1.536×`**, **`B8: 1.517×`**, **`B16: 1.352×`**, **`B32: 1.165×`**
  - **Strict Lossless Verification**: `100%` Cold & Cached KV top-1 agreement, `100%` step-1 decode top-1 (`79.7%` 8-step exact token match), `0` Host Nodes across `4,499` CUDA graph kernel nodes, `1,185` weights + `21` KV pool tensors 100% pointer-invariant.
- **v3.1 (`gen-16`) Post-Slimming Live B300 Proof** ([`v31_gen16_slim_proof.json`](results/qwen4_35b_b300/v31_gen16_slim_proof.json)):
  - Pure filesystem queue (`http_url=None`), auto-detected `sm_103a`, Fast C-ABI `bench_kernel` (`est_min_out_gbps=655.4 GB/s`, `100%` occupancy, `0` spill), Slow `noop` **`CV=0.0456%` / `drift=0.0059%`**, and `100%` valid warm replay of `c-9ea51a0dd8a0` (`CV=0.059%`, `drift=0.065%`, `Prefill=0.9671×`).
- **v3.2 (`gen-20`) Configurable Objective & Held-Out Blind Audit** ([`v32_configurable_objective_proof.json`](results/qwen4_35b_b300/v32_configurable_objective_proof.json), [`v3_truth_audit_unseen_e2e.json`](results/qwen4_35b_b300/v3_truth_audit_unseen_e2e.json)):
  - Live Fast phase/BS CUPTI separates pure Prefill (`phase='prefill', B=1` → top1 `_sparse_gqa_prefill`) from high-BS Decode (`phase='decode', B=32` → top1 MoE `swiGlu` BMM);
  - Live Slow `objective={mode: "decode", batch_sizes: [1, 8, 32]}` scores `c-9ea51a0dd8a0` at **`1.4050×` `multi_bs_geomean`** (`B1=1.5409×, B8=1.5471×, B32=1.1633×`, `CV=0.108%`, `Prefill=0.9735×`);
  - Unseen held-out Dec-14 variable-length blind audit (64 reqs, `1k–64k` chars, 0% overlap): **`1.3351×`** 13-cell Decode GeoMean (`B=1..64 × L=1k..16k`), `100%` Cold/Cached top-1, `82.0%` 8-step greedy decode match.
- **v1 Baseline Reproduction (`v1-paper-repro` tag)**: M1 (`2.39s`/`4.83s` hot-reload vs `555.7s` cold start), M2 (`c-7261891776fd` `1.2081×`, `1.141×` 256-tok E2E TPS), and M3 (`4.29%` blind Cost Model Med `|RelErr|`, `100%` pairwise accuracy) all passed.

---

## Clean Architecture

- **0-GPU Control Plane** — [`src/opencompiler/harness/`](src/opencompiler/harness/)
  - Parallel `agy` workers on `gemini-4-neon-high` with transient OAuth retry & periodic context rotation (`agy_session.py`, `orchestrator.py`).
  - Minimal 46-line Bitter-Lesson prompt (`prompt.py`), single CLI tool entrypoint (`cli.py`, `tools.py`, 9 atomic primitives), and shared message board (`board.py`).
- **Model-Agnostic Single-GPU Dual-Tier Engine** — [`src/opencompiler/engine/`](src/opencompiler/engine/)
  - **Zero-Patch SGLang Plugin** (`plugin.py`, `slot.py`, `patches.py`, `shadow_graph.py`, `graph_audit.py`, `scratch_arena.py`, `layer_subset.py`): atomic `replace_at_commit` / `replace_dict_item` hot-reload, `MemoryContract`, `0`-Host-Node `libcudart` graph audit, `StaticScratchArena`, and model-agnostic layer truncation (`layers` / `transformer.h` / `num_hidden_layers` / `num_layers`).
  - **Ultra-Low-Variance Oracle & Self-Calibrating Gates** (`worker_server.py`, `gpu_timing.py`, `verifier.py`, `queue_transport.py`): atomic filesystem FIFO queue (`FileQueueTransport`), GPU-only real-traffic Token Lock + pure `FullCudaGraphBackend.replay()` CUDA event bracketing + 10% trimmed mean, fail-fast boot-calibrated KV/hidden/`decode8_bs8` gates, Prefill non-regression guard, and champion Multi-BS snapshots.
  - **Isolated Compiler & Zero-Privilege Microscope** (`jit_cas.py`, `kernel_bench.py`, `cupti_critical_path.py`): 4-way parallel CPU `nvcc` compilation with `_YieldableGpuLock`, subprocess-isolated GPU `bench_kernel`, unified lock-free CAS (`compile_cuda` & `compile_cuda_raw` C-ABI) with `ptxas` 0-spill / SM occupancy / `nm -D` / SASS mix audits, and Frontier-Sweep Critical-Path CUPTI with automatic contrastive diffs.
- **Generic Launchers** — [`scripts/run_tier.py`](scripts/run_tier.py), [`scripts/supervisor_ctl.py`](scripts/supervisor_ctl.py), [`scripts/b300_resident_supervisor.py`](scripts/b300_resident_supervisor.py).

---

## Quick Verification (CPU, 0-GPU)

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
