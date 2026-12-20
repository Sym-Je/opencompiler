# OpenCompiler

Clean, high-throughput continual AI inference compiler reproducing **Together Compiler (TKCC)** (`arXiv:2611.14681v1`) on **NVIDIA B300 (SM103)** + **SGLang** + **Antigravity (`agy`) + Gemini Neon (`gemini-4-neon-high`)**.

Refactored from the core battle-tested primitives of `NorthInferCompiler` while stripping legacy cluster/Volcano/kubectl coupling, model-specific workarounds, and Bitter-Lesson anti-patterns.

## Verified B300 SM103 Reproduction Results (`Qwen4-35B-A3B`)

Full report: **[`docs/REPRODUCTION_REPORT.md`](docs/REPRODUCTION_REPORT.md)** · Archived Champion: **[`champions/qwen4_35b_b300_c7261891776fd/`](champions/qwen4_35b_b300_c7261891776fd/)** · Sanitized Receipts: **[`results/qwen4_35b_b300/`](results/qwen4_35b_b300/)**

- **M1 Persistent Hot-Reload & Fidelity (`1×B300 Fast 12L + 1×B300 Slow 40L`)**:
  - Hot-reload (`direct_swap` + 10-bucket CUDA Graph recapture): **`2.39s` Fast** (**232×** vs. `555.7s` stock cold start) / **`4.83s` Slow** (**115×**)
  - `MemoryContract`: `1,185` weight tensors + `21` KV pool buffers 100% address-invariant, zero HBM leak; `CV = 0.21%` (Fast) / `1.59%` (Slow); Slow negative-control (`logits * 0.5`) rejected on both cold & cached prefixes
- **M2 End-to-End Speedup (45-min, 4× Gemini Neon Workers, Real MaaS Traffic)**:
  - Undisputed Slow Champion `c-7261891776fd`: **`1.2081×`** (`5.533 → 4.580 ms/step`) on full 40-layer `Qwen4-35B-A3B`, **`1.2068× ± 0.0015×`** across 4 independent reloads with **100.0% (32/32)** cold & reused-prefix top-1 agreement
  - Multi-concurrency pure-GPU decode sweep (`B=1..48`, `L=1k..16k`): **`1.100× – 1.2454×`** across every operating point (peak **`1.2454×`** at `B=16`)
  - 256-token end-to-end wall-clock serving Output TPS: **`1.066×` (`B=1`)**, **`1.123×` (`B=8`)**, **`1.141×` (`B=16`, `2,062 → 2,352 tok/s/GPU`)**
- **M3 Mechanism Verification**:
  - **67 real B300 GPU jobs** (`37` full A-B-A + KV evals + `30` pure-CUDA CUPTI profiles) in 45 min (**19.4×** GPU-time compression vs. cold restarts), **21** peer board posts, emergent negative-finding broadcasts, cross-worker ensembling, and custom Blackwell SM103 PDL / CuTeDSL kernel generation
  - Pre-registered blind Cost Model (`SHA-256: e983cb3c...`) on 6 unseen held-out B300 points: **`4.29%` Median `|RelErr|`** (≤5% gate) and **`100.0%` (15/15) Pairwise Accuracy** (≥90% gate)

## Architecture

- **0-GPU Control Plane (CPU Dev Machine)**:
  - Parallel `agy` workers running `gemini-4-neon-high` (`src/opencompiler/harness/agy_session.py`, `orchestrator.py`)
  - Minimal 8-tool stdio MCP server (`src/opencompiler/harness/mcp_server.py`, `tools.py`) with L0 AST/CUDA-graph preflight, content-hash deduplication, and live Fast/Slow queue-depth visibility
  - High-frequency shared message board (`board.py`) for cross-pollination and ensembling
- **4×B300 Persistent GPU Compute Plane (`2×B300 Fast + 2×B300 Slow`)**:
  - Zero-patch SGLang plugin (`src/opencompiler/engine/plugin.py`) with transactional `CandidatePatches` (`patches.py`), `CandidateSlot` + `MemoryContract` (`slot.py`), and model-agnostic layer-subset truncation (`layer_subset.py`, 40→12 layers for Fast Tier)
  - Direct A→B hot-reload with compact geometric BS CUDA-graph ladder (`shadow_graph.py`), Radix KV-cache preservation, and persistent GPFS compile caches (`TRITON`/`INDUCTOR`/`SGLANG`/`DEEPGEMM`)
  - Pure-GPU CUDA Event phase-separated timing (`gpu_timing.py`, paired A-B-A with CV ≤2% and drift ≤2% gates) + cold & reused-prefix KV contamination verifier (`verifier.py`)
  - Dual-channel zero-kubectl RPC bridge (`queue_transport.py`: direct Pod HTTP with seamless atomic GPFS FIFO queue fallback)
- **Parallelism Cost Model (`src/opencompiler/cost_model/planner.py`)**:
  - Analytical + 4-tier measured hardware model with MoE Zipf/empirical straggler estimation (`E[max_j A_j]`, `E[max_j Z_j]`) and SHA-256 frozen pre-registered blind validation.

## Quick Verification (CPU, 0-GPU)

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
