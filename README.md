# OpenCompiler

Clean, high-throughput continual AI inference compiler reproducing **Together Compiler (TKCC)** (`arXiv:2611.14681v1`) on **4×NVIDIA B300 (SM103)** + **SGLang** + **Antigravity (`agy`) + Gemini Neon**.

Refactored from the core battle-tested primitives of `NorthInferCompiler` while stripping legacy cluster/Volcano/kubectl coupling, model-specific workarounds, and Bitter-Lesson anti-patterns.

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
