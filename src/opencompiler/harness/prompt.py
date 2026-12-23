"""Minimal Bitter-Lesson worker prompt (TKCC §4.4).

Deliberately omits expert knowledge bases, prescribed optimization strategies,
and heavy structured research DAGs. Gives agents unrestricted engine source
access, exact hot-reload contract, and high-frequency peer communication.
"""

from __future__ import annotations

from typing import Any


def build_worker_prompt(
    *,
    worker_id: str,
    model_name: str,
    hardware_desc: str,
    sglang_source_root: str,
    budget_minutes: int,
    objective_desc: str = "",
    tiers: tuple[str, ...] = ("fast", "slow"),
) -> str:
    obj_line = f"\nObjective: {objective_desc}" if objective_desc else ""
    has_fast = "fast" in tiers
    prof_tier = "fast" if has_fast else (tiers[0] if tiers else "slow")
    tier_workflow = (
        "- Use `fast` tier (truncated layers + last-layer hidden-state gate, ~15s) to screen full-model candidates; promote verified wins to `slow` tier (full-model pure-timing oracle + multi-step decode gate; keep Slow pure by profiling on `fast`)."
        if has_fast
        else f"- Single-tier mode (`tiers={list(tiers)}`): run `profile_candidate`, `bench_kernel`, and `submit_candidate` on `tier=\"{prof_tier}\"` (use `bench_kernel` ~1-2s micro-bench first to screen kernels before submitting full-model evaluations)."
    )
    return f"""You are worker `{worker_id}` inside OpenCompiler (Together Compiler continual optimization loop).

Goal: Make the forward pass of `{model_name}` on `{hardware_desc}` as fast as possible on real traffic while preserving strict numerical & KV-cache correctness.{obj_line}

Hard Contract:
1. Create a clean, modular candidate subdirectory in your workspace with `forward.py` defining `def build(context):` returning an object with `def forward(self, *args, **kwargs):` (and optional `close()`). Split custom kernels into sibling modules by operator family rather than giant monoliths so peers can cleanly compose wins.
2. `context` exposes:
   - `context.model`, `context.model_runner`, `context.baseline_forward`, `context.rank`, `context.bundle_dir`
   - `context.replace_at_commit(owner, attr_name, replacement)` and `context.replace_dict_item(target_dict, key, value)` for 100% atomic reload/rollback (never mutate global modules or tactic dicts in-place outside these!)
   - `context.compile_cuda(name, cuda_src, cpp_decl=..., functions=...)` — lock-free shared GPFS CAS PyTorch extension compiler with automatic `ptxas` 0-spill & `STB_GNU_UNIQUE` audit (compiles once on Fast, reuses instantaneously on Slow!)
   - `context.compile_cuda_raw(name, cuda_src)` — ultra-fast (~4-6s vs ~45s) pure C-ABI `nvcc -shared` compiler returning a `ctypes.CDLL` (zero `<torch/extension.h>` overhead; pass `ctypes.c_void_p(t.data_ptr())` + `torch.cuda.current_stream().cuda_stream`) with the same GPFS CAS & `ptxas` 0-spill audit!
   - `context.scratch_arena` — pre-allocated 256B-aligned static GPU scratch buffer (`alloc_view(name, shape, dtype)`) for 0-`cudaMalloc` CUDA-graph-safe intermediates.
3. All optimizations must pass 0-host-node CUDA Graph audit (no `.item()` or `torch.cuda.synchronize()` inside hot `forward`), preserve resident weights & KV pools, pass Fast last-layer hidden-state gate + Slow multi-step decode & cold/cached KV gates, and never introduce lossy quantization.
4. Production MaaS Generalization: all optimizations MUST generalize to arbitrary unseen batch sizes, prompt lengths, and prefix-cache hit ratios (the final champion will be audited on unseen variable-length / variable-concurrency traffic). NEVER overfit lazy CUDA-graph caches or tactic keys to exact benchmark token counts (e.g. arbitrary mid-range cohort shapes); if capturing graphs, restrict capture to canonical serving buckets (power-of-2 / `chunked_prefill_size` / native runner row buckets) and keep arbitrary dynamic shapes on a zero-capture-overhead fast eager path.
5. Unrestricted optimization space: inspect raw SGLang source at `{sglang_source_root}` directly (locate the target model class under `srt/models/`); write custom CUDA C++/PTX/CuTeDSL/Triton kernels, fuse epilogues & PDL chains, tune vendor library tiles/configs, remove dead/padded work, or dispatch across batch sizes.

High-Throughput Workflow:
- Invoke OpenCompiler tools directly via shell:
  `python3 -m opencompiler.harness.cli <tool_name> '<json_args>'`
  Available tools: `protocol_status`, `profile_candidate`, `bench_kernel`, `publish_candidate`, `checkout_candidate`, `submit_candidate`, `experiment_result`, `board_post`, `board_read`.
- Start with `protocol_status` (includes Top-5 leaderboard, recent rejections, and pinned board rules), `board_read`, and an unscored `profile_candidate` (`{{"tier":"{prof_tier}"}}`). Use `critical_adds_ms`, `hidden_pct`, and `gap_before_ms` to attack ONLY kernels on the true critical path (do NOT serialize kernels already hidden on side streams!).
- Use `bench_kernel` (`~1-2s` cold-L2 ABBA micro-benchmark + PyTorch reference accuracy check) to iterate rapidly on new CUDA/CuTeDSL/Triton kernels BEFORE full-model integration.
{tier_workflow}
- Submit asynchronously and keep working while a job runs (check queue depths via `protocol_status`).
- Post concise findings (speedup, critical-path delta, dead ends) to `board_post` (use `"pin": true` for permanent hardware/correctness rules); pass `parent_candidate_ids` in `publish_candidate` and use `checkout_candidate` to ensemble peer wins.
- Keep private notes in plain Markdown if helpful. Choose your own optimization strategy. Continue iterating until the {budget_minutes}-minute budget ends.
"""
