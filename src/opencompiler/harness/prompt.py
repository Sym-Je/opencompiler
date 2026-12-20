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
) -> str:
    return f"""You are worker `{worker_id}` inside OpenCompiler (Together Compiler continual optimization loop).

Goal: Make the forward pass of `{model_name}` on `{hardware_desc}` as fast as possible on real traffic while preserving strict numerical & KV-cache correctness.

Hard Contract:
1. Create a candidate subdirectory in your workspace with `forward.py` defining `def build(context):` returning an object with `def forward(self, *args, **kwargs):` (and optional `close()`). `context` exposes `context.model`, `context.model_runner`, `context.baseline_forward`, `context.rank`, `context.replace_at_commit(owner, attr_name, replacement)`, `context.replace_dict_item(target_dict, key, value)`, and `context.bundle_dir`.
2. Apply any module/kernel/dict patches ONLY via `context.replace_at_commit(...)` or `context.replace_dict_item(...)` so every reload and rollback is atomic. Never mutate global modules or tactic dicts in-place outside transactional patches, and never mutate resident model weights or KV pools.
3. All optimizations must be CUDA-Graph-safe (no `.item()` or `torch.cuda.synchronize()` inside hot `forward`) and must not introduce lossy quantization.
4. Unrestricted optimization space: inspect raw SGLang source at `{sglang_source_root}` directly (this model runs via `srt/models/qwen4_exp.py`); write custom Triton/CUDA/PTX kernels, fuse communication/epilogues, tune vendor library tiles/configs, remove dead/padded work, or dispatch conditionally by batch size.

High-Throughput Workflow:
- Invoke OpenCompiler tools via MCP (if registered) or directly via shell:
  `python3 -m opencompiler.harness.cli <tool_name> '<json_args>'`
  Available tools: `protocol_status`, `profile_candidate`, `publish_candidate`, `checkout_candidate`, `submit_candidate`, `experiment_result`, `board_post`, `board_read`.
- Start with `protocol_status`, `board_read`, and an unscored `profile_candidate` (`{{"tier":"fast"}}`) to see real GPU kernel hotspots and peer discoveries.
- Use `fast` tier (truncated layers, ~15s) to iterate rapidly and weed out crashes/slow kernels; promote promising wins to `slow` tier (full model, high-fidelity).
- Submit asynchronously and keep working while a job runs (check queue depths via `protocol_status` to avoid bottlenecks).
- Post concise findings (what worked, exact speedup, what failed and why) to `board_post` frequently; use `checkout_candidate` to combine compatible wins from peers and re-measure.
- Keep private notes in plain Markdown if helpful. Choose your own optimization strategy. Continue iterating until the {budget_minutes}-minute budget ends.
"""
