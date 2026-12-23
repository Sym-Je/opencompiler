"""Multi-`agy` Gemini Neon unattended orchestrator driving OpenInferX `lane-0..N`.

Grafts OpenCompiler's battle-tested multi-agent orchestration (parallel `AgyWorkerSession`,
transient OAuth/502 retry with jittered backoff, periodic context rotation, shared board
coordination, and live status dashboard) directly onto OpenInferX's `worktrees/lane-0..N`,
`oix-submit`, `oix-worker`, `oix-vmm`, and `oix-bench-kernel` (on dedicated spare GPUs).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import threading
import time
from pathlib import Path
from typing import Any

from ..engine.artifacts import atomic_json
from ..harness.agy_session import AgyWorkerSession, DEFAULT_MODEL


LANE_FOCUS_MAP: dict[str, str] = {
    "lane-0": (
        "**Primary Attack Focus (MLA Sparse Attention & Indexer & 48K Long-KV Prefill)**: "
        "Target `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py`, `sparse_mla_shard_q`, "
        "`indexer_sparse_logits`, MXFP4 indexer quant/dequant, FlashMLA prefill workspace/tiling, "
        "and R4 (`48K` cached prefix + `3.1K` suffix) KV-append / attention launch overhead."
    ),
    "lane-1": (
        "**Primary Attack Focus (MoE All2All & FP4/MXFP8 GEMM & Shared-Expert Overlap)**: "
        "Target `flashinfer_nvlink_one_sided` EP2 dispatch/combine, `trtllm_fp4_block_scale_moe` / "
        "MXFP8 GEMM selection, MoE router/topk/permute/unpermute glue kernels, and overlapping "
        "shared-expert compute with NVLink All2All across R2 (`B4 × 3.5K`) and R3 (`B8 × 4.8K`)."
    ),
    "lane-2": (
        "**Primary Attack Focus (Engram CPU-Offload Overlap & Norm/RoPE/Quant Fusion & Graph Glue)**: "
        "Target `vllm/models/deepseek_v41/` Engram layers `[1, 14]` CPU-offload H2D async prefetch/overlap, "
        "`norm_quant` / `act_quant` / residual-add / RoPE / mHC custom fusions, and eliminating "
        "unnecessary host-sync or eager Python glue in `FULL_AND_PIECEWISE` execution on R1/R2."
    ),
    "lane-3": (
        "**Primary Attack Focus (DSpark Prefill Cost & Chunked-Prefill / APC / Model-Runner Overhead)**: "
        "Target DSpark (`γ=5`) Prefill Context-KV compute/fusion overhead (preserving 100% Spec-KV integrity under `max_tokens=2`), "
        "prefix-cache block-table / slot-mapping host prep on R4 (`48K` APC hit), V1 `GPUModelRunner` "
        "input-prep / chunked-prefill scheduling overhead, and safe `launch_args` / `kernel_config` co-design."
    ),
}


def build_oix_lane_prompt(
    *,
    worker_id: str,
    lane_name: str,
    lane_dir: Path,
    exp_dir: Path,
    oix_root: Path,
    engine_python: str,
    model_name: str,
    hardware_desc: str,
    budget_minutes: int,
    bench_gpu_id: int | None,
    playbook_path: Path | None,
) -> str:
    bench_note = (
        f"You have dedicated spare GPU `CUDA_VISIBLE_DEVICES={bench_gpu_id}` for 1-3s isolated kernel micro-benchmarks "
        f"(`CUDA_VISIBLE_DEVICES={bench_gpu_id} {engine_python} {oix_root}/scripts/oix-bench-kernel --script <bench.py>`) "
        "without ever contending with the `oix-worker` E2E serving GPUs."
        if bench_gpu_id is not None
        else (
            "You run on the shared CPU host (no local GPU). Validate Python syntax locally with "
            "`python3 -m py_compile <modified_files>` before committing, then submit directly to the "
            "remote 4xB300 Dual-Pool GPU workers via `oix-submit`."
        )
    )
    lane_focus = LANE_FOCUS_MAP.get(
        lane_name,
        "**Primary Attack Focus**: Attack the highest-impact Prefill bottleneck across R1-R4.",
    )
    pb_line = (
        f"- Domain playbook: `{playbook_path}` (read once for B300 / DeepSeek-V4.1-Flash / vLLM-MaaS reference).\n"
        if playbook_path is not None and playbook_path.is_file()
        else ""
    )
    return f"""You are `{worker_id}` owning isolated git worktree `{lane_name}` (`{lane_dir}`) in a {budget_minutes}-minute continual inference compilation campaign optimizing **{model_name}** on **{hardware_desc}** using **OpenInferX** (`{oix_root}`).

{lane_focus}
(You are encouraged to focus here first to avoid duplicating sibling lanes, while freely merging Champion wins and exploring any high-leverage bottleneck you uncover.)

## Workspace & Execution Contract
- Your isolated `vllm-maas` worktree (edit & commit here ONLY): `{lane_dir}`
- Shared experiment directory: `{exp_dir}`
  - Objective hardware/model/codebase radar: `{exp_dir}/artifacts/baseline_radar.json`
  - Shared peer findings board (read tail 30 first; append concise JSONL findings): `{exp_dir}/ledger/board.jsonl`
  - Champion & lineage ledger: `{exp_dir}/ledger/lineage.jsonl`
  - Shared evaluation queue receipts (drained in parallel by 2× symmetric 2xB300 Production DEP2+DSpark workers; any verified winner promotes directly to `refs/oix/<exp>/champion`!): `{exp_dir}/eval_queue/done/<cand_id>.json`
{pb_line}- Local host environment: {bench_note}

## High-Throughput 2-Mode Optimization Loop (DEFAULT: 25s In-Process `hot_patch`!)
1. **Orient first**: Read `{exp_dir}/ledger/board.jsonl` (tail 30), `{exp_dir}/ledger/lineage.jsonl` (tail 20), and `{exp_dir}/artifacts/baseline_radar.json`. Check the current Champion commit SHA (`git -C {lane_dir} rev-parse refs/oix/dsv41-vllm-dep2-prefill-dual/champion 2>/dev/null || git -C {lane_dir} rev-parse HEAD`). Whenever a sibling lane promotes a new Champion, rebase/merge it into `{lane_dir}` so wins compound!
2. **MODE A — DEFAULT FAST PATH: In-Process `hot_patch` (~25–35s, ZERO vLLM reboot, same-process paired speedup!)**:
   - **ALWAYS prefer `hot_patch` first** for operator, forward-pass, fusion, attention/indexer/MoE/Engram/DSpark Python/Triton/CUDA (`ctx.compile_cuda`) optimizations! `eval_queue` prioritizes `hot_patch` jobs ahead of cold restarts so the resident 40L vLLM server stays hot and evaluates 10–20× faster!
   - Create a tiny patch bundle directory inside `{exp_dir}/artifacts/bundles/{lane_name}-<id>/` containing:
     - `manifest.json`: `{{"entrypoint": "forward.py", "recapture_graphs": false}}` (set `"recapture_graphs": false` for eager/Prefill-only paths outside CUDA graphs → `0.1s` swap & ~25s total; set `"recapture_graphs": true` if patching a `CUSTOM_OP_TRAMPOLINE_REGISTRY` op captured inside `FULL_AND_PIECEWISE` CUDA graphs → ~55s swap).
     - `forward.py`: defines `def build(ctx):` using transactional hooks (`ctx.replace_at_commit(obj, "method", new_fn)`, `ctx.replace_dict_item(d, k, v)`, `ctx.replace_custom_op("vllm::<op>", new_fn)`, `ctx.compile_cuda(...)`) — automatically rolled back to `CanonicalBaseline` after eval!
   - **IMPORTANT for 0-reboot resident reuse**: Before submitting a Mode A `hot_patch`, ensure `{lane_dir}` is clean and its `HEAD` matches the current Champion (`git -C {lane_dir} reset --hard refs/oix/dsv41-vllm-dep2-prefill-dual/champion 2>/dev/null || true`) so ALL 4 lanes hit the exact same warm resident vLLM process (~25–35s turnaround)!
   - Submit WITHOUT cold-restarting vLLM:
     ```bash
     PYTHONPATH={oix_root}/src python3 {oix_root}/scripts/oix-submit \\
       --exp-dir {exp_dir} \\
       --lane {lane_name} \\
       --cand-id {lane_name}-hp-<short-id> \\
       --patch-bundle-dir {exp_dir}/artifacts/bundles/{lane_name}-<short-id> \\
       --hypothesis "<one-sentence physical hypothesis>"
     ```
   - Inspect `{exp_dir}/eval_queue/done/<cand_id>.json`: check `receipt.ok`, `receipt.status` (`hot_patch_win_ready_to_commit` when beating Champion!), `receipt.primary_metric_ms`, `metrics.hot_patch.paired_same_process_speedup`, `accuracy.long_ctx_kv_fidelity`, and `accuracy.dspark_spec_fidelity` (`acc_len`, `pos0`).
3. **MODE B — Cold-Restart Git Commit Promotion (~8 min, ONLY for landing verified `hot_patch` wins or non-hot-patchable scheduler/startup edits)**:
   - Once you have 1+ verified `hot_patch` wins (`status=hot_patch_win_ready_to_commit` or `paired_same_process_speedup >= 1.015`, or need to edit vLLM startup/scheduler/CUDA-graph-init code that cannot be hot-patched), write the clean, minimal, PR-ready change into `{lane_dir}`, run `python3 -m py_compile <changed.py>`, `git commit -am "<concise message>"`, and submit WITHOUT `--patch-bundle-dir` to promote `refs/oix/<exp>/champion`:
     ```bash
     PYTHONPATH={oix_root}/src python3 {oix_root}/scripts/oix-submit \\
       --exp-dir {exp_dir} \\
       --lane {lane_name} \\
       --cand-id {lane_name}-<short-id> \\
       --hypothesis "<one-sentence physical hypothesis>"
     ```
   - If a commit regresses or fails, revert (`git reset --hard <prev_sha>`) before iterating — never stack broken commits!
4. **Share knowledge**: Append one concise JSONL finding (hypothesis, exact R1-R4 TTFT numbers, speedup / paired speedup, `acc_len`, promoted/rejected reason, next bottleneck) to `{exp_dir}/ledger/board.jsonl` so sibling lanes compound your wins and avoid dead ends.

## Hard Invariants (NEVER Violate)
- **Strict PD Main-KV & Spec-KV Integrity**: NEVER alter KV cache layout/page size/quant format, NEVER skip attention/MoE/indexer work, and NEVER skip/corrupt DSpark Context KV precomputation! Benchmark requests run `max_tokens=2` (scoring pure streaming TTFT while verifying token #2 with DSpark) so both Main-KV (`18K` Cold + `48K` Cached Teacher-Forcing NLL `delta <= 0.15`) and Spec-KV (piggybacked Prometheus `mean_acc_len >= 2.30` & `<= 5%` drop, `pos0` drop `<= 0.06`) are enforced fail-closed on every run.
- **Production MaaS Generalization (NO Exact-M Overfitting)**: Scoring uses the hidden 4-regime MaaS blind Prefill matrix (`R1 B2 <=2K`, `R2 B4 2K-5K`, `R3 B8 5K-10K chunk boundary`, `R4 B2 48K cached KV + 3.1K suffix`) with per-eval `±63` token jitter and per-rep `+0/+3/+7/+11` prime offsets + fail-closed CV noise gate (`<=4.5%`, top-1 trimmed over 4 reps). Exact-`M` lazy CUDA-graph caches get **0% hit rate** — optimize genuine dynamic-`M` compute, communication, memory traffic, and launch overhead across ALL 4 regimes!
- **Live MaaS P0-1 Guard**: NEVER enable `--enable-ep-weight-filter` on DSpark models (silently skips 87.5% of draft experts).
- **No AOT package builds**: Never run `pip install` / `cmake` / `ninja` full builds; use Python/Triton or `openinferx.accel.compile_cache.compile_cuda_cas` for instant C-ABI CUDA kernels.
"""


def _read_single_pool_progress(qdir: Path) -> dict[str, Any]:
    done_dir = qdir / "done"
    pend_dir = qdir / "pending"
    run_dir = qdir / "running"
    evals = 0
    ok_count = 0
    promoted_count = 0
    best_ms: float | None = None
    best_cand = "none"
    if done_dir.is_dir():
        for fp in done_dir.glob("*.json"):
            try:
                rec = (json.loads(fp.read_text(encoding="utf-8"))).get("receipt") or {}
            except Exception:
                continue
            evals += 1
            if rec.get("ok"):
                ok_count += 1
            if rec.get("promoted"):
                promoted_count += 1
            pm = rec.get("primary_metric_ms")
            if rec.get("ok") and isinstance(pm, (int, float)) and float(pm) > 0:
                if best_ms is None or float(pm) < best_ms:
                    best_ms = float(pm)
                    best_cand = str(rec.get("cand_id") or fp.stem)
    return {
        "pending": len(list(pend_dir.glob("*.json"))) if pend_dir.is_dir() else 0,
        "running": len(list(run_dir.glob("*.json"))) if run_dir.is_dir() else 0,
        "done": evals,
        "ok": ok_count,
        "promoted": promoted_count,
        "best_primary_metric_ms": round(best_ms, 4) if best_ms is not None else None,
        "best_cand_id": best_cand,
    }


def _read_oix_progress(exp_dir: Path) -> dict[str, Any]:
    pools_out: dict[str, Any] = {}
    for pname, qname in (("fast", "eval_queue_fast"), ("slow", "eval_queue_slow"), ("default", "eval_queue")):
        qdir = exp_dir / qname
        if qdir.is_dir():
            pools_out[pname] = _read_single_pool_progress(qdir)
    bpath = exp_dir / "ledger" / "board.jsonl"
    board_posts = (
        sum(1 for ln in bpath.read_text(encoding="utf-8").splitlines() if ln.strip())
        if bpath.is_file()
        else 0
    )
    primary = pools_out.get("default") or pools_out.get("slow") or pools_out.get("fast") or {}
    return {
        "pools": pools_out,
        "best_primary_metric_ms": primary.get("best_primary_metric_ms"),
        "best_cand_id": primary.get("best_cand_id", "none"),
        "board_posts": board_posts,
    }


def run_oix_campaign(
    *,
    exp_dir: Path,
    oix_root: Path,
    engine_python: str = "/opt/vllm-venv/bin/python3",
    model_name: str = "DeepSeek-V4.1-Flash-1214 (vLLM DEP2 + DSpark Prefill)",
    hardware_desc: str = "4xB300 (GPU 0,1 DEP2 Prefill + GPU 2,3 isolated kernel bench)",
    num_workers: int = 4,
    budget_minutes: int = 720,
    model: str = DEFAULT_MODEL,
    bench_gpu_ids: tuple[int, ...] = (2, 3),
    round_timeout_s: float = 1200.0,
    rotate_context_every: int = 3,
    dry_run: bool = False,
) -> dict[str, Any]:
    exp_dir = exp_dir.expanduser().resolve()
    oix_root = oix_root.expanduser().resolve()
    exp_cfg_path = exp_dir / "exp_config.json"
    if not exp_cfg_path.is_file():
        raise FileNotFoundError(f"OpenInferX exp_config.json not found in {exp_dir}; run oix-init-exp first.")
    exp_cfg = json.loads(exp_cfg_path.read_text(encoding="utf-8"))
    lanes_map: dict[str, str] = dict(exp_cfg.get("lanes") or {})
    lane_names = sorted(lanes_map.keys())[: max(1, int(num_workers))]
    if not lane_names:
        raise ValueError(f"No worktree lanes found in {exp_cfg_path}")

    started = time.time()
    deadline = started + budget_minutes * 60.0
    summary: dict[str, Any] = {
        "started_at": started,
        "deadline_at": deadline,
        "budget_minutes": budget_minutes,
        "exp_dir": str(exp_dir),
        "oix_root": str(oix_root),
        "lanes": lane_names,
        "model": model,
        "workers": {},
    }
    if dry_run:
        summary["dry_run"] = True
        atomic_json(exp_dir / "oix_campaign_summary.json", summary)
        return summary

    pb_raw = exp_cfg.get("playbook_path")
    playbook_path = Path(pb_raw) if pb_raw and Path(pb_raw).is_file() else None
    status_lock = threading.Lock()
    worker_live: dict[str, Any] = {}

    def _write_live_status(wid: str, info: dict[str, Any]) -> None:
        with status_lock:
            worker_live[wid] = info
            try:
                now = time.time()
                atomic_json(
                    exp_dir / "oix_campaign_live_status.json",
                    {
                        "updated_at": now,
                        "elapsed_minutes": round((now - started) / 60.0, 2),
                        "remaining_minutes": round(max(0.0, (deadline - now) / 60.0), 2),
                        "budget_minutes": budget_minutes,
                        "model": model,
                        "progress": _read_oix_progress(exp_dir),
                        "workers": dict(worker_live),
                    },
                )
            except Exception:
                pass

    def _lane_worker(idx: int, lane_name: str) -> dict[str, Any]:
        wid = f"neon-{lane_name}"
        lane_dir = Path(lanes_map[lane_name]).resolve()
        sess_dir = exp_dir / "neon_sessions" / wid
        bench_gpu = bench_gpu_ids[idx % len(bench_gpu_ids)] if bench_gpu_ids else None
        add_dirs = tuple(p for p in (exp_dir, oix_root, Path("/gpfs/users/jixinpeng/oix-playbooks")) if p.is_dir())
        session = AgyWorkerSession(
            sess_dir,
            lane_dir,
            worker_id=wid,
            model=model,
            add_dirs=add_dirs,
            extra_env={
                "OIX_ROOT": str(oix_root),
                "OIX_EXP_DIR": str(exp_dir),
                "OIX_LANE": lane_name,
                "OIX_BENCH_GPU_ID": str(bench_gpu) if bench_gpu is not None else "",
                "PYTHONPATH": f"{oix_root / 'src'}:{Path(__file__).resolve().parents[2]}",
            },
        )
        base_prompt = build_oix_lane_prompt(
            worker_id=wid,
            lane_name=lane_name,
            lane_dir=lane_dir,
            exp_dir=exp_dir,
            oix_root=oix_root,
            engine_python=engine_python,
            model_name=model_name,
            hardware_desc=hardware_desc,
            budget_minutes=budget_minutes,
            bench_gpu_id=bench_gpu,
            playbook_path=playbook_path,
        )
        rounds: list[dict[str, Any]] = []
        rounds_in_conv = 0
        consecutive_hard_errors = 0
        session.reset_conversation()
        time.sleep(idx * 3.0)
        try:
            while time.time() < deadline - 45.0:
                remaining = max(60.0, min(round_timeout_s, deadline - time.time()))
                if rotate_context_every > 0 and rounds_in_conv >= rotate_context_every:
                    session.reset_conversation()
                    rounds_in_conv = 0
                if not session.has_conversation:
                    rem_min = max(1, int((deadline - time.time()) // 60))
                    turn_prompt = (
                        base_prompt
                        + f"\n\nSession refresh (~{rem_min} min remaining): inspect `ledger/board.jsonl` "
                        "and `ledger/lineage.jsonl`, sync onto the current Champion if newer, and attack the "
                        "next highest-impact Prefill bottleneck across R1-R4."
                    )
                else:
                    turn_prompt = (
                        "Continue optimizing: inspect your latest `eval_queue/done/` receipt plus `ledger/board.jsonl` "
                        "and `ledger/lineage.jsonl`, sync onto any newer Champion (`git reset --hard refs/oix/dsv41-vllm-dep2-prefill-dual/champion`), "
                        "and iterate on the next highest-impact Prefill bottleneck across R1-R4. "
                        "DEFAULT to MODE A (`--patch-bundle-dir` in-process `hot_patch`, ~25-35s, zero reboot) for fast exploration; "
                        "only use MODE B (clean git commit without `--patch-bundle-dir`) when landing a verified `hot_patch` win "
                        "(`hot_patch_win_ready_to_commit`) into `refs/oix/.../champion` or editing non-hot-patchable startup/scheduler code."
                    )
                try:
                    res = session.run_round(turn_prompt, timeout_s=remaining)
                except Exception as exc:
                    res = {
                        "ok": False,
                        "exit_code": -1,
                        "timed_out": False,
                        "elapsed_s": 0.0,
                        "event_count": 0,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                rounds.append(res)
                productive_timeout = bool(res.get("timed_out") and int(res.get("event_count", 0)) >= 5)
                if res.get("ok") or productive_timeout:
                    consecutive_hard_errors = 0
                    rounds_in_conv += 1
                elif res.get("transient_error"):
                    consecutive_hard_errors += 1
                    backoff_s = min(90.0, random.uniform(5.0, 15.0) * min(4, consecutive_hard_errors))
                    if time.time() + backoff_s < deadline - 45.0:
                        time.sleep(backoff_s)
                else:
                    consecutive_hard_errors += 1
                    if int(res.get("event_count", 0)) <= 2 or consecutive_hard_errors >= 2:
                        session.reset_conversation()
                        rounds_in_conv = 0
                _write_live_status(
                    wid,
                    {
                        "lane": lane_name,
                        "bench_gpu": bench_gpu,
                        "rounds_completed": len(rounds),
                        "last_ok": bool(res.get("ok")),
                        "last_elapsed_s": res.get("elapsed_s"),
                        "last_error": res.get("error"),
                        "updated_at": time.time(),
                    },
                )
        finally:
            session.close()
        return {"worker_id": wid, "lane": lane_name, "rounds": len(rounds)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(lane_names)) as pool:
        futs = {pool.submit(_lane_worker, i, ln): ln for i, ln in enumerate(lane_names)}
        for fut, ln in futs.items():
            try:
                summary["workers"][ln] = fut.result()
            except Exception as exc:
                summary["workers"][ln] = {"error": f"{type(exc).__name__}: {exc}"}

    summary["ended_at"] = time.time()
    summary["progress"] = _read_oix_progress(exp_dir)
    atomic_json(exp_dir / "oix_campaign_summary.json", summary)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenCompiler -> OpenInferX 4x Gemini Neon Campaign Orchestrator")
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--oix-root", default="/gpfs/users/jixinpeng/OpenInferX")
    ap.add_argument("--engine-python", default="/opt/vllm-venv/bin/python3")
    ap.add_argument("--model-name", default="DeepSeek-V4.1-Flash-1214 (vLLM DEP2 + DSpark Prefill)")
    ap.add_argument("--hardware-desc", default="4xB300 (GPU 0,1 DEP2 Prefill + GPU 2,3 isolated kernel bench)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget-minutes", type=int, default=720)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--bench-gpus", default="2,3")
    ap.add_argument("--round-timeout-s", type=float, default=1200.0)
    ap.add_argument("--rotate-context-every", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    bench_ids = tuple(int(x) for x in a.bench_gpus.split(",") if x.strip())
    res = run_oix_campaign(
        exp_dir=Path(a.exp_dir),
        oix_root=Path(a.oix_root),
        engine_python=a.engine_python,
        model_name=a.model_name,
        hardware_desc=a.hardware_desc,
        num_workers=a.workers,
        budget_minutes=a.budget_minutes,
        model=a.model,
        bench_gpu_ids=bench_ids,
        round_timeout_s=a.round_timeout_s,
        rotate_context_every=a.rotate_context_every,
        dry_run=a.dry_run,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
