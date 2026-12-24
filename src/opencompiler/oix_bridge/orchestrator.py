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


def build_oix_lane_prompt(
    *,
    worker_id: str,
    lane_name: str,
    lane_dir: Path,
    exp_dir: Path,
    oix_root: Path,
    engine_python: str,
    model_name: str = "target inference engine",
    hardware_desc: str = "GPU rig",
    budget_minutes: int = 600,
    bench_gpu_id: int | None = None,
    playbook_path: Path | None = None,
    exp_name: str | None = None,
    hard_invariants: list[str] | None = None,
) -> str:
    """Build a concise, 100% model-agnostic prompt following the minimal-orchestration / strong-evaluator principle."""
    eff_exp_name = str(exp_name or exp_dir.name)
    champion_ref = f"refs/oix/{eff_exp_name}/champion"
    bench_note = (
        f"Spare micro-bench GPU `CUDA_VISIBLE_DEVICES={bench_gpu_id}` available via "
        f"`{engine_python} {oix_root}/scripts/oix-bench-kernel --script <bench.py>`."
        if bench_gpu_id is not None
        else "Run `python3 -m py_compile <modified_files>` locally before submitting to the remote GPU workers."
    )
    pb_line = (
        f"- Optional domain reference: `{playbook_path}`.\n"
        if playbook_path is not None and playbook_path.is_file()
        else ""
    )
    inv_lines = ""
    if hard_invariants:
        inv_lines = "\n## Experiment Invariants (From `exp_config.json` — NEVER Violate)\n" + "\n".join(
            f"- {line}" for line in hard_invariants if str(line).strip()
        ) + "\n"

    return f"""You are `{worker_id}` owning isolated git worktree `{lane_name}` (`{lane_dir}`) in a {budget_minutes}-minute continual inference compilation campaign optimizing **{model_name}** on **{hardware_desc}** via **OpenInferX** (`{oix_root}`).

## Workspace
- Your isolated worktree (edit here ONLY): `{lane_dir}`
- Experiment dir: `{exp_dir}`
  - Current Champion git ref: `{champion_ref}`
  - Shared peer board (read tail 25 first; append 3-line findings): `{exp_dir}/ledger/board.jsonl`
  - Lineage ledger & receipts: `{exp_dir}/ledger/lineage.jsonl`, `{exp_dir}/eval_queue/done/<cand_id>.json`
  - Live read-only pool status (check busy/idle before submitting): `{exp_dir}/eval_queue/pool_status.json`
{pb_line}- Local host: {bench_note}

## Core Optimization Rules (Minimal, General, High-Throughput)
1. **Objective**: Minimize `receipt.primary_metric_ms` strictly while passing ALL built-in accuracy, fidelity, and noise gates in the evaluator (`receipt.ok == true`). Never bypass or weaken any check.
2. **Free Exploration & Peer Learning**: Inspect the engine source directly, profile to locate the largest real bottleneck, use `board.jsonl` to learn from sibling measurements and avoid dead ends, and build on top of promoted `{champion_ref}` rather than manually bundling other lanes' unpromoted patches.
3. **Default Fast Lane — ~20s In-Process `hot_patch` (Hot Pool)**:
   - Keep `{lane_dir}` aligned to `{champion_ref}` so your `hot_patch` hits the warm resident Hot Pool with **0 reboot (~20–30s)** — **lossless sync rule**:
     - If `{lane_dir}` has NO unmerged valid source edits (e.g. working only in `artifacts/bundles/`, or discarding an already-proven broken/regressing commit): verify `git -C {lane_dir} status -s` & `git -C {lane_dir} log --oneline {champion_ref}..HEAD`, then sync via `git -C {lane_dir} reset --hard {champion_ref} 2>/dev/null || true` and adapt/reuse your bundles on top.
     - If `{lane_dir}` has **unmerged valid source edits or local commits**: **NEVER run `git reset --hard` to wipe them**! Preserve them via `git -C {lane_dir} rebase {champion_ref}` (or inspect `git diff` / `cherry-pick` onto `{champion_ref}`; any previously submitted commit is also permanently recoverable from `refs/oix/{exp_name}/cand-<cand_id>`).
   - Put a tiny bundle in `{exp_dir}/artifacts/bundles/{lane_name}-<id>/` (`manifest.json` with `{{"entrypoint": "forward.py", "recapture_graphs": false}}` — set `true` only when patching ops inside captured CUDA graphs — plus `forward.py` defining `def build(ctx):` with `ctx.replace_at_commit` / `ctx.replace_dict_item` / `ctx.replace_custom_op` / `ctx.compile_cuda`).
   - Submit:
     ```bash
     PYTHONPATH={oix_root}/src python3 {oix_root}/scripts/oix-submit \\
       --exp-dir {exp_dir} --lane {lane_name} --cand-id {lane_name}-hp-<id> \\
       --patch-bundle-dir {exp_dir}/artifacts/bundles/{lane_name}-<id> \\
       --hypothesis "<concise physical hypothesis>"
     ```
   - Judge real wins by `receipt.ok == true` AND `metrics.hot_patch.paired_same_process_speedup >= 1.015`.
4. **Atomic Single-Win Promotion — Git Commit (Promote Pool)**:
   - Check `{exp_dir}/eval_queue/pool_status.json` before submitting: if the Promote Pool is busy or already has pending commits, keep iterating with ~20s `hot_patch` on the Hot Pool and wait for the new Champion to land before syncing; if the Promote Pool is idle and you have verified a clear standalone win, land **only your own verified optimization** as **one clean, atomic Mode B commit** (aligned to the latest `champion_sha` via lossless `git rebase` / `cherry-pick` if you hold unmerged valid edits) to advance `{champion_ref}`. **Never bundle multiple unpromoted changes across sibling lanes into one Mode B commit** — keep every promotion single-cause and cleanly attributable, and let other lanes stack on top once `{champion_ref}` advances.
   - Only submit a cold-restart git commit (WITHOUT `--patch-bundle-dir`) for such atomic promotions or when editing non-hot-patchable startup/scheduler/graph-init code. Discard proven broken commits before continuing, but never `reset --hard` over unmerged valid improvements.
5. **High-Frequency Sharing**: After every evaluated candidate, append a concise finding (hypothesis, exact metric + paired speedup, modified files/bundle path, pass/fail reason, next bottleneck) to `{exp_dir}/ledger/board.jsonl`.
{inv_lines}"""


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

    exp_name = str(exp_cfg.get("exp_name") or exp_dir.name)
    champion_ref = f"refs/oix/{exp_name}/champion"
    eff_model_name = str(exp_cfg.get("model_name") or model_name or exp_name)
    eff_hw_desc = str(exp_cfg.get("hardware_desc") or hardware_desc or "GPU cluster")
    hard_invariants = [str(x) for x in (exp_cfg.get("hard_invariants") or []) if str(x).strip()]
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
            model_name=eff_model_name,
            hardware_desc=eff_hw_desc,
            budget_minutes=budget_minutes,
            bench_gpu_id=bench_gpu,
            playbook_path=playbook_path,
            exp_name=exp_name,
            hard_invariants=hard_invariants,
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
                        + f"\n\nSession refresh (~{rem_min} min remaining): inspect `ledger/board.jsonl`, "
                        f"`ledger/lineage.jsonl`, and `eval_queue/pool_status.json`, losslessly sync onto "
                        f"`{champion_ref}` if newer (`reset --hard` ONLY when clean/no unmerged valid edits; "
                        f"otherwise `git rebase`/`cherry-pick` or recover via `refs/oix/{exp_name}/cand-<id>`), "
                        "and attack the next highest-impact bottleneck."
                    )
                else:
                    turn_prompt = (
                        "Continue optimizing: inspect your latest `eval_queue/done/` receipt, `eval_queue/pool_status.json`, "
                        f"`ledger/board.jsonl`, and `ledger/lineage.jsonl`; losslessly sync onto `{champion_ref}` if newer "
                        "(only `reset --hard` when no unmerged valid local source edits exist; otherwise `git rebase`/`cherry-pick` "
                        f"or recover from `refs/oix/{exp_name}/cand-<id>`), and attack or ensemble the next highest-impact bottleneck. "
                        "Default to ~20s `--patch-bundle-dir` `hot_patch` (Hot Pool); submit a clean git commit (Promote Pool) "
                        f"only to land verified big wins into `{champion_ref}` or edit non-hot-patchable startup/scheduler code."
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
    ap.add_argument("--model-name", default="")
    ap.add_argument("--hardware-desc", default="")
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
