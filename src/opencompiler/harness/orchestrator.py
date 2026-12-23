"""Parallel Antigravity + Gemini Neon continual compilation campaign orchestrator."""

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
from .agy_session import AgyWorkerSession, DEFAULT_MODEL
from .prompt import build_worker_prompt


def _sync_campaign_measurements(run_dir: Path, runtime_dir: Path) -> dict[str, Any]:
    """Copy completed campaign job receipts from queues/*/done into run_dir/measurements and compute champions."""
    pub_dir = run_dir / "published"
    pub_ids = {p.parent.name for p in pub_dir.glob("*/manifest.json")} if pub_dir.is_dir() else set()
    stats: dict[str, Any] = {"published_count": len(pub_ids), "tiers": {}}
    for tier in ("fast", "slow"):
        mdir = run_dir / "measurements" / tier
        mdir.mkdir(parents=True, exist_ok=True)
        done_dir = runtime_dir / "queues" / tier / "done"
        if done_dir.is_dir():
            for dpath in done_dir.glob("*.json"):
                dst = mdir / dpath.name
                if dst.exists():
                    continue
                try:
                    d = json.loads(dpath.read_text(encoding="utf-8"))
                except Exception:
                    continue
                cid = (d.get("payload") or {}).get("candidate_id") or (d.get("result") or {}).get("candidate_id")
                if cid in pub_ids:
                    try:
                        dst.write_text(dpath.read_text(encoding="utf-8"), encoding="utf-8")
                    except Exception:
                        pass
        evals = 0
        valid = 0
        best_sp = 1.0
        best_cid = "baseline"
        for p in mdir.glob("*.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            res = d.get("result") or {}
            if res.get("action") == "evaluate_candidate":
                evals += 1
                sp = res.get("speedup")
                if d.get("ok") and res.get("valid") and isinstance(sp, (int, float)):
                    valid += 1
                    if float(sp) > best_sp:
                        best_sp = float(sp)
                        best_cid = str(res.get("candidate_id") or "unknown")
        stats["tiers"][tier] = {
            "evals": evals,
            "valid": valid,
            "best_speedup": round(best_sp, 4),
            "best_candidate_id": best_cid,
        }
    bpath = run_dir / "board.jsonl"
    stats["board_posts"] = len([x for x in bpath.read_text(encoding="utf-8").splitlines() if x.strip()]) if bpath.is_file() else 0
    return stats


def run_campaign(
    *,
    run_dir: Path,
    runtime_dir: Path,
    config_path: Path,
    num_workers: int = 4,
    budget_minutes: int = 120,
    model: str = DEFAULT_MODEL,
    round_timeout_s: float = 1200.0,
    rotate_context_every: int = 3,
    dry_run: bool = False,
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    runtime_dir = runtime_dir.resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    deadline = started + budget_minutes * 60.0
    summary: dict[str, Any] = {
        "started_at": started,
        "deadline_at": deadline,
        "budget_minutes": budget_minutes,
        "num_workers": num_workers,
        "model": model,
        "round_timeout_s": round_timeout_s,
        "rotate_context_every": rotate_context_every,
        "workers": {},
    }

    if dry_run:
        summary["dry_run"] = True
        atomic_json(run_dir / "campaign_summary.json", summary)
        return summary

    sglang_src = cfg.get("sglang_source_root", "/sgl-workspace/sglang/python/sglang")
    add_dirs = (Path(sglang_src),) if Path(sglang_src).is_dir() else ()
    status_lock = threading.Lock()
    worker_live: dict[str, Any] = {}

    def _write_live_status(wid: str, info: dict[str, Any]) -> None:
        with status_lock:
            worker_live[wid] = info
            try:
                snap = _sync_campaign_measurements(run_dir, runtime_dir)
                now = time.time()
                atomic_json(
                    run_dir / "campaign_live_status.json",
                    {
                        "updated_at": now,
                        "elapsed_minutes": round((now - started) / 60.0, 2),
                        "remaining_minutes": round(max(0.0, (deadline - now) / 60.0), 2),
                        "budget_minutes": budget_minutes,
                        "model": model,
                        "progress": snap,
                        "workers": dict(worker_live),
                    },
                )
            except Exception:
                pass

    def _worker_loop(idx: int) -> dict[str, Any]:
        wid = f"neon-w{idx}"
        w_dir = run_dir / "workers" / wid
        ws_dir = w_dir / "workspace"
        session = AgyWorkerSession(
            w_dir / "session",
            ws_dir,
            worker_id=wid,
            model=model,
            add_dirs=add_dirs,
            extra_env={
                "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
                "OPENCOMPILER_CONFIG": str(config_path.resolve()),
                "OPENCOMPILER_RUN_DIR": str(run_dir),
                "OPENCOMPILER_RUNTIME_DIR": str(runtime_dir),
                "OPENCOMPILER_WORKSPACE": str(ws_dir.resolve()),
                "OPENCOMPILER_WORKER": wid,
            },
        )
        rounds = []
        rounds_in_conv = 0
        consecutive_hard_errors = 0
        # Start fresh conversation on new campaign invocation so stale prior context never blocks startup
        session.reset_conversation()
        # Slight stagger prevents simultaneous startup bursts against CLI auth endpoint
        time.sleep((idx - 1) * 3.0)
        try:
            target_model = cfg.get("target")
            if not target_model:
                raise ValueError(f"Campaign config {config_path} must specify a non-empty 'target' model name")
            obj = cfg.get("objective") or {}
            obj_mode = str(obj.get("mode", "decode")).lower()
            obj_bs = obj.get("batch_sizes") or []
            if obj_mode == "joint":
                w = obj.get("prefill_weight", 0.3)
                obj_desc = f"Maximize joint serving score Prefill^{w} * Decode^(1-{w}) across batch sizes {obj_bs or 'cohort'} (use `profile_candidate` with `phase='prefill'` and `phase='decode'` + `batch_size`)."
            elif obj_mode == "prefill":
                if obj.get("skip_decode_timing", True):
                    reg_note = (
                        " GeoMean across blind multi-batch unaligned variable-length regimes "
                        "(with hidden per-eval & per-rep token jitter so exact-M lazy graphs get 0% hit rate; "
                        "optimize for arbitrary MaaS shapes & canonical full chunks)."
                        if obj.get("prefill_regimes")
                        else ""
                    )
                    obj_desc = (
                        "Maximize pure cold-cache Prefill (`extend`) speedup on a PD-disaggregated Prefill instance "
                        "(paired A-B-A cold prefill timing; Decode timing skipped; STRICT PD KV-Pool Contract: NEVER change "
                        "KV cache page layout/size/quant format — verified via cold+cached-prefix KV preservation gate);"
                        f"{reg_note} use `profile_candidate` with `phase='prefill'`."
                    )
                else:
                    obj_desc = f"Maximize cold-cache Prefill (`extend`) speedup (Decode >= {obj.get('decode_min_speedup', 0.95)}x); use `profile_candidate` with `phase='prefill'`."
            elif len(obj_bs) >= 2:
                obj_desc = f"Maximize multi-concurrency Decode GeoMean speedup across batch sizes {obj_bs} with Prefill >= {obj.get('prefill_min_speedup', 0.95)}x (dispatch per active batch size as needed; use `profile_candidate` with `batch_size`)."
            else:
                obj_desc = ""
            base_prompt = build_worker_prompt(
                worker_id=wid,
                model_name=str(target_model),
                hardware_desc=str(cfg.get("hardware", "single-GPU (Fast + Slow tiers)")),
                sglang_source_root=sglang_src,
                budget_minutes=budget_minutes,
                objective_desc=obj_desc,
                tiers=tuple(cfg.get("tiers", ("fast", "slow"))),
            )
            while time.time() < deadline - 45.0:
                remaining = max(60.0, min(round_timeout_s, deadline - time.time()))
                # Periodic context rotation keeps long 12h sessions crisp & avoids context overflow
                if rotate_context_every > 0 and rounds_in_conv >= rotate_context_every:
                    session.reset_conversation()
                    rounds_in_conv = 0

                is_fresh_conv = not session.has_conversation
                if is_fresh_conv:
                    rem_min = max(1, int((deadline - time.time()) // 60))
                    turn_prompt = (
                        base_prompt
                        + f"\n\nSession refresh note (~{rem_min} min remaining in campaign): "
                        "Start immediately by running `protocol_status` and `board_read` (limit 25), "
                        "inspecting your existing workspace directories, and building on the latest Slow Champion "
                        "and peer breakthroughs. Avoid re-trying dead ends already documented on the board."
                    )
                else:
                    turn_prompt = (
                        "Continue optimizing: check `protocol_status`, `experiment_result`, and `board_read`; "
                        "push past the current Slow champion by combining peer wins and attacking the next largest CUPTI hotspots."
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
                    # Preserve conversation_id across transient proxy/OAuth/502 glitches!
                    # Use jittered backoff to avoid 4-worker stampedes against oauth2.
                    consecutive_hard_errors += 1
                    jitter = random.uniform(5.0, 15.0)
                    backoff_s = min(90.0, jitter * min(4, consecutive_hard_errors))
                    if time.time() + backoff_s < deadline - 45.0:
                        time.sleep(backoff_s)
                else:
                    consecutive_hard_errors += 1
                    # Reset conversation handle only on genuine non-transient session failure
                    if int(res.get("event_count", 0)) <= 2 or consecutive_hard_errors >= 2:
                        session.reset_conversation()
                        rounds_in_conv = 0
                    backoff_s = min(120.0, 10.0 * (2 ** min(4, consecutive_hard_errors - 1)))
                    if time.time() + backoff_s < deadline - 45.0:
                        time.sleep(backoff_s)

                _write_live_status(
                    wid,
                    {
                        "rounds_run": len(rounds),
                        "rounds_in_conv": rounds_in_conv,
                        "consecutive_hard_errors": consecutive_hard_errors,
                        "last_elapsed_s": res.get("elapsed_s"),
                        "last_events": res.get("event_count"),
                        "last_ok": res.get("ok"),
                        "last_timed_out": res.get("timed_out"),
                        "updated_at": time.time(),
                    },
                )
        finally:
            session.close()
        return {"worker_id": wid, "rounds_run": len(rounds), "last_round": rounds[-1] if rounds else None}

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
        futs = [pool.submit(_worker_loop, i) for i in range(1, num_workers + 1)]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            summary["workers"][res["worker_id"]] = res

    summary["ended_at"] = time.time()
    summary["final_progress"] = _sync_campaign_measurements(run_dir, runtime_dir)
    atomic_json(run_dir / "campaign_summary.json", summary)
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Run OpenCompiler parallel Antigravity Gemini Neon campaign")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--runtime-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--budget-minutes", type=int, default=120)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    out = run_campaign(
        run_dir=a.run_dir,
        runtime_dir=a.runtime_dir,
        config_path=a.config,
        num_workers=a.workers,
        budget_minutes=a.budget_minutes,
        model=a.model,
        dry_run=a.dry_run,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
