#!/usr/bin/env python3
"""Co-locate Fast Tier (GPUs 0..k-1) + Slow Tier (GPUs k..2k-1) on a single 2k-GPU node.

Implements TKCC §5.2's 2x-replica dual-tier persistent engine inside one resident 8-GPU pod:
  - Fast Tier: GPUs 0..k-1 (subset of layers, CUPTI profiling, bench_kernel, IMA crash isolation)
  - Slow Tier: GPUs k..2k-1 (full model, ultra-low-variance pure timing oracle)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path


def _kill_proc(p: subprocess.Popen | None) -> None:
    if p is None or p.poll() is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            p.wait(timeout=3)
        except Exception:
            pass


def _start_checkpoint_page_cache_dropper(model_path: str, stop_evt: threading.Event, interval_s: float = 8.0) -> threading.Thread:
    """Periodically call posix_fadvise(DONTNEED) on model *.safetensors during dual-tier boot.

    When co-locating two CPU-offloaded replicas (e.g. Fast + Slow Engram host tables) inside a
    fixed cgroup memory limit, Linux page cache from reading 475+ GiB of safetensors otherwise
    fills the remaining cgroup headroom and forces continuous direct reclaim / livelock on Slow.
    Evicting clean read-only checkpoint pages every few seconds keeps memory.current well below
    memory.max so Slow boots as fast as Fast (~7 min) without touching anonymous memory.
    """
    files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))

    def _loop() -> None:
        while not stop_evt.wait(interval_s):
            for f in files:
                if stop_evt.is_set():
                    break
                try:
                    fd = os.open(f, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
                except OSError:
                    pass

    t = threading.Thread(target=_loop, name="ckpt-pagecache-dropper", daemon=True)
    t.start()
    return t
def _detect_numa_nodes() -> list[int]:
    """Return available NUMA node IDs (e.g. [0, 1]) when `numactl` is present."""
    if not shutil.which("numactl"):
        return []
    nodes: list[int] = []
    for p in sorted(glob.glob("/sys/devices/system/node/node[0-9]*")):
        name = os.path.basename(p)
        if name.startswith("node") and name[4:].isdigit():
            nodes.append(int(name[4:]))
    return nodes


def _cleanup_stale_workers() -> None:
    """Reap any orphaned run_tier / sglang processes from a prior generation inside this container."""
    for pat in ("scripts/run_tier.py", "sglang::scheduler", "sglang::detokenizer", "sglang::data_parallel_controller"):
        subprocess.run(["pkill", "-9", "-f", pat], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch co-located Fast + Slow persistent tiers on one multi-GPU node")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--runtime-dir", type=Path, required=True)
    ap.add_argument("--prompts-json", type=Path, required=True)
    ap.add_argument("--repetitions", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    a = ap.parse_args()

    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    par = cfg.get("parallelism") or {}
    g = int(par.get("gpus") or par.get("tp_size") or 4)
    tp = int(par.get("tp_size") or g)
    ep = int(par.get("ep_size") or 1)
    dp = int(par.get("dp_size") or 1)
    dpa = bool(par.get("enable_dp_attention") or False)
    fast_layers = int(cfg.get("fast_layers") or 12)
    mem_frac = float(cfg.get("mem_fraction") or 0.85)
    model_path = str(cfg["model_path"])
    tiers = list(cfg.get("tiers") or ["fast", "slow"])

    p_args_timeout = float(cfg.get("staged_boot_timeout_s") or 540.0)
    repo_root = Path(__file__).resolve().parents[1]
    run_tier_py = repo_root / "scripts" / "run_tier.py"
    log_dir = a.runtime_dir / "supervisors" / "dual_tier" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    numa_nodes = _detect_numa_nodes()

    def _build_cmd(tier: str, tier_idx: int = 0) -> list[str]:
        cmd: list[str] = []
        # On dual-socket nodes running co-located Fast + Slow tiers, pin each tier to its own
        # CPU socket and preferred NUMA memory node so host-RAM allocations (e.g. CPU-offloaded
        # tables with MADV_HUGEPAGE) and CPU scheduling never contend across tiers.
        if len(tiers) > 1 and len(numa_nodes) >= len(tiers):
            node_id = numa_nodes[tier_idx % len(numa_nodes)]
            cmd.extend(["numactl", f"--cpunodebind={node_id}", f"--preferred={node_id}"])
        cmd.extend([
            sys.executable,
            str(run_tier_py),
            "--tier",
            tier,
            "--runtime-dir",
            str(a.runtime_dir),
            "--model-path",
            model_path,
            "--tp-size",
            str(tp),
            "--ep-size",
            str(ep),
            "--dp-size",
            str(dp),
            "--fast-layers",
            str(fast_layers),
            "--mem-fraction",
            str(mem_frac),
            "--prompts-json",
            str(a.prompts_json),
            "--repetitions",
            str(a.repetitions),
            "--max-new-tokens",
            str(a.max_new_tokens),
            "--config",
            str(a.config),
        ])
        if dpa:
            cmd.append("--enable-dp-attention")
        return cmd

    procs: dict[str, subprocess.Popen] = {}
    files = []
    stop = False

    def _sig(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    base_env = os.environ.copy()
    base_env["PYTHONPATH"] = f"{repo_root / 'src'}:{base_env.get('PYTHONPATH', '')}".rstrip(":")
    base_env["PYTHONUNBUFFERED"] = "1"
    if isinstance(cfg.get("env"), dict):
        for ek, ev in cfg["env"].items():
            base_env[str(ek)] = str(ev)

    gpu_slices = (
        {"fast": ",".join(str(i) for i in range(0, g)), "slow": ",".join(str(i) for i in range(g, 2 * g))}
        if len(tiers) == 2
        else {tiers[0]: ",".join(str(i) for i in range(0, g))}
    )

    def _wait_tier_ready(tier: str, started_at: float, proc: subprocess.Popen, timeout_s: float = 420.0) -> bool:
        ep_path = a.runtime_dir / "endpoints" / f"{tier}.json"
        deadline = time.time() + timeout_s
        while not stop and time.time() < deadline:
            if proc.poll() is not None:
                return False
            if ep_path.is_file():
                try:
                    data = json.loads(ep_path.read_text(encoding="utf-8"))
                    if data.get("status") == "ready" and float(data.get("heartbeat_at") or 0.0) > started_at:
                        return True
                except Exception:
                    pass
            time.sleep(2.0)
        return False

    dropper_stop = threading.Event()
    try:
        _cleanup_stale_workers()
        # Clear stale endpoint files from any prior model/run
        for tier in tiers:
            ep_path = a.runtime_dir / "endpoints" / f"{tier}.json"
            try:
                ep_path.unlink(missing_ok=True)
            except Exception:
                pass

        _start_checkpoint_page_cache_dropper(model_path, dropper_stop, interval_s=8.0)
        for idx, tier in enumerate(tiers):
            if stop:
                break
            env = dict(base_env)
            env["CUDA_VISIBLE_DEVICES"] = gpu_slices[tier]
            lf = (log_dir / f"tier_{tier}_{cfg.get('campaign_name', 'run')}.log").open("ab")
            files.append(lf)
            cmd = _build_cmd(tier, idx)
            t_launch = time.time()
            print(f"[dual-tier] starting tier={tier} GPUs={gpu_slices[tier]} cmd={' '.join(cmd)}", flush=True)
            procs[tier] = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            # Staged boot: wait for first tier to finish shard loading & register ready before starting second tier
            # so peak host-RAM staging buffers never overlap across 2x replicas!
            if idx == 0 and len(tiers) > 1:
                ok_ready = _wait_tier_ready(tier, t_launch, procs[tier], timeout_s=p_args_timeout)
                print(f"[dual-tier] staged boot tier={tier} ready={ok_ready} in {time.time() - t_launch:.1f}s", flush=True)
            elif idx == len(tiers) - 1 and len(tiers) > 1:
                ok_ready = _wait_tier_ready(tier, t_launch, procs[tier], timeout_s=max(p_args_timeout, 900.0))
                print(f"[dual-tier] staged boot tier={tier} ready={ok_ready} in {time.time() - t_launch:.1f}s", flush=True)
        dropper_stop.set()

        while not stop:
            for tier, p in list(procs.items()):
                rc = p.poll()
                if rc is not None:
                    print(f"[dual-tier] tier={tier} exited rc={rc}; restarting in 5s", flush=True)
                    time.sleep(5.0)
                    if stop:
                        break
                    env = dict(base_env)
                    env["CUDA_VISIBLE_DEVICES"] = gpu_slices[tier]
                    lf = (log_dir / f"tier_{tier}_{cfg.get('campaign_name', 'run')}.log").open("ab")
                    files.append(lf)
                    procs[tier] = subprocess.Popen(_build_cmd(tier, tiers.index(tier)), env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            time.sleep(2.0)
    finally:
        dropper_stop.set()
        for p in procs.values():
            _kill_proc(p)
        for f in files:
            try:
                f.close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
