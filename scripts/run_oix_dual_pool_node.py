#!/usr/bin/env python3
"""Dual-Pool (`fast` + `slow`) OpenInferX GPU Node Launcher for 4xB300 Pods.

Runs inside the resident B300 pod (e.g. via `b300_resident_supervisor.py --slot oix-vllm4`):
  - Slow Pool (GPU 0,1 | NUMA-0 | /tmp/oix-vmm-slow.sock | port_offset=0):
      Full 40-Layer Production MaaS `DEP2 + DSpark` + R1-R4 Blind Prefill + 48K Long-KV Verify.
      Sole authority to promote `refs/oix/<exp>/champion`!
  - Fast Pool (GPU 2,3 | NUMA-1 | /tmp/oix-vmm-fast.sock | port_offset=200):
      9-Layer `Fast Tier` (`0..8`) DEP2 + rapid R1-R4 Blind Screening + Auto-Escalation to Slow Pool!
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


def _numactl_prefix(node: int) -> list[str]:
    if shutil.which("numactl") and Path(f"/sys/devices/system/node/node{node}").is_dir():
        return ["numactl", f"--cpunodebind={node}", f"--preferred={node}"]
    return []


def _cleanup_stale_node_procs() -> None:
    """Terminate any orphaned vLLM/oix-worker/oix-vmm processes left by a previous generation."""
    my_pid = os.getpid()
    patterns = (
        "vllm.entrypoints.openai.api_server",
        "VLLM::EngineCore",
        "scripts/oix-worker",
        "scripts/oix-vmm",
    )
    killed: list[int] = []
    for proc_dir in Path("/proc").iterdir():
        if not proc_dir.name.isdigit():
            continue
        pid = int(proc_dir.name)
        if pid == my_pid or pid <= 1:
            continue
        try:
            cmd = (proc_dir / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
        except Exception:
            continue
        if any(pat in cmd for pat in patterns):
            try:
                os.kill(pid, signal.SIGTERM)
                killed.append(pid)
            except Exception:
                pass
    if killed:
        print(f"[oix-dual-pool] sent SIGTERM to {len(killed)} stale procs: {killed[:12]}", flush=True)
        time.sleep(3.0)
        for pid in killed:
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
        time.sleep(1.5)
    # Sweep leaked POSIX /dev/shm segments (e.g. 188 GiB Engram shared tables) left by SIGKILL'd workers
    shm_dir = Path("/dev/shm")
    if shm_dir.is_dir():
        removed_bytes = 0
        removed_cnt = 0
        for entry in shm_dir.iterdir():
            if entry.is_file() and any(
                k in entry.name.lower() for k in ("engram", "vllm", "psm_", "torch_", "nccl", "oix")
            ):
                try:
                    sz = entry.stat().st_size
                    entry.unlink(missing_ok=True)
                    removed_bytes += sz
                    removed_cnt += 1
                except Exception:
                    pass
        if removed_cnt:
            print(
                f"[oix-dual-pool] swept {removed_cnt} leaked /dev/shm files ({removed_bytes / (1024**3):.1f} GiB freed)",
                flush=True,
            )


def _ensure_local_model_staged(src_dir: Path, dst_dir: Path) -> None:
    """Self-heal local NVMe model staging after pod restarts so /tmp/DeepSeek-V4.1-Flash-1214 is always ready."""
    if not src_dir.is_dir():
        return
    src_shards = sorted(src_dir.glob("*.safetensors"))
    dst_shards = sorted(dst_dir.glob("*.safetensors")) if dst_dir.is_dir() else []
    if (dst_dir / "config.json").is_file() and len(dst_shards) == len(src_shards) and len(src_shards) > 0:
        if all(
            (dst_dir / s.name).is_file() and (dst_dir / s.name).stat().st_size == s.stat().st_size
            for s in src_shards
        ):
            print(f"[oix-dual-pool] local NVMe model already staged ({len(dst_shards)} shards) at {dst_dir}", flush=True)
            return
    print(f"[oix-dual-pool] staging {src_dir} -> {dst_dir} ({len(src_shards)} shards) ...", flush=True)
    dst_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    files = [p for p in src_dir.iterdir() if p.is_file()]
    from concurrent.futures import ThreadPoolExecutor

    def _copy_one(src: Path) -> None:
        dst = dst_dir / src.name
        if dst.is_file() and dst.stat().st_size == src.stat().st_size:
            return
        tmp = dst_dir / f".{src.name}.tmp"
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_copy_one, files))
    print(f"[oix-dual-pool] staged {len(files)} files to {dst_dir} in {time.time() - t0:.1f}s", flush=True)


def _spawn_vmm(oix_root: Path, python_bin: str, sock: Path, numa_node: int, log_file: Path) -> subprocess.Popen:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{oix_root / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    sock.unlink(missing_ok=True)
    cmd = [*_numactl_prefix(numa_node), python_bin, str(oix_root / "scripts" / "oix-vmm"), "serve", "--socket", str(sock)]
    lf = log_file.open("ab")
    return subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)


def _spawn_pool_worker(
    *,
    oix_root: Path,
    exp_dir: Path,
    python_bin: str,
    pool: str,
    queue_pool: str | None = None,
    numa_node: int,
    vmm_sock: Path | None,
    port_offset: int,
    allowed_modes: str | None = None,
    commit_cooldown_min: float = 0.0,
    holdout_config_json: str | None = None,
    confirm_promotion: bool = False,
    blue_green_hot_default: str | None = None,
    log_file: Path,
) -> subprocess.Popen:
    env = dict(os.environ)
    env["OIX_BASE_PORT_OFFSET"] = str(port_offset)
    if vmm_sock is not None:
        env["OIX_VMM_CUSTODY_SOCK"] = str(vmm_sock)
    else:
        env.pop("OIX_VMM_CUSTODY_SOCK", None)
        env.pop("IM_VMM_CUSTODY_SOCK", None)
    env["PYTHONPATH"] = f"{oix_root / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    cmd = [
        *_numactl_prefix(numa_node),
        python_bin,
        str(oix_root / "scripts" / "oix-worker"),
        "--exp-dir",
        str(exp_dir),
        "--pool",
        pool,
        "--loop",
        "--python-bin",
        python_bin,
    ]
    if queue_pool:
        cmd.extend(["--queue-pool", queue_pool])
    if allowed_modes:
        cmd.extend(["--allowed-modes", allowed_modes])
    if commit_cooldown_min and float(commit_cooldown_min) > 0:
        cmd.extend(["--commit-cooldown-min", str(commit_cooldown_min)])
    if holdout_config_json:
        cmd.extend(["--holdout-config-json", holdout_config_json])
    if confirm_promotion:
        cmd.append("--confirm-promotion")
    if blue_green_hot_default:
        cmd.extend(["--blue-green-hot-default", blue_green_hot_default])
    if vmm_sock is not None:
        cmd.extend(["--vmm-socket", str(vmm_sock)])
    lf = log_file.open("ab")
    return subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch OpenInferX GPU Node Workers (Hot+Promote 2-Lane, Symmetric, or Single-Pool)")
    ap.add_argument("--exp-dir", type=Path, required=True)
    ap.add_argument("--oix-root", type=Path, default=Path("/gpfs/users/jixinpeng/OpenInferX"))
    ap.add_argument("--python-bin", default="/opt/vllm-venv/bin/python3")
    ap.add_argument("--mode", choices=("hot-promote", "symmetric", "single-pool"), default="hot-promote")
    ap.add_argument("--commit-cooldown-min", type=float, default=0.0, help="Cooldown minutes between cold commits in single-pool mode")
    ap.add_argument("--holdout-config-json", default=None, help="Hidden holdout JSON passed strictly to oix-worker (never stored in agent-readable exp_config.json)")
    ap.add_argument("--confirm-promotion", action="store_true", default=True, help="Run in-place 25s confirm re-run before promoting a new Champion")
    ap.add_argument("--no-confirm-promotion", dest="confirm_promotion", action="store_false")
    ap.add_argument("--slow-gpus", default="0,1")
    ap.add_argument("--fast-gpus", default="2,3")
    ap.add_argument("--slow-numa", type=int, default=0)
    ap.add_argument("--fast-numa", type=int, default=1)
    ap.add_argument("--slow-vmm-sock", type=Path, default=Path("/tmp/oix-vmm-slow.sock"))
    ap.add_argument("--fast-vmm-sock", type=Path, default=Path("/tmp/oix-vmm-fast.sock"))
    ap.add_argument("--enable-vmm", action="store_true", default=True)
    ap.add_argument("--no-vmm", dest="enable_vmm", action="store_false")
    a = ap.parse_args()

    exp_dir = a.exp_dir.expanduser().resolve()
    oix_root = a.oix_root.expanduser().resolve()
    log_dir = exp_dir / "logs" / "dual_pool"
    log_dir.mkdir(parents=True, exist_ok=True)

    procs: dict[str, subprocess.Popen] = {}
    stop = False

    def _handle_sig(_sig, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    try:
        _cleanup_stale_node_procs()
        _ensure_local_model_staged(
            Path("/gpfs/shared_data/DeepSeek-V4.1-Flash-1214"),
            Path("/tmp/DeepSeek-V4.1-Flash-1214"),
        )
        slow_vmm_sock: Path | None = a.slow_vmm_sock if a.enable_vmm else None
        fast_vmm_sock: Path | None = a.fast_vmm_sock if a.enable_vmm else None
        if a.enable_vmm:
            print(f"[oix-dual-pool] starting slow VMM ({a.slow_vmm_sock}) on NUMA={a.slow_numa}", flush=True)
            procs["vmm_slow"] = _spawn_vmm(oix_root, a.python_bin, a.slow_vmm_sock, a.slow_numa, log_dir / "vmm_slow.log")
            print(f"[oix-dual-pool] starting fast VMM ({a.fast_vmm_sock}) on NUMA={a.fast_numa}", flush=True)
            procs["vmm_fast"] = _spawn_vmm(oix_root, a.python_bin, a.fast_vmm_sock, a.fast_numa, log_dir / "vmm_fast.log")
            time.sleep(3.0)
        else:
            a.slow_vmm_sock.unlink(missing_ok=True)
            a.fast_vmm_sock.unlink(missing_ok=True)
            print("[oix-dual-pool] VMM disabled (--no-vmm); workers will load directly from local NVMe with full HBM", flush=True)

        w0_modes: str | None = None
        w1_modes: str | None = None
        w0_cd: float = 0.0
        bg_hot_default: str | None = None
        spawn_w1 = True
        if a.mode == "hot-promote":
            w0_pool, w1_pool = "prod0", "prod1"
            w0_q, w1_q = "default", "default"
            # Symmetric 2xDEP2 pools use Blue-Green Hot<->Promote role swap (0s handover on Champion promotion).
            bg_hot_default = "prod1"
            print(f"[oix-dual-pool] HOT+PROMOTE BLUE-GREEN mode: prod0 (GPUs={a.slow_gpus}, NUMA={a.slow_numa}, port+0) <-> prod1 (GPUs={a.fast_gpus}, NUMA={a.fast_numa}, port+200), initial_hot={bg_hot_default}, confirm_promotion={a.confirm_promotion} -> shared eval_queue/", flush=True)
        elif a.mode == "single-pool":
            w0_pool, w1_pool = "prod0", "prod1"
            w0_q, w1_q = "default", None
            w0_cd = float(a.commit_cooldown_min)
            spawn_w1 = False
            print(f"[oix-dual-pool] SINGLE-POOL mode: prod0 (GPUs={a.slow_gpus}, NUMA={a.slow_numa}, port+0, commit_cooldown={w0_cd}m) -> eval_queue/", flush=True)
        else:
            w0_pool, w1_pool = "prod0", "prod1"
            w0_q, w1_q = "default", "default"
            print(f"[oix-dual-pool] SYMMETRIC mode: prod0 (GPUs={a.slow_gpus}, NUMA={a.slow_numa}, port+0) + prod1 (GPUs={a.fast_gpus}, NUMA={a.fast_numa}, port+200) -> shared eval_queue/", flush=True)

        procs["worker_0"] = _spawn_pool_worker(
            oix_root=oix_root,
            exp_dir=exp_dir,
            python_bin=a.python_bin,
            pool=w0_pool,
            queue_pool=w0_q,
            numa_node=a.slow_numa,
            vmm_sock=slow_vmm_sock,
            port_offset=0,
            allowed_modes=w0_modes,
            commit_cooldown_min=w0_cd,
            holdout_config_json=a.holdout_config_json,
            confirm_promotion=a.confirm_promotion,
            blue_green_hot_default=bg_hot_default,
            log_file=log_dir / f"worker_{w0_pool}.log",
        )
        if spawn_w1:
            procs["worker_1"] = _spawn_pool_worker(
                oix_root=oix_root,
                exp_dir=exp_dir,
                python_bin=a.python_bin,
                pool=w1_pool,
                queue_pool=w1_q,
                numa_node=a.fast_numa,
                vmm_sock=fast_vmm_sock,
                port_offset=200,
                allowed_modes=w1_modes,
                holdout_config_json=a.holdout_config_json,
                confirm_promotion=a.confirm_promotion,
                blue_green_hot_default=bg_hot_default,
                log_file=log_dir / f"worker_{w1_pool}.log",
            )

        while not stop:
            for name, p in list(procs.items()):
                rc = p.poll()
                if rc is not None:
                    print(f"[oix-dual-pool] WARNING: {name} exited rc={rc}; restarting in 5s", flush=True)
                    time.sleep(5.0)
                    if stop:
                        break
                    if name == "worker_0":
                        procs[name] = _spawn_pool_worker(
                            oix_root=oix_root, exp_dir=exp_dir, python_bin=a.python_bin,
                            pool=w0_pool, queue_pool=w0_q, numa_node=a.slow_numa,
                            vmm_sock=slow_vmm_sock, port_offset=0,
                            allowed_modes=w0_modes, commit_cooldown_min=w0_cd,
                            holdout_config_json=a.holdout_config_json,
                            confirm_promotion=a.confirm_promotion,
                            blue_green_hot_default=bg_hot_default,
                            log_file=log_dir / f"worker_{w0_pool}.log",
                        )
                    elif name == "worker_1":
                        procs[name] = _spawn_pool_worker(
                            oix_root=oix_root, exp_dir=exp_dir, python_bin=a.python_bin,
                            pool=w1_pool, queue_pool=w1_q, numa_node=a.fast_numa,
                            vmm_sock=fast_vmm_sock, port_offset=200,
                            allowed_modes=w1_modes,
                            holdout_config_json=a.holdout_config_json,
                            confirm_promotion=a.confirm_promotion,
                            blue_green_hot_default=bg_hot_default,
                            log_file=log_dir / f"worker_{w1_pool}.log",
                        )
                    elif name == "vmm_slow":
                        procs[name] = _spawn_vmm(oix_root, a.python_bin, a.slow_vmm_sock, a.slow_numa, log_dir / "vmm_slow.log")
                    elif name == "vmm_fast":
                        procs[name] = _spawn_vmm(oix_root, a.python_bin, a.fast_vmm_sock, a.fast_numa, log_dir / "vmm_fast.log")
            time.sleep(2.0)
    finally:
        for p in procs.values():
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except Exception:
                try:
                    p.terminate()
                except Exception:
                    pass
        for p in procs.values():
            try:
                p.wait(timeout=8.0)
            except Exception:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
