#!/usr/bin/env python3
"""In-Pod Resilient B300 Resident Supervisor.

Keeps a B300 Volcano Job alive continuously across code updates, engine restarts,
B0 Stock baseline runs, Fast/Slow tier switching, and experimental candidate
crashes — so the allocated B300 GPU is NEVER released back to the queue until
explicitly commanded (`shutdown`).

Control protocol (GPFS atomic JSON, zero kubectl needed):
  Control file:  <runtime_dir>/supervisors/<slot>/desired.json
  Status file:   <runtime_dir>/supervisors/<slot>/status.json
  Logs dir:      <runtime_dir>/supervisors/<slot>/logs/

Supported `mode` values in desired.json (bump `generation` integer to trigger transition):
  - "idle":     Keep pod alive, no GPU child running.
  - "service":  Run a long-lived child command (`cmd`), auto-restarting on crash with backoff.
  - "oneshot":  Run a one-shot command (`cmd`) once for this `generation`, record exit code & log,
                then stay alive in idle waiting for the next generation!
  - "shutdown": Cleanly terminate child and exit PID 1 (releases GPU).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.umask(0o000)

sys.path.insert(0, "/gpfs/users/jixinpeng/opencompiler/src")
from opencompiler.engine.artifacts import atomic_json


def _kill_tree(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass


def main() -> int:
    p = argparse.ArgumentParser(description="Resilient in-pod B300 GPU supervisor")
    p.add_argument("--slot", required=True, help="Logical GPU slot name, e.g. fast or slow")
    p.add_argument("--runtime-dir", type=Path, default=Path("/gpfs/users/jixinpeng/opencompiler/runtime"))
    p.add_argument("--initial-cmd", default="", help="Optional initial service command if desired.json absent")
    p.add_argument("--poll-s", type=float, default=1.0)
    a = p.parse_args()

    sup_dir = (a.runtime_dir / "supervisors" / a.slot).resolve()
    logs_dir = sup_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    desired_path = sup_dir / "desired.json"
    status_path = sup_dir / "status.json"

    if not desired_path.is_file():
        init_state = (
            {"generation": 1, "mode": "service", "cmd": a.initial_cmd}
            if a.initial_cmd.strip()
            else {"generation": 0, "mode": "idle", "cmd": ""}
        )
        atomic_json(desired_path, init_state)

    active_gen: int | None = None
    active_mode: str = "idle"
    active_cmd: str = ""
    child: subprocess.Popen[Any] | None = None
    child_log_path: str | None = None
    oneshot_done_gen: int | None = None
    last_rc: int | None = None
    restart_count = 0
    last_hb = 0.0
    stop_flag = False

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    def _write_status(state_label: str) -> None:
        atomic_json(
            status_path,
            {
                "slot": a.slot,
                "hostname": socket.gethostname(),
                "ip": socket.gethostbyname(socket.gethostname()),
                "supervisor_pid": os.getpid(),
                "state": state_label,
                "active_generation": active_gen,
                "active_mode": active_mode,
                "active_cmd": active_cmd,
                "child_pid": child.pid if (child is not None and child.poll() is None) else None,
                "child_log": child_log_path,
                "last_exit_code": last_rc,
                "oneshot_done_generation": oneshot_done_gen,
                "restart_count": restart_count,
                "heartbeat_at": time.time(),
            },
        )

    def _launch_child(cmd: str, gen: int, tag: str) -> subprocess.Popen[Any]:
        nonlocal child_log_path
        log_file = logs_dir / f"gen-{gen:04d}-{tag}-{int(time.time())}.log"
        child_log_path = str(log_file)
        fh = log_file.open("w", encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONPATH"] = "/gpfs/users/jixinpeng/opencompiler/src:" + env.get("PYTHONPATH", "")
        env["PYTHONUNBUFFERED"] = "1"
        return subprocess.Popen(
            ["/bin/bash", "-lc", cmd],
            cwd="/gpfs/users/jixinpeng/opencompiler",
            env=env,
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    _write_status("starting")
    print(f"[supervisor:{a.slot}] online on {socket.gethostname()} ({desired_path})", flush=True)

    try:
        while not stop_flag:
            try:
                desired = json.loads(desired_path.read_text(encoding="utf-8"))
            except Exception:
                desired = {"generation": active_gen or 0, "mode": "idle", "cmd": ""}

            gen = int(desired.get("generation", 0))
            mode = str(desired.get("mode", "idle"))
            cmd = str(desired.get("cmd", ""))

            if mode == "shutdown":
                _kill_tree(child)
                child = None
                _write_status("shutdown")
                print(f"[supervisor:{a.slot}] shutdown requested at gen={gen}", flush=True)
                return 0

            # Generation changed -> stop previous child cleanly and apply new desired state
            if gen != active_gen:
                _kill_tree(child)
                child = None
                active_gen = gen
                active_mode = mode
                active_cmd = cmd
                restart_count = 0
                last_rc = None

                if mode == "service" and cmd.strip():
                    child = _launch_child(cmd, gen, "service")
                    _write_status("running_service")
                elif mode == "oneshot" and cmd.strip() and oneshot_done_gen != gen:
                    child = _launch_child(cmd, gen, "oneshot")
                    _write_status("running_oneshot")
                else:
                    _write_status("idle")
                last_hb = time.monotonic()

            # Monitor running child
            if child is not None:
                rc = child.poll()
                if rc is not None:
                    last_rc = rc
                    child = None
                    if active_mode == "oneshot":
                        oneshot_done_gen = active_gen
                        _write_status("oneshot_completed" if rc == 0 else "oneshot_failed")
                    elif active_mode == "service" and active_cmd.strip():
                        restart_count += 1
                        _write_status("restarting_service")
                        backoff = min(30.0, 2.0 * restart_count)
                        time.sleep(backoff)
                        if not stop_flag:
                            child = _launch_child(active_cmd, active_gen or 0, f"restart{restart_count}")
                            _write_status("running_service")
                    last_hb = time.monotonic()

            now = time.monotonic()
            if now - last_hb >= 10.0:
                state_lbl = (
                    f"running_{active_mode}"
                    if (child is not None and child.poll() is None)
                    else ("oneshot_done" if oneshot_done_gen == active_gen and active_mode == "oneshot" else "idle")
                )
                _write_status(state_lbl)
                last_hb = now

            time.sleep(a.poll_s)
    finally:
        _kill_tree(child)
        _write_status("exited")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
