"""Antigravity (agy) + Gemini Neon native worker session supervisor.

Replaces Claude Code invocation with `/gpfs/users/jixinpeng/.local/bin/agy`:
- Model pinned to `gemini-4-neon-high` (or `gemini-4-neon-xhigh`).
- Native conversation persistence (`--conversation <id>`) so Antigravity owns
  context management and automatic compaction (TKCC §4.4 Bitter Lesson).
- Process-group supervision with clean SIGTERM/SIGKILL timeouts and full
  NDJSON stream archiving.
"""

from __future__ import annotations

import collections
import fcntl
import json
import os
import shutil
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from ..engine.artifacts import atomic_json

DEFAULT_AGY_BIN = "/gpfs/users/jixinpeng/.local/bin/agy"
DEFAULT_MODEL = "gemini-4-neon-high"
ALLOWED_NEON_MODELS = frozenset(
    {
        "gemini-4-neon-high",
        "gemini-4-neon-xhigh",
        "gemini-4-neon-medium",
        "gemini-4-neon-low",
    }
)


def resolve_agy_bin(explicit: str | None = None) -> str:
    candidate = explicit or os.environ.get("OPENCOMPILER_AGY_BIN") or DEFAULT_AGY_BIN
    if Path(candidate).is_file() and os.access(candidate, os.X_OK):
        return candidate
    found = shutil.which("agy")
    if found:
        return found
    raise FileNotFoundError(f"Antigravity CLI (`agy`) not found at {candidate!r} or in PATH")


_TRANSIENT_ERROR_PATTERNS = (
    "bad gateway",
    "oauth2.googleapis.com",
    "loadcodeassist",
    "forbidden",
    "not recognized as a known model",
    "stream reading",
    "connection reset",
    "tls handshake timeout",
    "eof",
    "502",
    "503",
    "429",
    "temporarily unavailable",
)


def is_transient_transport_error(stderr_text: str) -> bool:
    low = (stderr_text or "").lower()
    return any(pat in low for pat in _TRANSIENT_ERROR_PATTERNS)


def invoke_agy_turn(
    prompt: str,
    workspace: Path,
    output_dir: Path,
    *,
    model: str = DEFAULT_MODEL,
    effort: str = "high",
    conversation_id: str | None = None,
    add_dirs: tuple[Path, ...] = (),
    extra_env: dict[str, str] | None = None,
    timeout_s: float = 600.0,
    agy_bin: str | None = None,
    auto_approve: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one non-interactive Antigravity turn using `agy --print --output-format stream-json`."""
    if model not in ALLOWED_NEON_MODELS:
        raise ValueError(f"Unsupported model {model!r}; expected one of {sorted(ALLOWED_NEON_MODELS)}")

    bin_path = resolve_agy_bin(agy_bin)
    workspace.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        bin_path,
        "--print",
        prompt,
        "--model",
        model,
        "--output-format",
        "stream-json",
    ]
    if auto_approve:
        cmd.append("--dangerously-skip-permissions")
    if conversation_id:
        cmd += ["--conversation", conversation_id]
    for d in add_dirs:
        cmd += ["--add-dir", str(Path(d).resolve())]

    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)

    invocation = {
        "argv": [a if a != prompt else "<prompt>" for a in cmd],
        "prompt_chars": len(prompt),
        "cwd": str(workspace.resolve()),
        "model": model,
        "effort": effort,
        "conversation_id": conversation_id,
        "timeout_s": timeout_s,
        "started_at": time.time(),
    }
    atomic_json(output_dir / "invocation.json", invocation)

    started = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=workspace,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        start_new_session=True,
    )
    invocation["pid"] = proc.pid
    atomic_json(output_dir / "invocation.json", invocation)

    events: collections.deque[dict[str, Any]] = collections.deque(maxlen=4096)
    reader_errors: list[str] = []

    def _drain(pipe: Any, log_path: Path, parse_json: bool) -> None:
        try:
            with log_path.open("w", encoding="utf-8") as log:
                for line in iter(pipe.readline, ""):
                    log.write(line)
                    log.flush()
                    if parse_json:
                        try:
                            ev = json.loads(line)
                            if isinstance(ev, dict):
                                events.append(ev)
                        except json.JSONDecodeError:
                            pass
        except Exception as exc:
            reader_errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            pipe.close()

    threads = [
        threading.Thread(target=_drain, args=(proc.stdout, output_dir / "events.jsonl", True), daemon=True),
        threading.Thread(target=_drain, args=(proc.stderr, output_dir / "stderr.log", False), daemon=True),
    ]
    for t in threads:
        t.start()

    timed_out = False
    try:
        proc.wait(timeout=max(1.0, timeout_s - (time.monotonic() - started)))
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
        for t in threads:
            t.join(timeout=10)

    ev_list = list(events)
    detected_conv = conversation_id
    observed_model = None
    final_result: dict[str, Any] = {}
    for ev in ev_list:
        if ev.get("event") == "init":
            if ev.get("conversation_id"):
                detected_conv = ev["conversation_id"]
            init_body = ev.get("init") or {}
            if isinstance(init_body, dict) and init_body.get("model"):
                observed_model = init_body["model"]
        elif ev.get("event") == "result":
            res_body = ev.get("result") or {}
            if isinstance(res_body, dict):
                final_result = res_body
                if res_body.get("conversation_id"):
                    detected_conv = res_body["conversation_id"]

    model_verified = observed_model == model
    status_ok = final_result.get("status") == "SUCCESS"
    stderr_text = ""
    try:
        stderr_text = (output_dir / "stderr.log").read_text(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ok_flag = proc.returncode == 0 and not timed_out and not reader_errors and model_verified and status_ok
    transient = (not ok_flag) and (not timed_out) and is_transient_transport_error(stderr_text)
    result = {
        "ok": ok_flag,
        "exit_code": proc.returncode,
        "timed_out": timed_out,
        "transient_error": transient,
        "reader_errors": reader_errors,
        "elapsed_s": round(time.monotonic() - started, 3),
        "model": model,
        "observed_model": observed_model,
        "model_identity_verified": model_verified,
        "status": final_result.get("status"),
        "usage": final_result.get("usage"),
        "num_turns": final_result.get("num_turns"),
        "conversation_id": detected_conv,
        "event_count": len(ev_list),
    }
    atomic_json(output_dir / "result.json", result)
    return result, ev_list


class AgyWorkerSession:
    """Crash-safe persistent Antigravity session for one parallel compiler worker."""

    def __init__(
        self,
        session_dir: Path,
        workspace: Path,
        *,
        worker_id: str,
        model: str = DEFAULT_MODEL,
        effort: str = "high",
        add_dirs: tuple[Path, ...] = (),
        extra_env: dict[str, str] | None = None,
        agy_bin: str | None = None,
    ) -> None:
        self.session_dir = session_dir.resolve()
        self.workspace = workspace.resolve()
        self.worker_id = worker_id
        self.model = model
        self.effort = effort
        self.add_dirs = add_dirs
        self.extra_env = dict(extra_env or {})
        self.agy_bin = agy_bin
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.state_path = self.session_dir / "session_state.json"
        self._lock_fh = (self.session_dir / "owner.lock").open("a+")
        fcntl.flock(self._lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if self.state_path.is_file():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        else:
            self.state = {
                "worker_id": worker_id,
                "model": model,
                "effort": effort,
                "conversation_id": None,
                "round": 0,
                "created_at": time.time(),
            }
            atomic_json(self.state_path, self.state)

    @property
    def has_conversation(self) -> bool:
        return bool(self.state.get("conversation_id"))

    def reset_conversation(self) -> None:
        self.state["conversation_id"] = None
        self.state["last_updated_at"] = time.time()
        atomic_json(self.state_path, self.state)

    def run_round(self, prompt: str, *, timeout_s: float = 600.0) -> dict[str, Any]:
        self.state["round"] += 1
        rnd = self.state["round"]
        round_dir = self.session_dir / f"round-{rnd:05d}"
        res, _ = invoke_agy_turn(
            prompt,
            self.workspace,
            round_dir,
            model=self.model,
            effort=self.effort,
            conversation_id=self.state.get("conversation_id"),
            add_dirs=self.add_dirs,
            extra_env=self.extra_env,
            timeout_s=timeout_s,
            agy_bin=self.agy_bin,
        )
        if res.get("conversation_id"):
            self.state["conversation_id"] = res["conversation_id"]
        self.state["last_round_ok"] = res["ok"]
        self.state["last_updated_at"] = time.time()
        atomic_json(self.state_path, self.state)
        return res

    def close(self) -> None:
        try:
            fcntl.flock(self._lock_fh, fcntl.LOCK_UN)
        finally:
            self._lock_fh.close()
