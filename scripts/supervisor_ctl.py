#!/usr/bin/env python3
"""CPU-side controller for the in-pod B300 Resident Supervisors (fast / slow)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/gpfs/users/jixinpeng/opencompiler/src")
from opencompiler.engine.artifacts import atomic_json


def main() -> int:
    p = argparse.ArgumentParser(description="Control resident B300 pods without releasing GPUs")
    p.add_argument("--runtime-dir", type=Path, default=Path("/gpfs/users/jixinpeng/opencompiler/runtime"))
    sub = p.add_subparsers(dest="action", required=True)

    st = sub.add_parser("status")
    st.add_argument("slot", nargs="?", default=None)

    for act in ("service", "oneshot"):
        sp = sub.add_parser(act)
        sp.add_argument("slot")
        sp.add_argument("--cmd", required=True)

    for act in ("idle", "shutdown"):
        sp = sub.add_parser(act)
        sp.add_argument("slot")

    tl = sub.add_parser("tail")
    tl.add_argument("slot")
    tl.add_argument("-n", type=int, default=60)

    a = p.parse_args()
    base = a.runtime_dir / "supervisors"

    if a.action == "status":
        slots = [a.slot] if a.slot else sorted(d.name for d in base.iterdir() if d.is_dir()) if base.is_dir() else []
        out = {}
        for s in slots:
            spath = base / s / "status.json"
            if spath.is_file():
                d = json.loads(spath.read_text(encoding="utf-8"))
                d["stale_s"] = round(max(0.0, time.time() - float(d.get("heartbeat_at", 0.0))), 1)
                out[s] = d
            else:
                out[s] = {"slot": s, "state": "not_started"}
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if a.action == "tail":
        spath = base / a.slot / "status.json"
        if not spath.is_file():
            print("No status.json yet")
            return 1
        d = json.loads(spath.read_text(encoding="utf-8"))
        lpath = d.get("child_log")
        if not lpath or not Path(lpath).is_file():
            print(f"No child log found: {lpath}")
            return 1
        lines = Path(lpath).read_text(encoding="utf-8", errors="replace").splitlines()
        print("\n".join(lines[-a.n :]))
        return 0

    dpath = base / a.slot / "desired.json"
    dpath.parent.mkdir(parents=True, exist_ok=True)
    cur_gen = 0
    if dpath.is_file():
        cur_gen = int(json.loads(dpath.read_text(encoding="utf-8")).get("generation", 0))
    new_state = {
        "generation": cur_gen + 1,
        "mode": a.action,
        "cmd": getattr(a, "cmd", ""),
        "updated_at": time.time(),
    }
    atomic_json(dpath, new_state)
    print(json.dumps(new_state, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
