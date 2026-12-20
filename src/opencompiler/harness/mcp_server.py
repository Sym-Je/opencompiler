"""Zero-dependency stdio MCP server for Antigravity (agy) workers."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .tools import CompilerTools, tool_definitions


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenCompiler stdio MCP server")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--runtime-dir", type=Path, default=None)
    parser.add_argument("--workspace", type=Path, default=None)
    parser.add_argument("--worker", default=None)
    args = parser.parse_args()

    cfg_path = args.config or (Path(os.environ["OPENCOMPILER_CONFIG"]) if "OPENCOMPILER_CONFIG" in os.environ else None)
    run_dir = args.run_dir or (Path(os.environ["OPENCOMPILER_RUN_DIR"]) if "OPENCOMPILER_RUN_DIR" in os.environ else None)
    runtime_dir = args.runtime_dir or (
        Path(os.environ["OPENCOMPILER_RUNTIME_DIR"]) if "OPENCOMPILER_RUNTIME_DIR" in os.environ else None
    )
    workspace = args.workspace or (Path(os.environ["OPENCOMPILER_WORKSPACE"]) if "OPENCOMPILER_WORKSPACE" in os.environ else None)
    worker = args.worker or os.environ.get("OPENCOMPILER_WORKER")

    if not all((cfg_path, run_dir, runtime_dir, workspace, worker)):
        raise SystemExit(
            "Missing required MCP args/env: OPENCOMPILER_CONFIG, OPENCOMPILER_RUN_DIR, "
            "OPENCOMPILER_RUNTIME_DIR, OPENCOMPILER_WORKSPACE, OPENCOMPILER_WORKER"
        )

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tools = CompilerTools(run_dir, runtime_dir, workspace, worker, cfg)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "id" not in req:
            continue
        req_id = req["id"]
        method = req.get("method")
        params = req.get("params") or {}

        if method == "initialize":
            result = {
                "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "opencompiler", "version": "0.1.0"},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": tool_definitions()}
        elif method == "tools/call":
            try:
                val = tools.call(params["name"], params.get("arguments") or {})
                result = {"content": [{"type": "text", "text": json.dumps(val, ensure_ascii=False)}], "isError": False}
            except Exception as exc:
                result = {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                }
        else:
            sys.stdout.write(
                json.dumps({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Method not found"}})
                + "\n"
            )
            sys.stdout.flush()
            continue

        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
