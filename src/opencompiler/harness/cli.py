"""Direct CLI tool bridge for CompilerTools (parallel-worker safe alongside MCP)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .tools import CompilerTools


def main() -> int:
    p = argparse.ArgumentParser(description="OpenCompiler worker tool CLI")
    p.add_argument("tool", help="Tool name (protocol_status, publish_candidate, submit_candidate, ...)")
    p.add_argument("args_json", nargs="?", default="{}", help="JSON object of tool arguments")
    a = p.parse_args()

    cfg_path = Path(os.environ["OPENCOMPILER_CONFIG"])
    run_dir = Path(os.environ["OPENCOMPILER_RUN_DIR"])
    runtime_dir = Path(os.environ["OPENCOMPILER_RUNTIME_DIR"])
    workspace = Path(os.environ["OPENCOMPILER_WORKSPACE"])
    worker = os.environ["OPENCOMPILER_WORKER"]

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tools = CompilerTools(run_dir, runtime_dir, workspace, worker, cfg)
    res = tools.call(a.tool, json.loads(a.args_json))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
