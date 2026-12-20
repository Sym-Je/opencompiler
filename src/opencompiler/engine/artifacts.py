"""Content-bound, immutable candidate bundles and L0 static preflight checks.

Zero GPU/torch dependencies so CPU control-plane & MCP workers can validate,
deduplicate, and reject broken candidates in <1s before touching any GPU.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{hashlib.md5(str(path).encode()).hexdigest()[:6]}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def checked_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}", value):
        raise ValueError(f"Invalid artifact ID: {value!r}")
    return value


def safe_child(root: Path, rel_name: str) -> Path:
    if not isinstance(rel_name, str) or not rel_name or Path(rel_name).is_absolute():
        raise ValueError(f"Expected relative path, got {rel_name!r}")
    if any(part == ".." for part in Path(rel_name).parts):
        raise ValueError(f"Path traversal forbidden: {rel_name!r}")
    cur = root
    for part in Path(rel_name).parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Symlinks are forbidden inside candidate bundles: {rel_name!r}")
    resolved = (root / rel_name).resolve()
    resolved.relative_to(root.resolve())
    return root / rel_name


def manifest_digest(manifest: dict[str, Any]) -> str:
    return digest(json.dumps(manifest, sort_keys=True).encode("utf-8"))


def content_hash_from_files(files: dict[str, bytes]) -> str:
    """Content-only digest independent of random candidate ID (for deduplication)."""
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(hashlib.sha256(files[rel]).digest())
    return h.hexdigest()


def static_preflight_check(files: dict[str, bytes], entrypoint: str = "forward.py") -> dict[str, Any]:
    """L0 CPU preflight (<1s): syntax check, contract check (`build`), CUDA-graph hazard scan."""
    errors: list[str] = []
    warnings: list[str] = []

    if entrypoint not in files:
        return {"ok": False, "errors": [f"Missing required entrypoint {entrypoint!r}"], "warnings": []}

    has_build = False
    for rel, raw in sorted(files.items()):
        if not rel.endswith(".py"):
            continue
        try:
            src = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"{rel}: not valid UTF-8 ({exc})")
            continue
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as exc:
            errors.append(f"{rel}:{exc.lineno}: SyntaxError: {exc.msg}")
            continue

        if rel == entrypoint:
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == "build":
                    has_build = True
                    break

        # Detect obvious CUDA graph capture hazards inside `def forward(...)`
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "forward":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        if sub.func.attr == "synchronize":
                            warnings.append(
                                f"{rel}:{sub.lineno}: torch.cuda.synchronize() inside forward() breaks CUDA graph capture"
                            )
                        elif sub.func.attr == "item":
                            warnings.append(
                                f"{rel}:{sub.lineno}: .item() inside forward() causes host sync / breaks CUDA graph capture"
                            )

    if not has_build:
        errors.append(f"{entrypoint}: missing top-level `def build(context):` function")

    return {"ok": not errors, "errors": errors, "warnings": warnings}


def read_bundle(root: Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    if root.is_symlink():
        raise ValueError("Candidate directory must not be a symlink")
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing manifest.json in {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required_keys = {"schema", "id", "entrypoint", "files"}
    if not required_keys.issubset(manifest.keys()) or manifest["schema"] != 1:
        raise ValueError("Unsupported candidate manifest schema")
    checked_id(manifest["id"])
    files = manifest["files"]
    if not isinstance(files, dict) or not files or len(files) > 64:
        raise ValueError("Candidate must declare 1..64 files")
    if manifest["entrypoint"] not in files or not manifest["entrypoint"].endswith(".py"):
        raise ValueError("Entrypoint must be a declared .py file")

    payload: dict[str, bytes] = {}
    for rel, expected_sha in files.items():
        p = safe_child(root, rel)
        if not p.is_file() or p.stat().st_size > 8 * 1024 * 1024:
            raise ValueError(f"Invalid candidate file: {rel}")
        data = p.read_bytes()
        if digest(data) != expected_sha:
            raise ValueError(f"Checksum mismatch for {rel}")
        payload[rel] = data

    actual = {
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    if actual != set(files) | {"manifest.json"}:
        raise ValueError(f"Undeclared files in bundle: {sorted(actual - (set(files) | {'manifest.json'}))}")
    return manifest, payload


def publish_bundle(
    source_dir: Path,
    dest_root: Path,
    candidate_id: str,
    *,
    entrypoint: str = "forward.py",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate, preflight-check, and freeze a candidate directory into an immutable snapshot."""
    checked_id(candidate_id)
    if not source_dir.is_dir():
        raise ValueError(f"Source directory does not exist: {source_dir}")

    files: dict[str, bytes] = {}
    for path in sorted(source_dir.rglob("*")):
        if "__pycache__" in path.parts or path.name.endswith(".pyc"):
            continue
        if path.is_symlink():
            raise ValueError(f"Symlink forbidden in candidate source: {path}")
        if not path.is_file() or path.name == "manifest.json":
            continue
        if path.stat().st_size > 8 * 1024 * 1024:
            raise ValueError(f"File exceeds 8 MiB limit: {path}")
        rel = str(path.relative_to(source_dir))
        files[rel] = path.read_bytes()

    if not 1 <= len(files) <= 64:
        raise ValueError("Candidate must contain 1..64 files")

    preflight = static_preflight_check(files, entrypoint=entrypoint)
    if not preflight["ok"]:
        raise ValueError("L0 static preflight failed: " + "; ".join(preflight["errors"]))

    c_hash = content_hash_from_files(files)
    manifest: dict[str, Any] = {
        "schema": 1,
        "id": candidate_id,
        "entrypoint": entrypoint,
        "content_sha256": c_hash,
        "files": {k: digest(v) for k, v in sorted(files.items())},
    }
    if extra_meta:
        manifest["meta"] = extra_meta

    dest = dest_root / candidate_id
    dest.mkdir(parents=True, exist_ok=False)
    try:
        for rel, data in files.items():
            p = safe_child(dest, rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        atomic_json(dest / "manifest.json", manifest)
        read_bundle(dest)
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise

    return {
        "candidate_id": candidate_id,
        "directory": str(dest),
        "manifest_digest": manifest_digest(manifest),
        "content_sha256": c_hash,
        "files": manifest["files"],
        "preflight": preflight,
    }
