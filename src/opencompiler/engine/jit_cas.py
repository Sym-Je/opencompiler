"""Lock-free shared CAS CUDA compilation isolator + ptxas, occupancy, symbol & SASS auditor.

Stores ABI-keyed `.so` extensions in a shared content-addressed directory with atomic
`<pid>_<tid>` staging + `os.replace()` (zero file locks, crash-safe across processes/pods).

Enforces static hardware hygiene before loading:
- Exact target SM architecture auto-detected from the live GPU (or `OPENCOMPILER_CUDA_ARCH`)
- `ptxas` register spill / stack-frame audit (0 spills by default) + SM occupancy & limiter
- 0 `STB_GNU_UNIQUE` (`u`) symbols via `nm -D` (prevents reload symbol clashes)
- Static SASS instruction mix via `cuobjdump --dump-sass` (zero privileges)
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Sequence

_STDERR_LOCK = threading.Lock()
_RAW_CDLL_CACHE: dict[str, ctypes.CDLL] = {}

_PTXAS_FUNC_RE = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_PTXAS_STACK_RE = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
_PTXAS_REG_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes\s+smem")


def default_cas_root() -> Path:
    env_dir = os.environ.get("OPENCOMPILER_CAS_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    env_cache = os.environ.get("OPENCOMPILER_CACHE_DIR")
    if env_cache:
        return (Path(env_cache).expanduser() / "cas").resolve()
    repo_root = Path(__file__).resolve().parents[3]
    if (repo_root / "pyproject.toml").is_file():
        return (repo_root / "cache" / "cas").resolve()
    return (Path.cwd() / "cache" / "cas").resolve()


def _estimate_occupancy(registers: int, smem_bytes: int, *, block_threads: int = 256) -> dict[str, Any]:
    """Estimate theoretical SM occupancy % & primary limiter (register vs smem) with zero privileges."""
    max_threads_sm = 2048
    max_regs_sm = 65536
    max_smem_sm = 233472
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            max_threads_sm = int(getattr(props, "max_threads_per_multi_processor", max_threads_sm) or max_threads_sm)
            max_regs_sm = int(getattr(props, "regs_per_multiprocessor", max_regs_sm) or max_regs_sm)
            max_smem_sm = int(getattr(props, "shared_memory_per_multiprocessor", max_smem_sm) or max_smem_sm)
    except Exception:
        pass
    warps_per_block = max(1, (block_threads + 31) // 32)
    regs_per_warp = ((max(1, registers) * 32 + 255) // 256) * 256
    blocks_by_regs = (max_regs_sm // max(1, regs_per_warp)) // warps_per_block
    blocks_by_threads = max_threads_sm // block_threads
    blocks_by_smem = (max_smem_sm // smem_bytes) if smem_bytes > 0 else blocks_by_threads
    active_blocks = max(0, min(blocks_by_regs, blocks_by_threads, blocks_by_smem))
    occ_pct = round(min(100.0, (active_blocks * block_threads) / max(1, max_threads_sm) * 100.0), 1)
    if blocks_by_regs <= blocks_by_smem and blocks_by_regs < blocks_by_threads:
        limiter = "registers"
    elif blocks_by_smem < blocks_by_threads:
        limiter = "smem"
    else:
        limiter = "none"
    return {"theoretical_occupancy_pct": occ_pct, "limiter": limiter, "ref_block_threads": block_threads}


def audit_sass_mix(so_path: Path) -> dict[str, Any]:
    """Zero-privilege static SASS instruction mix via `cuobjdump --dump-sass` (pure CPU)."""
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not Path(cuobjdump).is_file() or not so_path.is_file():
        return {"skipped": True}
    try:
        proc = subprocess.run([cuobjdump, "--dump-sass", str(so_path)], capture_output=True, text=True, timeout=15, check=False)
        if proc.returncode != 0:
            return {"skipped": True}
        counts = {"mma_tensor": 0, "async_copy": 0, "global_mem": 0, "shared_mem": 0, "barrier": 0, "fp_alu": 0, "total_insns": 0}
        for line in proc.stdout.splitlines():
            if "/*" not in line or "*/" not in line:
                continue
            body = line.split("*/", 1)[1].strip()
            if body.startswith("@"):
                parts = body.split(None, 1)
                body = parts[1] if len(parts) > 1 else ""
            op = (body.split(None, 1)[0] if body else "").upper()
            if not op:
                continue
            counts["total_insns"] += 1
            if op.startswith(("HMMA", "UTCMMA", "UMMA", "GMMA", "WGMMA", "QSPC", "MMA")):
                counts["mma_tensor"] += 1
            elif op.startswith(("LDGSTS", "UTMALDG", "UTMASTG", "CP.ASYNC", "SYNCS")):
                counts["async_copy"] += 1
            elif op.startswith(("LDG", "STG", "ATOMG", "REDG")):
                counts["global_mem"] += 1
            elif op.startswith(("LDS", "STS", "LDSM", "STSM", "ATOMS")):
                counts["shared_mem"] += 1
            elif op.startswith(("BAR", "DEPBAR", "MEMBAR", "ELECT", "WARPSYNC")):
                counts["barrier"] += 1
            elif op.startswith(("FFMA", "FMUL", "FADD", "HFMA", "HMUL", "HADD", "MUFU")):
                counts["fp_alu"] += 1
        return {"skipped": False, **counts}
    except Exception:
        return {"skipped": True}


def resolve_cuda_arch(arch: str | None = None) -> str:
    target = arch or os.environ.get("OPENCOMPILER_CUDA_ARCH")
    if not target:
        try:
            import torch

            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability()
                target = f"sm_{major}{minor}{'a' if major >= 9 else ''}"
        except Exception:
            pass
    if not target:
        raise RuntimeError(
            "Unable to auto-detect CUDA architecture (no CUDA GPU available); set OPENCOMPILER_CUDA_ARCH (e.g. sm_90a)"
        )
    if not re.fullmatch(r"sm_[0-9]{2,3}[af]?", target):
        raise ValueError(f"Invalid CUDA arch {target!r}")
    return target


def audit_ptxas_log(
    log_text: str,
    *,
    expected_arch: str | None = None,
    allow_spills: bool = False,
) -> dict[str, Any]:
    """Parse `nvcc -Xptxas -v` output and audit register spills, stack frames, occupancy, and arch."""
    kernels: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in (log_text or "").splitlines():
        m_fn = _PTXAS_FUNC_RE.search(line)
        if m_fn:
            if current is not None:
                kernels.append(current)
            current = {
                "function": m_fn.group(1),
                "arch": m_fn.group(2),
                "registers": 0,
                "smem_bytes": 0,
                "stack_bytes": 0,
                "spill_stores": 0,
                "spill_loads": 0,
            }
            continue
        if current is None:
            continue
        if m_st := _PTXAS_STACK_RE.search(line):
            current["stack_bytes"], current["spill_stores"], current["spill_loads"] = (
                int(m_st.group(1)),
                int(m_st.group(2)),
                int(m_st.group(3)),
            )
        if m_reg := _PTXAS_REG_RE.search(line):
            current["registers"] = int(m_reg.group(1))
        if m_sm := _PTXAS_SMEM_RE.search(line):
            current["smem_bytes"] = int(m_sm.group(1))
    if current is not None:
        kernels.append(current)

    violations: list[str] = []
    max_regs = 0
    total_spill_bytes = 0
    for k in kernels:
        max_regs = max(max_regs, k["registers"])
        spills = k["stack_bytes"] + k["spill_stores"] + k["spill_loads"]
        total_spill_bytes += spills
        k.update(_estimate_occupancy(k["registers"], k.get("smem_bytes", 0)))
        if not allow_spills and spills > 0:
            violations.append(
                f"{k['function']}: stack={k['stack_bytes']}B spill_st={k['spill_stores']}B spill_ld={k['spill_loads']}B"
            )
        if expected_arch and k["arch"] and k["arch"] != expected_arch:
            if expected_arch.endswith("a") or not k["arch"].startswith(expected_arch):
                violations.append(f"{k['function']}: arch={k['arch']} != expected {expected_arch}")

    return {
        "ok": len(violations) == 0,
        "kernel_count": len(kernels),
        "max_registers": max_regs,
        "total_spill_bytes": total_spill_bytes,
        "violations": violations,
        "kernels": kernels,
    }


def audit_shared_object_symbols(so_path: Path) -> dict[str, Any]:
    """Verify compiled `.so` exports 0 `STB_GNU_UNIQUE` ('u') symbols."""
    nm = shutil.which("nm")
    if not nm or not so_path.is_file():
        return {"ok": True, "skipped": True, "gnu_unique_symbols": []}
    proc = subprocess.run([nm, "-D", "--defined-only", str(so_path)], capture_output=True, text=True, check=False)
    unique_syms = [parts[2] for line in proc.stdout.splitlines() if len(parts := line.split()) >= 3 and parts[1] == "u"]
    return {"ok": len(unique_syms) == 0, "skipped": False, "gnu_unique_symbols": unique_syms[:20]}


def _abi_key(arch: str) -> str:
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    try:
        import torch

        pt_tag = re.sub(r"[^a-zA-Z0-9._-]", "_", str(torch.__version__))
        cu_tag = re.sub(r"[^a-zA-Z0-9._-]", "_", str(getattr(torch.version, "cuda", "nocuda")))
    except Exception:
        pt_tag, cu_tag = "notorch", "nocuda"
    return f"{py_tag}-pt{pt_tag}-cu{cu_tag}-{arch}"


def _load_so_module(mod_name: str, so_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load extension module from {so_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _compile_with_cas(
    *,
    prefix: str,
    name: str,
    abi: str,
    target_arch: str,
    key_payload: dict[str, Any],
    mem_cache: dict[str, Any],
    load_fn: Callable[[str, Path], Any],
    build_fn: Callable[[str, Path], tuple[Path, str, Any | None]],
    cache_root: Path | None,
    allow_spills: bool,
    extra_audit: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Unified lock-free CAS compilation, static hygiene audit, and atomic publish pipeline."""
    t0 = time.monotonic()
    root = Path(cache_root).resolve() if cache_root is not None else default_cas_root()
    digest = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    sym_name = f"{prefix}_{re.sub(r'[^a-zA-Z0-9_]', '_', name)}_{digest}"

    if sym_name in mem_cache:
        return mem_cache[sym_name], {"cache_hit": "memory", "digest": digest, "arch": target_arch, "elapsed_s": 0.0}

    entry_dir = root / abi / digest
    entry_dir.mkdir(parents=True, exist_ok=True)
    final_so = entry_dir / f"{sym_name}.so"
    meta_path = entry_dir / "audit.json"

    if final_so.is_file():
        audit = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        loaded = load_fn(sym_name, final_so)
        mem_cache[sym_name] = loaded
        return loaded, {
            "cache_hit": "cas_disk",
            "digest": digest,
            "arch": target_arch,
            "so_path": str(final_so),
            "audit": audit,
            "elapsed_s": round(time.monotonic() - t0, 4),
        }

    stage = Path("/tmp/opencompiler-jit-stage") / f"{sym_name}_{os.getpid()}_{threading.get_ident()}"
    stage.mkdir(parents=True, exist_ok=True)
    try:
        built_so, log_text, preloaded = build_fn(sym_name, stage)
        ptxas_rep = audit_ptxas_log(log_text, expected_arch=target_arch, allow_spills=allow_spills)
        sym_rep = audit_shared_object_symbols(built_so)
        sass_rep = audit_sass_mix(built_so)
        audit = {
            "ptxas": ptxas_rep,
            "symbols": sym_rep,
            "sass_mix": sass_rep,
            "arch": target_arch,
            "digest": digest,
            **(extra_audit or {}),
        }
        if not ptxas_rep["ok"]:
            raise RuntimeError(f"ptxas 0-spill/arch audit failed: {ptxas_rep['violations']}")
        if not sym_rep["ok"]:
            raise RuntimeError(f"STB_GNU_UNIQUE symbol isolation failed: {sym_rep['gnu_unique_symbols']}")

        tid = f"{os.getpid()}.{threading.get_ident()}"
        tmp_so = entry_dir / f".{sym_name}.{tid}.so.tmp"
        shutil.copy2(built_so, tmp_so)
        os.replace(tmp_so, final_so)
        tmp_meta = entry_dir / f".audit.{tid}.tmp"
        tmp_meta.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        os.replace(tmp_meta, meta_path)

        loaded = preloaded if preloaded is not None else load_fn(sym_name, final_so)
        mem_cache[sym_name] = loaded
        return loaded, {
            "cache_hit": "miss_compiled",
            "digest": digest,
            "arch": target_arch,
            "so_path": str(final_so),
            "audit": audit,
            "elapsed_s": round(time.monotonic() - t0, 4),
        }
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def compile_cuda_cas(
    name: str,
    cuda_src: str,
    cpp_decl: str = "",
    *,
    functions: Sequence[str] | None = None,
    arch: str | None = None,
    extra_cuda_cflags: Sequence[str] = (),
    extra_cflags: Sequence[str] = (),
    cache_root: Path | None = None,
    allow_spills: bool = False,
) -> tuple[ModuleType, dict[str, Any]]:
    """Compile or fetch a PyTorch CUDA C++ extension via lock-free shared CAS."""
    target_arch = resolve_cuda_arch(arch)
    abi = _abi_key(target_arch)

    def _build(mod_name: str, stage: Path) -> tuple[Path, str, ModuleType]:
        from torch.utils.cpp_extension import load_inline

        nvcc_flags = [
            "-O3",
            "--use_fast_math",
            "--threads=4",
            f"-gencode=arch=compute_{target_arch[3:]},code={target_arch}",
            "-Xptxas=-v",
            "-Xcompiler=-fPIC,-fno-gnu-unique",
            *extra_cuda_cflags,
        ]
        c_flags = ["-O3", "-fPIC", "-fno-gnu-unique", *extra_cflags]
        os.environ.setdefault("MAX_JOBS", "4")
        log_file = stage / "ptxas_build.log"
        with _STDERR_LOCK:
            old_fd_err = os.dup(2)
            with log_file.open("w+b") as lf:
                os.dup2(lf.fileno(), 2)
                try:
                    mod = load_inline(
                        name=mod_name,
                        cpp_sources=cpp_decl,
                        cuda_sources=cuda_src,
                        functions=list(functions) if functions is not None else None,
                        extra_cuda_cflags=nvcc_flags,
                        extra_cflags=c_flags,
                        build_directory=str(stage),
                        verbose=True,
                    )
                finally:
                    os.dup2(old_fd_err, 2)
                    os.close(old_fd_err)
        built_so = Path(getattr(mod, "__file__", "") or (stage / f"{mod_name}.so"))
        return built_so, log_file.read_text(encoding="utf-8", errors="replace"), mod

    return _compile_with_cas(
        prefix="oc_cas",
        name=name,
        abi=abi,
        target_arch=target_arch,
        key_payload={
            "name": name,
            "abi": abi,
            "arch": target_arch,
            "cuda_src": cuda_src,
            "cpp_decl": cpp_decl,
            "functions": list(functions or []),
            "extra_cuda_cflags": list(extra_cuda_cflags),
            "extra_cflags": list(extra_cflags),
        },
        mem_cache=sys.modules,
        load_fn=_load_so_module,
        build_fn=_build,
        cache_root=cache_root,
        allow_spills=allow_spills,
    )


def compile_cuda_raw_cas(
    name: str,
    cuda_src: str,
    *,
    arch: str | None = None,
    extra_cuda_cflags: Sequence[str] = (),
    cache_root: Path | None = None,
    allow_spills: bool = False,
) -> tuple[ctypes.CDLL, dict[str, Any]]:
    """Ultra-fast (~3-4s cold vs ~45s load_inline) pure C-ABI `nvcc -shared` compiler backed by CAS."""
    target_arch = resolve_cuda_arch(arch)
    abi = f"cabi-{target_arch}"

    def _build(lib_name: str, stage: Path) -> tuple[Path, str, None]:
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        if not Path(nvcc).is_file():
            raise FileNotFoundError(f"nvcc not found at {nvcc}")
        cu_path = stage / f"{lib_name}.cu"
        built_so = stage / f"{lib_name}.so"
        cu_path.write_text(cuda_src, encoding="utf-8")
        cmd = [
            nvcc,
            "-O3",
            "--use_fast_math",
            "--threads=4",
            "-shared",
            f"-gencode=arch=compute_{target_arch[3:]},code={target_arch}",
            "-Xptxas=-v",
            "-Xcompiler=-fPIC,-fno-gnu-unique",
            *extra_cuda_cflags,
            str(cu_path),
            "-o",
            str(built_so),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        log_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0 or not built_so.is_file():
            raise RuntimeError(f"nvcc C-ABI compile failed (rc={proc.returncode}):\n{log_text[-2000:]}")
        return built_so, log_text, None

    return _compile_with_cas(
        prefix="oc_cabi",
        name=name,
        abi=abi,
        target_arch=target_arch,
        key_payload={
            "kind": "cabi_v1",
            "name": name,
            "arch": target_arch,
            "cuda_src": cuda_src,
            "extra_cuda_cflags": list(extra_cuda_cflags),
        },
        mem_cache=_RAW_CDLL_CACHE,
        load_fn=lambda _n, p: ctypes.CDLL(str(p)),
        build_fn=_build,
        cache_root=cache_root,
        allow_spills=allow_spills,
        extra_audit={"cabi": True},
    )
