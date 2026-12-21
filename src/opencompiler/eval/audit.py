"""Model-agnostic held-out blind audit CLI (`python3 -m opencompiler.eval.audit`).

Evaluates untouched Stock SGLang Baseline vs an archived OpenCompiler Champion bundle on
completely unseen variable-length prompts across:
1. Variable-length continuous-batching E2E serving (wall-clock Output TPS + GPU Prefill/Decode split)
2. Multi-Concurrency x Multi-Context-Length matrix (Prefill ms + pure Decode ms + E2E Output TPS)
3. Unseen variable-length numerical & KV-cache fidelity (cold + cached + 8-step greedy decode)
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from ..engine.artifacts import atomic_json
from ..engine.sglang_backend import SGLangEngineBackend
from ..engine.verifier import verify_kv_preservation, verify_multistep_decode


def _extract_phase_ms(buckets: dict[str, Any], prefix: str) -> tuple[float, int]:
    total_ms = 0.0
    calls = 0
    for k, v in (buckets or {}).items():
        if str(k).startswith(prefix):
            total_ms += float(v.get("total_s", 0.0)) * 1000.0
            calls += int(v.get("n", 0))
    return total_ms, calls


def _geo(vals: list[float]) -> float:
    valid = [v for v in vals if v > 0]
    return round(math.exp(sum(math.log(v) for v in valid) / len(valid)), 4) if valid else 0.0


def _eval_suite(
    backend: SGLangEngineBackend,
    prompts: list[str],
    label: str,
    *,
    matrix_cases: list[tuple[int, int]],
    e2e_max_new: int = 128,
) -> dict[str, Any]:
    print(f"\n================ [{label}] START ================", flush=True)
    backend.run_workload_sample(prompts[: min(4, len(prompts))], max_new_tokens=4, collect_logits=False)
    backend.run_workload_sample(prompts[: min(4, len(prompts))], max_new_tokens=4, collect_logits=False)

    # Warmup on full variable-length batch once (4 tokens) so lazy Triton/FlashInfer JIT
    # for large prefill shapes never leaks into timed E2E rep 1!
    backend.flush_cache()
    backend.engine.generate(prompts, {"temperature": 0.0, "max_new_tokens": 4, "ignore_eos": True})

    # 1. Variable-length continuous-batching E2E serving (cold KV)
    e2e_runs = []
    for rep in range(2):
        backend.flush_cache()
        backend.reset_timing()
        t0 = time.perf_counter()
        outs = backend.engine.generate(prompts, {"temperature": 0.0, "max_new_tokens": e2e_max_new, "ignore_eos": True})
        wall_s = time.perf_counter() - t0
        snap = backend.timing_snapshot()
        buckets = (snap.get("timing") or {}).get("buckets") or {}
        ext_ms, ext_calls = _extract_phase_ms(buckets, "extend/")
        dec_ms, dec_calls = _extract_phase_ms(buckets, "decode/")
        prompt_toks = sum(int((o.get("meta_info") or {}).get("prompt_tokens", 0)) for o in outs)
        comp_toks = sum(int((o.get("meta_info") or {}).get("completion_tokens", 0)) for o in outs)
        e2e_runs.append(
            {
                "rep": rep + 1,
                "wall_s": round(wall_s, 4),
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "output_tps": round(comp_toks / max(1e-9, wall_s), 2),
                "gpu_extend_total_ms": round(ext_ms, 2),
                "gpu_extend_calls": ext_calls,
                "gpu_decode_total_ms": round(dec_ms, 2),
                "gpu_decode_calls": dec_calls,
            }
        )
        print(f"  [{label}] E2E rep {rep+1}: wall={wall_s:.3f}s out_tps={e2e_runs[-1]['output_tps']:.1f} ext={ext_ms:.1f}ms dec={dec_ms:.1f}ms", flush=True)

    # 2. Multi-BS x Multi-L matrix
    seed = prompts[-1]
    matrix_rows = []
    for bs, ctx_len in matrix_cases:
        target_chars = max(256, ctx_len * 4)
        base_p = (seed * ((target_chars // max(1, len(seed))) + 2))[:target_chars]
        batch_p = [f"[audit-{bs}-{ctx_len}-{i}] " + base_p for i in range(bs)]
        backend.run_workload_sample(batch_p, max_new_tokens=4, collect_logits=False)
        pf_ms_l, dec_ms_l, tps_l = [], [], []
        for _ in range(2):
            backend.flush_cache()
            backend.reset_timing()
            t0 = time.perf_counter()
            outs_m = backend.engine.generate(batch_p, {"temperature": 0.0, "max_new_tokens": 64, "ignore_eos": True})
            w_s = time.perf_counter() - t0
            snap_m = backend.timing_snapshot()
            bm = (snap_m.get("timing") or {}).get("buckets") or {}
            rm = (snap_m.get("replay_timing") or {}).get("buckets") or {}
            ext_m, _ = _extract_phase_ms(bm, "extend/")
            dec_step = None
            for k, v in rm.items():
                if str(k).startswith(f"decode_graph/{bs}/"):
                    dec_step = float(v.get("trimmed_mean_ms") or v.get("median_ms"))
                    break
            if dec_step is None:
                d_tot, d_n = _extract_phase_ms(bm, "decode/")
                dec_step = d_tot / max(1, d_n)
            comp_m = sum(int((o.get("meta_info") or {}).get("completion_tokens", 0)) for o in outs_m)
            pf_ms_l.append(ext_m)
            dec_ms_l.append(dec_step)
            tps_l.append(comp_m / max(1e-9, w_s))
        row = {
            "batch_size": bs,
            "context_len": ctx_len,
            "prefill_gpu_ms": round(statistics.median(pf_ms_l), 2),
            "decode_step_ms": round(statistics.median(dec_ms_l), 4),
            "e2e_output_tps": round(statistics.median(tps_l), 2),
        }
        matrix_rows.append(row)
        print(f"  [{label}] B={bs:2d} L={ctx_len:5d}: pf={row['prefill_gpu_ms']:7.1f}ms dec={row['decode_step_ms']:6.3f}ms tps={row['e2e_output_tps']:7.1f}", flush=True)

    # 3. Unseen fidelity probes (up to 16 prompts)
    probe = prompts[: min(16, len(prompts))]
    backend.flush_cache()
    cold = backend.run_workload_sample(probe, max_new_tokens=1, collect_logits=True)
    cached = backend.run_workload_sample(probe, max_new_tokens=1, collect_logits=True)
    dec8 = backend.collect_multistep_decode_probe(probe, steps=8)
    return {
        "e2e_runs": e2e_runs,
        "matrix": matrix_rows,
        "probes": {"cold": cold.get("logits", []), "cached": cached.get("logits", []), "decode8": dec8},
    }


def run_heldout_audit(
    *,
    model_path: str,
    champion_dir: Path,
    prompts_json: Path,
    out_path: Path,
    tp_size: int = 1,
    mem_fraction: float = 0.78,
    e2e_max_new: int = 128,
) -> dict[str, Any]:
    prompts = json.loads(prompts_json.read_text(encoding="utf-8"))
    matrix_cases = [(1, 1024), (1, 4096), (8, 1024), (8, 4096), (16, 4096), (32, 4096), (64, 4096)]
    backend = SGLangEngineBackend(
        model_path=model_path, tier="slow", tp_size=tp_size, mem_fraction_static=mem_fraction
    )
    try:
        base = _eval_suite(backend, prompts, "STOCK_BASELINE", matrix_cases=matrix_cases, e2e_max_new=e2e_max_new)
        backend.direct_swap(champion_dir.resolve())
        cand = _eval_suite(backend, prompts, f"CHAMPION_{champion_dir.name}", matrix_cases=matrix_cases, e2e_max_new=e2e_max_new)
    finally:
        try:
            backend.restore_baseline()
        except Exception:
            pass

    kv = verify_kv_preservation(
        base["probes"]["cold"], cand["probes"]["cold"],
        base["probes"]["cached"], cand["probes"]["cached"],
        min_cosine=0.93, max_abs_diff=4.5, max_js_div=0.10, min_top1_agreement=0.875,
    )
    dec8 = verify_multistep_decode(base["probes"]["decode8"], cand["probes"]["decode8"])
    b_tps = statistics.median([r["output_tps"] for r in base["e2e_runs"]])
    c_tps = statistics.median([r["output_tps"] for r in cand["e2e_runs"]])
    b_ext = statistics.median([r["gpu_extend_total_ms"] for r in base["e2e_runs"]])
    c_ext = statistics.median([r["gpu_extend_total_ms"] for r in cand["e2e_runs"]])
    b_dec = statistics.median([r["gpu_decode_total_ms"] for r in base["e2e_runs"]])
    c_dec = statistics.median([r["gpu_decode_total_ms"] for r in cand["e2e_runs"]])

    cmp_rows = [
        {
            "batch_size": br["batch_size"],
            "context_len": br["context_len"],
            "base_prefill_ms": br["prefill_gpu_ms"],
            "cand_prefill_ms": cr["prefill_gpu_ms"],
            "prefill_speedup": round(br["prefill_gpu_ms"] / max(1e-9, cr["prefill_gpu_ms"]), 4) if cr["prefill_gpu_ms"] > 0 else None,
            "base_decode_ms": br["decode_step_ms"],
            "cand_decode_ms": cr["decode_step_ms"],
            "decode_speedup": round(br["decode_step_ms"] / max(1e-9, cr["decode_step_ms"]), 4),
            "base_e2e_tps": br["e2e_output_tps"],
            "cand_e2e_tps": cr["e2e_output_tps"],
            "e2e_tps_speedup": round(cr["e2e_output_tps"] / max(1e-9, br["e2e_output_tps"]), 4),
        }
        for br, cr in zip(base["matrix"], cand["matrix"])
    ]
    report = {
        "model_path": model_path,
        "champion_dir": str(champion_dir),
        "prompts_count": len(prompts),
        "e2e_variable_length": {
            "baseline_runs": base["e2e_runs"],
            "champion_runs": cand["e2e_runs"],
            "e2e_output_tps_speedup": round(c_tps / max(1e-9, b_tps), 4),
            "gpu_prefill_speedup": round(b_ext / max(1e-9, c_ext), 4) if c_ext > 0 else None,
            "gpu_decode_speedup": round(b_dec / max(1e-9, c_dec), 4) if c_dec > 0 else None,
        },
        "matrix_comparison": cmp_rows,
        "matrix_geomeans": {
            "prefill_speedup": _geo([r["prefill_speedup"] for r in cmp_rows if r["prefill_speedup"]]),
            "decode_speedup": _geo([r["decode_speedup"] for r in cmp_rows]),
            "e2e_tps_speedup": _geo([r["e2e_tps_speedup"] for r in cmp_rows]),
        },
        "unseen_fidelity": {"kv_preservation": kv, "multistep_decode8": dec8},
    }
    atomic_json(out_path, report)
    return report


def main() -> int:
    p = argparse.ArgumentParser(description="OpenCompiler held-out variable-length E2E blind audit")
    p.add_argument("--model-path", required=True)
    p.add_argument("--champion-dir", type=Path, required=True)
    p.add_argument("--prompts-json", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tp-size", type=int, default=1)
    p.add_argument("--mem-fraction", type=float, default=0.78)
    p.add_argument("--e2e-max-new", type=int, default=128)
    a = p.parse_args()
    rep = run_heldout_audit(
        model_path=a.model_path,
        champion_dir=a.champion_dir,
        prompts_json=a.prompts_json,
        out_path=a.out,
        tp_size=a.tp_size,
        mem_fraction=a.mem_fraction,
        e2e_max_new=a.e2e_max_new,
    )
    print(json.dumps(rep["matrix_geomeans"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
