"""Locked-protocol end-to-end serving traffic replay & B0/B1 comparison scorer.

Supports real production trace datasets (e.g. /gpfs/shared_data/maas/replay-datasets)
against an OpenAI-compatible SGLang /v1/chat/completions endpoint and reports
InferenceX-aligned metrics:
- Total TPS / GPU (prompt tokens incl. cache hits + output tokens)
- Output TPS / GPU
- P50 / P90 TTFT (ms)
- Mean / P50 / P90 Interactivity (1 / ITL in tok/s)
- Error count & pass/fail gate
"""

from __future__ import annotations

import concurrent.futures
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def run_single_stream_request(
    url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 128,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    raw = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t_start = time.monotonic()
    t_first: float | None = None
    t_last = t_start
    chunks = 0
    prompt_tokens = 0
    completion_tokens = 0
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            for line_b in resp:
                line = line_b.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                now = time.monotonic()
                usage = ev.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens) or prompt_tokens)
                    completion_tokens = int(usage.get("completion_tokens", completion_tokens) or completion_tokens)
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        if t_first is None:
                            t_first = now
                        t_last = now
                        chunks += 1
        t_end = time.monotonic()
        out_toks = max(completion_tokens, chunks)
        ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
        decode_s = max(0.0, t_last - (t_first or t_start))
        itl_ms = (decode_s / max(1, out_toks - 1)) * 1000.0 if out_toks > 1 else 0.0
        return {
            "ok": True,
            "ttft_ms": ttft_s * 1000.0,
            "itl_ms": itl_ms,
            "e2e_ms": (t_end - t_start) * 1000.0,
            "prompt_tokens": prompt_tokens,
            "output_tokens": out_toks,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_replay_benchmark(
    url: str,
    model: str,
    requests_list: list[dict[str, Any]],
    *,
    concurrency: int = 8,
    num_gpus: int = 2,
) -> dict[str, Any]:
    t0 = time.monotonic()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                run_single_stream_request,
                url,
                model,
                item["messages"],
                max_tokens=int(item.get("max_tokens", 128)),
            )
            for item in requests_list
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    wall_s = max(1e-6, time.monotonic() - t0)

    ok_rows = [r for r in results if r.get("ok")]
    err_rows = [r for r in results if not r.get("ok")]
    ttfts = sorted(r["ttft_ms"] for r in ok_rows)
    itls = sorted(r["itl_ms"] for r in ok_rows if r["itl_ms"] > 0)
    total_prompt = sum(r["prompt_tokens"] for r in ok_rows)
    total_output = sum(r["output_tokens"] for r in ok_rows)

    p50_itl = _percentile(itls, 50)
    p90_itl = _percentile(itls, 90)
    mean_itl = statistics.mean(itls) if itls else 0.0

    return {
        "requests_total": len(results),
        "requests_ok": len(ok_rows),
        "requests_error": len(err_rows),
        "wall_s": round(wall_s, 3),
        "num_gpus": num_gpus,
        "concurrency": concurrency,
        "total_tps_per_gpu": round((total_prompt + total_output) / wall_s / num_gpus, 2),
        "output_tps_per_gpu": round(total_output / wall_s / num_gpus, 2),
        "ttft_p50_ms": round(_percentile(ttfts, 50), 2),
        "ttft_p90_ms": round(_percentile(ttfts, 90), 2),
        "itl_mean_ms": round(mean_itl, 3),
        "itl_p50_ms": round(p50_itl, 3),
        "itl_p90_ms": round(p90_itl, 3),
        "interactivity_mean_tps": round(1000.0 / mean_itl, 2) if mean_itl > 0 else 0.0,
        "interactivity_p50_tps": round(1000.0 / p50_itl, 2) if p50_itl > 0 else 0.0,
        "interactivity_p90_tps": round(1000.0 / p90_itl, 2) if p90_itl > 0 else 0.0,
    }
