"""Official AgentX multi-turn Weka-trace HTTP SSE benchmark (Stock vs Production Champion).

Replays official SemiAnalysis InferenceX AgentX traces (`block_size=64`, `hash_ids` prefix chains)
against standard production `python3 -m sglang.launch_server` over HTTP streaming SSE (`/generate`),
comparing untouched Stock SGLang vs OpenCompiler's zero-patch `OPENCOMPILER_CHAMPION_DIR` deployment.

Reports exact AgentX/AIPerf-equivalent metrics per concurrency C:
- TTFT (p50 / p90 / avg, ms)
- ITL / TPOT (p50 / p90 / avg, ms)
- Per-User Output TPS (p50)
- Server Output Token Throughput (tok/s/GPU)
- Actual Radix Prefix Cache Hit % (`cached_tokens / prompt_tokens`)
- Completed turns & Error Rate %
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ..engine.artifacts import atomic_json


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _block_tokens(trace_id: str, block_id: int, block_size: int, vocab_lo: int = 1000, vocab_hi: int = 50000) -> list[int]:
    """Deterministically map (trace_id, block_hash_id) -> unique `block_size` token IDs.

    Preserves bit-exact multi-turn prefix sharing across turns that share leading `hash_ids`
    while guaranteeing zero accidental cross-trace collisions (identical to weka_trace semantics).
    """
    span = vocab_hi - vocab_lo
    seed = hashlib.blake2b(f"{trace_id}:{block_id}".encode("utf-8"), digest_size=16).digest()
    a = int.from_bytes(seed[:8], "little")
    b = int.from_bytes(seed[8:], "little") | 1
    return [vocab_lo + ((a + i * b) % span) for i in range(block_size)]


def load_agentx_lanes(
    trace_dir: Path,
    *,
    max_input_tokens: int = 49152,
    max_output_tokens: int = 256,
) -> list[dict[str, Any]]:
    """Load multi-turn AgentX sessions preserving per-session prefix chains."""
    lanes: list[dict[str, Any]] = []
    for f in sorted(trace_dir.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        tid = str(d.get("id") or f.stem)
        bsz = int(d.get("block_size") or 64)
        turns: list[dict[str, Any]] = []
        for r in d.get("requests") or []:
            ni = int(r.get("in") or 0)
            no = int(r.get("out") or 0)
            hids = r.get("hash_ids") or []
            if ni < 64 or ni > max_input_tokens or no < 4 or not hids:
                continue
            turns.append(
                {
                    "in_tokens": ni,
                    "out_tokens": max(8, min(max_output_tokens, no)),
                    "hash_ids": [int(h) for h in hids],
                }
            )
            if len(turns) >= 16:
                break
        if len(turns) >= 2:
            lanes.append({"trace_id": tid, "block_size": bsz, "turns": turns})
    if not lanes:
        raise RuntimeError(f"No valid multi-turn AgentX traces found in {trace_dir}")
    return lanes


def _materialize_input_ids(trace_id: str, block_size: int, turn: dict[str, Any], lane_tag: str) -> list[int]:
    ids: list[int] = []
    # Tag per concurrent lane instance so distinct lanes never cross-hit, while turns inside
    # the SAME lane share exact prefix blocks (true multi-turn agentic session cache behavior!)
    scope = f"{lane_tag}:{trace_id}"
    for h in turn["hash_ids"]:
        ids.extend(_block_tokens(scope, h, block_size))
    target = int(turn["in_tokens"])
    if len(ids) > target:
        ids = ids[:target]
    elif len(ids) < target:
        ids.extend(_block_tokens(scope, -1, target - len(ids)))
    return ids


async def _run_concurrency_level(
    base_url: str,
    lanes: list[dict[str, Any]],
    *,
    concurrency: int,
    duration_s: float,
) -> dict[str, Any]:
    import aiohttp

    # Clear RadixAttention prefix cache before each concurrency level for 100% fair A/B start
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as sess:
        async with sess.post(f"{base_url}/flush_cache") as resp:
            await resp.text()

        # Brief 1-request warmup
        warm_ids = _materialize_input_ids(lanes[0]["trace_id"], lanes[0]["block_size"], lanes[0]["turns"][0], "warm")
        async with sess.post(
            f"{base_url}/generate",
            json={"input_ids": warm_ids[:1024], "sampling_params": {"temperature": 0.0, "max_new_tokens": 8, "ignore_eos": True}, "stream": False},
        ) as resp:
            await resp.text()
        async with sess.post(f"{base_url}/flush_cache") as resp:
            await resp.text()

        ttft_ms_list: list[float] = []
        itl_ms_list: list[float] = []
        per_user_tps_list: list[float] = []
        total_prompt_tokens = 0
        total_cached_tokens = 0
        total_output_tokens = 0
        completed_reqs = 0
        errors = 0

        t_sweep_start = time.perf_counter()
        stop_at = t_sweep_start + duration_s

        async def _lane_worker(lane_idx: int) -> None:
            nonlocal total_prompt_tokens, total_cached_tokens, total_output_tokens, completed_reqs, errors
            lane = lanes[lane_idx % len(lanes)]
            tid = lane["trace_id"]
            bsz = lane["block_size"]
            turns = lane["turns"]
            session_cycle = 0
            turn_i = 0
            while time.perf_counter() < stop_at:
                turn = turns[turn_i]
                lane_tag = f"c{concurrency}-l{lane_idx}-s{session_cycle}"
                inp_ids = _materialize_input_ids(tid, bsz, turn, lane_tag)
                max_new = int(turn["out_tokens"])
                payload = {
                    "input_ids": inp_ids,
                    "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new, "ignore_eos": True},
                    "stream": True,
                }
                t_req0 = time.perf_counter()
                t_first: float | None = None
                t_prev: float | None = None
                prev_comp = 0
                last_meta: dict[str, Any] = {}
                req_itls: list[float] = []
                try:
                    async with sess.post(f"{base_url}/generate", json=payload) as resp:
                        if resp.status != 200:
                            errors += 1
                            await resp.text()
                            continue
                        async for raw_line in resp.content:
                            line = raw_line.decode("utf-8", errors="ignore").strip()
                            if not line.startswith("data:"):
                                continue
                            body = line[5:].strip()
                            if not body or body == "[DONE]":
                                continue
                            ev = json.loads(body)
                            meta = ev.get("meta_info") or {}
                            comp = int(meta.get("completion_tokens") or 0)
                            now = time.perf_counter()
                            if comp > prev_comp:
                                if t_first is None:
                                    t_first = now
                                    ttft_ms_list.append((t_first - t_req0) * 1000.0)
                                    t_prev = now
                                else:
                                    dt_ms = (now - (t_prev or now)) * 1000.0
                                    delta_toks = comp - prev_comp
                                    per_tok = dt_ms / max(1, delta_toks)
                                    for _ in range(delta_toks):
                                        req_itls.append(per_tok)
                                    t_prev = now
                                prev_comp = comp
                            if meta:
                                last_meta = meta
                    if prev_comp > 0 and t_first is not None:
                        completed_reqs += 1
                        total_output_tokens += prev_comp
                        p_toks = int(last_meta.get("prompt_tokens") or len(inp_ids))
                        c_toks = int(last_meta.get("cached_tokens") or 0)
                        total_prompt_tokens += p_toks
                        total_cached_tokens += c_toks
                        if req_itls:
                            itl_ms_list.extend(req_itls)
                            dec_s = max(1e-6, (t_prev or t_first) - t_first)
                            per_user_tps_list.append(max(1, prev_comp - 1) / dec_s)
                    else:
                        errors += 1
                except Exception:
                    errors += 1
                turn_i += 1
                if turn_i >= len(turns):
                    turn_i = 0
                    session_cycle += 1

        await asyncio.gather(*[_lane_worker(i) for i in range(concurrency)])
        elapsed_s = max(1e-6, time.perf_counter() - t_sweep_start)

    err_rate = (errors / max(1, completed_reqs + errors)) * 100.0
    cache_hit_pct = (total_cached_tokens / max(1, total_prompt_tokens)) * 100.0
    return {
        "concurrency": concurrency,
        "duration_s": round(elapsed_s, 2),
        "completed_requests": completed_reqs,
        "errors": errors,
        "error_rate_pct": round(err_rate, 3),
        "total_prompt_tokens": total_prompt_tokens,
        "total_cached_tokens": total_cached_tokens,
        "prefix_cache_hit_pct": round(cache_hit_pct, 2),
        "total_output_tokens": total_output_tokens,
        "output_token_throughput_tps": round(total_output_tokens / elapsed_s, 2),
        "ttft_ms": {
            "p50": round(_pct(ttft_ms_list, 50), 2),
            "p90": round(_pct(ttft_ms_list, 90), 2),
            "avg": round(statistics.mean(ttft_ms_list), 2) if ttft_ms_list else 0.0,
        },
        "itl_ms": {
            "p50": round(_pct(itl_ms_list, 50), 3),
            "p90": round(_pct(itl_ms_list, 90), 3),
            "avg": round(statistics.mean(itl_ms_list), 3) if itl_ms_list else 0.0,
        },
        "per_user_tps_p50": round(_pct(per_user_tps_list, 50), 2),
    }


def _launch_server_and_sweep(
    *,
    label: str,
    model_path: str,
    lanes: list[dict[str, Any]],
    concurrencies: list[int],
    duration_s: float,
    port: int,
    mem_fraction: float,
    champion_dir: Path | None,
    cache_dir: Path,
) -> dict[str, Any]:
    env = dict(os.environ)
    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(k, None)
    env["OPENCOMPILER_CACHE_DIR"] = str(cache_dir)
    env["OPENCOMPILER_CAS_DIR"] = str(cache_dir / "cas")
    for env_k, sub in (
        ("TRITON_CACHE_DIR", "triton"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("SGLANG_CACHE_DIR", "sglang"),
        ("DG_JIT_CACHE_DIR", "deepgemm"),
    ):
        (cache_dir / sub).mkdir(parents=True, exist_ok=True)
        env[env_k] = str(cache_dir / sub)

    if champion_dir is not None:
        env["SGLANG_PLUGINS"] = "opencompiler"
        env["OPENCOMPILER_CHAMPION_DIR"] = str(champion_dir.resolve())
    else:
        env.pop("SGLANG_PLUGINS", None)
        env.pop("OPENCOMPILER_CHAMPION_DIR", None)

    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--tp",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--trust-remote-code",
        "--mem-fraction-static",
        str(mem_fraction),
        "--disable-prefill-cuda-graph",
        "--log-level",
        "warning",
    ]
    print(f"\n================ [{label}] Launching production sglang.launch_server ================", flush=True)
    log_path = Path(f"/tmp/agentx_server_{label.lower()}.log")
    t_boot = time.monotonic()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    base_url = f"http://127.0.0.1:{port}"
    try:
        # Wait for /health == 200
        import urllib.request

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + 360.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                tail = log_path.read_text(errors="replace")[-2000:]
                raise RuntimeError(f"[{label}] sglang.launch_server exited rc={proc.returncode}:\n{tail}")
            try:
                with opener.open(f"{base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                pass
            time.sleep(2.0)
        else:
            raise TimeoutError(f"[{label}] Timed out waiting for sglang.launch_server /health")

        boot_s = round(time.monotonic() - t_boot, 2)
        log_txt = log_path.read_text(errors="replace")
        champ_confirmed = "[opencompiler] Production champion loaded" in log_txt
        print(f"[{label}] Server READY in {boot_s}s (production_champion_hook_confirmed={champ_confirmed})", flush=True)
        if champion_dir is not None and not champ_confirmed:
            raise RuntimeError(f"[{label}] Expected OPENCOMPILER_CHAMPION_DIR load log, not found!\n{log_txt[-1500:]}")

        rows = []
        for c in concurrencies:
            print(f"[{label}] Running AgentX multi-turn sweep C={c} ({duration_s:.0f}s)...", flush=True)
            row = asyncio.run(_run_concurrency_level(base_url, lanes, concurrency=c, duration_s=duration_s))
            rows.append(row)
            print(
                f"  [{label} C={c:2d}] reqs={row['completed_requests']:3d} err={row['error_rate_pct']}% "
                f"out_tps={row['output_token_throughput_tps']:7.1f} per_user_tps={row['per_user_tps_p50']:6.1f} "
                f"TTFT(p50/p90)={row['ttft_ms']['p50']:6.1f}/{row['ttft_ms']['p90']:6.1f}ms "
                f"ITL(p50/p90)={row['itl_ms']['p50']:5.2f}/{row['itl_ms']['p90']:5.2f}ms "
                f"cache={row['prefix_cache_hit_pct']:4.1f}%",
                flush=True,
            )
        return {"label": label, "boot_s": boot_s, "champion_loaded": champ_confirmed, "rows": rows}
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(3.0)


def main() -> int:
    p = argparse.ArgumentParser(description="Official AgentX multi-turn HTTP SSE A/B benchmark")
    p.add_argument("--model-path", required=True)
    p.add_argument("--champion-dir", type=Path, required=True)
    p.add_argument("--trace-dir", type=Path, default=Path("/gpfs/shared_data/maas/agentx-kit/agentx-sweep-traces"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=Path("/gpfs/users/jixinpeng/opencompiler/cache"))
    p.add_argument("--concurrencies", default="1,8,16,32")
    p.add_argument("--duration-s", type=float, default=60.0)
    p.add_argument("--max-input-tokens", type=int, default=49152)
    p.add_argument("--max-output-tokens", type=int, default=256)
    p.add_argument("--mem-fraction", type=float, default=0.78)
    p.add_argument("--port", type=int, default=30000)
    a = p.parse_args()

    concurrencies = [int(x.strip()) for x in a.concurrencies.split(",") if x.strip()]
    lanes = load_agentx_lanes(a.trace_dir, max_input_tokens=a.max_input_tokens, max_output_tokens=a.max_output_tokens)
    print(f"Loaded {len(lanes)} official AgentX multi-turn lanes from {a.trace_dir}", flush=True)

    stock = _launch_server_and_sweep(
        label="STOCK_SGLANG",
        model_path=a.model_path,
        lanes=lanes,
        concurrencies=concurrencies,
        duration_s=a.duration_s,
        port=a.port,
        mem_fraction=a.mem_fraction,
        champion_dir=None,
        cache_dir=a.cache_dir,
    )
    champ = _launch_server_and_sweep(
        label=f"CHAMPION_{a.champion_dir.name}",
        model_path=a.model_path,
        lanes=lanes,
        concurrencies=concurrencies,
        duration_s=a.duration_s,
        port=a.port,
        mem_fraction=a.mem_fraction,
        champion_dir=a.champion_dir,
        cache_dir=a.cache_dir,
    )

    comparison = []
    for sr, cr in zip(stock["rows"], champ["rows"]):
        comparison.append(
            {
                "concurrency": sr["concurrency"],
                "stock_out_tps": sr["output_token_throughput_tps"],
                "champ_out_tps": cr["output_token_throughput_tps"],
                "out_tps_speedup": round(cr["output_token_throughput_tps"] / max(1e-9, sr["output_token_throughput_tps"]), 4),
                "stock_per_user_tps_p50": sr["per_user_tps_p50"],
                "champ_per_user_tps_p50": cr["per_user_tps_p50"],
                "per_user_tps_speedup": round(cr["per_user_tps_p50"] / max(1e-9, sr["per_user_tps_p50"]), 4),
                "stock_ttft_p50_ms": sr["ttft_ms"]["p50"],
                "champ_ttft_p50_ms": cr["ttft_ms"]["p50"],
                "ttft_p50_speedup": round(sr["ttft_ms"]["p50"] / max(1e-9, cr["ttft_ms"]["p50"]), 4),
                "stock_ttft_p90_ms": sr["ttft_ms"]["p90"],
                "champ_ttft_p90_ms": cr["ttft_ms"]["p90"],
                "stock_itl_p50_ms": sr["itl_ms"]["p50"],
                "champ_itl_p50_ms": cr["itl_ms"]["p50"],
                "itl_p50_speedup": round(sr["itl_ms"]["p50"] / max(1e-9, cr["itl_ms"]["p50"]), 4),
                "stock_cache_hit_pct": sr["prefix_cache_hit_pct"],
                "champ_cache_hit_pct": cr["prefix_cache_hit_pct"],
                "stock_error_rate_pct": sr["error_rate_pct"],
                "champ_error_rate_pct": cr["error_rate_pct"],
            }
        )

    report = {
        "benchmark": "Official AgentX Multi-Turn Weka-Trace HTTP SSE Sweep (sglang.launch_server)",
        "trace_dir": str(a.trace_dir),
        "lanes_loaded": len(lanes),
        "duration_s_per_concurrency": a.duration_s,
        "max_input_tokens": a.max_input_tokens,
        "max_output_tokens": a.max_output_tokens,
        "champion_dir": str(a.champion_dir),
        "stock": stock,
        "champion": champ,
        "comparison": comparison,
    }
    atomic_json(a.out, report)
    print("\n================ AGENTX A/B SUMMARY ================", flush=True)
    for r in comparison:
        print(
            f"  C={r['concurrency']:2d}: out_tps {r['stock_out_tps']:7.1f} -> {r['champ_out_tps']:7.1f} ({r['out_tps_speedup']:.3f}x) | "
            f"per_user {r['stock_per_user_tps_p50']:5.1f} -> {r['champ_per_user_tps_p50']:5.1f} ({r['per_user_tps_speedup']:.3f}x) | "
            f"TTFT_p50 {r['stock_ttft_p50_ms']:6.1f} -> {r['champ_ttft_p50_ms']:6.1f}ms ({r['ttft_p50_speedup']:.3f}x) | "
            f"ITL_p50 {r['stock_itl_p50_ms']:5.2f} -> {r['champ_itl_p50_ms']:5.2f}ms ({r['itl_p50_speedup']:.3f}x) | "
            f"err={r['champ_error_rate_pct']}%",
            flush=True,
        )
    print(f"Saved AgentX A/B receipt -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
