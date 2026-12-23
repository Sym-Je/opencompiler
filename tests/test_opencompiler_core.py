"""Comprehensive CPU unit & end-to-end mock tests for OpenCompiler."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from opencompiler.engine.artifacts import publish_bundle, read_bundle, static_preflight_check
from opencompiler.engine.gpu_timing import PhaseTimingCollector, compute_paired_aba_ratio
from opencompiler.engine.layer_subset import build_subset_manifest, default_fast_layer_ids, remap_weight_stream
from opencompiler.engine.patches import CandidatePatches
from opencompiler.engine.slot import CandidateSlot
from opencompiler.engine.verifier import verify_kv_preservation, verify_logits_panel
from opencompiler.engine.worker_server import EngineBackendAdapter, PersistentTierWorker
from opencompiler.harness.board import SharedBoard
from opencompiler.harness.tools import CompilerTools


class MockEngineBackend(EngineBackendAdapter):
    """Deterministic CPU mock backend for unit & end-to-end harness testing without GPUs."""

    def __init__(self, tier: str = "fast", base_ms: float = 20.0) -> None:
        self.tier = tier
        self.base_ms = base_ms
        self.active_candidate = "baseline"
        self.active_speedup = 1.0
        self.active_corrupt = False

    def info(self) -> dict[str, object]:
        return {"backend": "mock", "tier": self.tier, "active_candidate": self.active_candidate}

    def direct_swap(self, bundle_dir: Path, manifest_digest: str | None = None) -> dict[str, object]:
        src = (bundle_dir / "forward.py").read_text(encoding="utf-8")
        self.active_candidate = bundle_dir.name
        self.active_speedup = 1.0
        self.active_corrupt = "# MOCK_CORRUPT_OUTPUT" in src
        for line in src.splitlines():
            if line.startswith("# MOCK_SPEEDUP="):
                self.active_speedup = float(line.split("=", 1)[1].strip())
        return {"ok": True, "candidate_id": self.active_candidate, "elapsed_s": 0.01}

    def restore_baseline(self) -> dict[str, object]:
        self.active_candidate = "baseline"
        self.active_speedup = 1.0
        self.active_corrupt = False
        return {"ok": True, "candidate_id": "baseline", "elapsed_s": 0.01}

    def reset_timing(self) -> None:
        return None

    def timing_snapshot(self) -> dict[str, object]:
        return {"kind": "mock_gpu_timing", "active_candidate": self.active_candidate}

    def run_workload_sample(
        self, prompts: list[str], *, max_new_tokens: int = 32, collect_logits: bool = False
    ) -> dict[str, object]:
        step_ms = self.base_ms / max(0.1, self.active_speedup)
        logits = []
        if collect_logits:
            for idx, _ in enumerate(prompts):
                base = [1.0 + 0.1 * idx, 0.5, -0.2, 0.3, 0.1]
                if self.active_corrupt:
                    base = [x + (2.0 if j == 0 else -1.5) for j, x in enumerate(base)]
                logits.append(base)
        return {
            "median_step_ms": step_ms,
            "tokens_per_s": 1000.0 / step_ms * max(1, len(prompts)),
            "logits": logits,
        }

    def profile_cupti(self, prompts: list[str], *, max_new_tokens: int = 16) -> dict[str, object]:
        return {
            "kind": "cupti_top_kernels_v1",
            "scored": False,
            "kernels": [
                {"name": "fused_moe_kernel", "pct": 44.2, "total_ms": 8.84, "calls": 40},
                {"name": "flash_decode_kernel", "pct": 24.5, "total_ms": 4.90, "calls": 40},
                {"name": "rmsnorm_residual_kernel", "pct": 9.8, "total_ms": 1.96, "calls": 80},
            ],
        }


class FakeTensor:
    def __init__(self, ptr: int, shape: tuple[int, ...], dtype: str = "bf16", version: int = 0) -> None:
        self._ptr = ptr
        self.shape = shape
        self.dtype = dtype
        self._version = version

    def data_ptr(self) -> int:
        return self._ptr


class FakeModel:
    def __init__(self) -> None:
        self.w = FakeTensor(0x1000, (4, 4))
        self.calls = 0

    def named_parameters(self):
        return [("layer0.weight", self.w)]

    def forward(self, x):
        self.calls += 1
        return x * 2


class TestOpenCompilerCore(unittest.TestCase):
    def test_preflight_and_publish(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            src.mkdir()
            (src / "forward.py").write_text(
                "def build(ctx):\n"
                "    class H:\n"
                "        def forward(self, x): return ctx.baseline_forward(x)\n"
                "    return H()\n",
                encoding="utf-8",
            )
            info = publish_bundle(src, root / "pub", "cand-1")
            manifest, payload = read_bundle(Path(info["directory"]))
            self.assertEqual(manifest["id"], "cand-1")
            self.assertIn("forward.py", payload)

            # Broken syntax must be rejected at L0
            bad = static_preflight_check({"forward.py": b"def build(:\n pass\n"})
            self.assertFalse(bad["ok"])

            # CUDA graph hazard triggers warning
            warn = static_preflight_check(
                {
                    "forward.py": b"def build(ctx):\n    def forward(x): return x.item()\n    return forward\n"
                }
            )
            self.assertTrue(warn["ok"])
            self.assertTrue(warn["warnings"])

    def test_patches_and_slot_contract(self) -> None:
        target = SimpleNamespace(fn=lambda x: x + 1)
        patches = CandidatePatches()
        patches.add(target, "fn", lambda x: x + 10)
        self.assertEqual(target.fn(1), 2)
        patches.commit()
        self.assertEqual(target.fn(1), 11)
        patches.restore()
        self.assertEqual(target.fn(1), 2)

        # CandidateSlot full prepare -> commit -> restore + weight mutation detection
        model = FakeModel()
        kv_pool = SimpleNamespace(k_buffer=[FakeTensor(0x2000, (16, 16))])
        runner = SimpleNamespace(model=model, token_to_kv_pool=kv_pool)
        slot = CandidateSlot(runner, rank=0)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "cand"
            src.mkdir()
            (src / "forward.py").write_text(
                "def build(ctx):\n"
                "    class H:\n"
                "        def forward(self, x): return ctx.baseline_forward(x) + 1\n"
                "    return H()\n",
                encoding="utf-8",
            )
            pub = publish_bundle(src, root / "pub", "c-slot")
            slot.prepare(Path(pub["directory"]), expected_digest=pub["manifest_digest"])
            slot.commit("c-slot", pub["manifest_digest"])
            self.assertEqual(model.forward(5), 11)
            slot.bind_baseline()
            slot.discard_prepared()
            self.assertEqual(model.forward(5), 10)

            # Mutating weight pointer must fail memory contract
            model.w._ptr = 0x9999
            with self.assertRaises(RuntimeError):
                slot.contract.verify()

    def test_qwen4_layer_subset_remapping(self) -> None:
        cfg = {
            "model_type": "qwen4_moe",
            "text_config": {
                "num_hidden_layers": 40,
                "layer_types": ["full_attention"] * 40,
                "mlp_only_layers": [0, 39],
            },
        }
        selected = default_fast_layer_ids(40, target_count=12)
        self.assertEqual(len(selected), 12)
        self.assertEqual(selected[0], 0)
        self.assertEqual(selected[-1], 39)
        manifest = build_subset_manifest(cfg, selected)
        self.assertEqual(manifest["overrides"]["text_config"]["num_hidden_layers"], 12)
        self.assertEqual(manifest["overrides"]["text_config"]["mlp_only_layers"], [0, 11])

        weights = [
            ("model.embed_tokens.weight", "emb"),
            ("model.layers.0.mlp.weight", "l0"),
            ("model.layers.1.mlp.weight", "l1_drop"),
            ("model.layers.39.mlp.weight", "l39"),
            ("lm_head.weight", "head"),
        ]
        remapped = dict(remap_weight_stream(weights, manifest))
        self.assertIn("model.embed_tokens.weight", remapped)
        self.assertEqual(remapped["model.layers.0.mlp.weight"], "l0")
        self.assertEqual(remapped["model.layers.11.mlp.weight"], "l39")
        self.assertNotIn("model.layers.1.mlp.weight", remapped)

    def test_gpu_timing_and_kv_verifier(self) -> None:
        col = PhaseTimingCollector()
        col.record("decode", 16, 16, 0.010)
        col.record("decode", 16, 16, 0.0101)
        s = col.summary()
        self.assertEqual(s["total_events"], 2)
        self.assertLess(s["buckets"]["decode/16/16"]["cv_pct"], 1.0)

        aba = compute_paired_aba_ratio([20.0, 20.1, 19.9], [16.0, 16.05, 15.95], [20.05, 19.95, 20.0])
        self.assertTrue(aba["valid"])
        self.assertAlmostEqual(aba["speedup"], 1.25, places=2)

        ref = [[1.0, 0.5, -0.2, 0.3], [0.2, 1.4, -0.5, 0.1]]
        good = [[1.01, 0.49, -0.2, 0.3], [0.2, 1.39, -0.5, 0.1]]
        bad = [[-2.0, 0.5, 3.0, 0.3], [0.2, 1.4, -0.5, 0.1]]
        self.assertTrue(verify_logits_panel(ref, good)["passed"])
        self.assertFalse(verify_logits_panel(ref, bad)["passed"])
        # KV contamination: cold matches, cached prefix corrupted -> must reject!
        kv_bad = verify_kv_preservation(ref, good, ref, bad)
        self.assertFalse(kv_bad["passed"])
        self.assertTrue(kv_bad["cold_check"]["passed"])
        self.assertFalse(kv_bad["cached_prefix_check"]["passed"])

    def test_end_to_end_two_tier_mock_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runtime_dir = root / "runtime"
            run_dir = root / "run"
            ws1 = root / "ws1"
            ws2 = root / "ws2"

            fast_worker = PersistentTierWorker(
                runtime_dir, "fast", MockEngineBackend("fast", base_ms=10.0), ["prompt1", "prompt2"]
            )
            slow_worker = PersistentTierWorker(
                runtime_dir, "slow", MockEngineBackend("slow", base_ms=25.0), ["prompt1", "prompt2"]
            )
            try:
                cfg = {"target": "Qwen4-35B-A3B", "tiers": ["fast", "slow"]}
                t1 = CompilerTools(run_dir, runtime_dir, ws1, "neon-w1", cfg)
                t2 = CompilerTools(run_dir, runtime_dir, ws2, "neon-w2", cfg)

                # 1. Profile baseline on fast tier
                prof_sub = t1.call("profile_candidate", {"tier": "fast"})
                fast_worker.process_one_queued_job()
                prof_res = t1.call("experiment_result", {"tier": "fast", "job_id": prof_sub["job_id"]})
                self.assertTrue(prof_res["ok"])
                self.assertFalse(prof_res["result"]["scored"])

                # 2. Publish fast candidate (1.35x speedup)
                cdir = ws1 / "opt1"
                cdir.mkdir(parents=True)
                (cdir / "forward.py").write_text(
                    "# MOCK_SPEEDUP=1.35\n"
                    "def build(ctx):\n"
                    "    class H:\n"
                    "        def forward(self, *a, **kw): return ctx.baseline_forward(*a, **kw)\n"
                    "    return H()\n",
                    encoding="utf-8",
                )
                pub = t1.call("publish_candidate", {"directory": "opt1"})
                sub_fast = t1.call("submit_candidate", {"candidate_id": pub["candidate_id"], "tier": "fast"})
                fast_worker.process_one_queued_job()
                res_fast = t1.call("experiment_result", {"tier": "fast", "job_id": sub_fast["job_id"]})
                self.assertTrue(res_fast["ok"])
                self.assertAlmostEqual(res_fast["result"]["speedup"], 1.35, places=2)

                # 3. Broadcast on board & peer checkout + promote to slow tier
                t1.call("board_post", {"message": f"opt1 got 1.35x on fast!", "candidate_id": pub["candidate_id"]})
                msgs = t2.call("board_read", {"limit": 10})
                self.assertEqual(len(msgs["messages"]), 1)
                co = t2.call("checkout_candidate", {"candidate_id": pub["candidate_id"], "target_directory": "peer_opt1"})
                self.assertIn("forward.py", co["files"])

                sub_slow = t2.call("submit_candidate", {"candidate_id": pub["candidate_id"], "tier": "slow"})
                slow_worker.process_one_queued_job()
                res_slow = t2.call("experiment_result", {"tier": "slow", "job_id": sub_slow["job_id"]})
                self.assertTrue(res_slow["ok"])
                self.assertAlmostEqual(res_slow["result"]["speedup"], 1.35, places=2)

                # 4. Corrupted candidate must fail KV/numerical verification!
                bad_dir = ws1 / "bad_opt"
                bad_dir.mkdir(parents=True)
                (bad_dir / "forward.py").write_text(
                    "# MOCK_SPEEDUP=2.0\n# MOCK_CORRUPT_OUTPUT\n"
                    "def build(ctx):\n"
                    "    class H:\n"
                    "        def forward(self, *a, **kw): return ctx.baseline_forward(*a, **kw)\n"
                    "    return H()\n",
                    encoding="utf-8",
                )
                pub_bad = t1.call("publish_candidate", {"directory": "bad_opt"})
                sub_bad = t1.call("submit_candidate", {"candidate_id": pub_bad["candidate_id"], "tier": "fast"})
                fast_worker.process_one_queued_job()
                res_bad = t1.call("experiment_result", {"tier": "fast", "job_id": sub_bad["job_id"]})
                self.assertFalse(res_bad["ok"])
                self.assertIsNone(res_bad["result"]["speedup"])

                # 5. Champions reflect only valid fast & slow wins
                st = t1.call("protocol_status")
                self.assertAlmostEqual(st["champions"]["slow"]["best_speedup"], 1.35, places=2)
            finally:
                fast_worker.stop()
                slow_worker.stop()

    def test_v31_model_and_hardware_generality(self) -> None:
        import os
        from opencompiler.engine.jit_cas import default_cas_root, resolve_cuda_arch
        from opencompiler.engine.plugin import _locate_last_decoder_layer

        # 1. Generic layer subsetting works for GPT-style `num_layers` + `transformer.h.<idx>`
        gpt_cfg = {"model_type": "gpt_like", "num_layers": 24}
        sel = default_fast_layer_ids(24, target_count=6)
        manifest = build_subset_manifest(gpt_cfg, sel)
        self.assertEqual(manifest["overrides"]["num_layers"], 6)
        remapped = dict(
            remap_weight_stream(
                [("transformer.h.0.ln_1.weight", "w0"), ("transformer.h.23.ln_1.weight", "w23"), ("transformer.h.1.ln_1.weight", "drop")],
                manifest,
            )
        )
        self.assertEqual(remapped["transformer.h.0.ln_1.weight"], "w0")
        self.assertEqual(remapped["transformer.h.5.ln_1.weight"], "w23")
        self.assertNotIn("transformer.h.1.ln_1.weight", remapped)

        # 2. _locate_last_decoder_layer handles Llama, GPT, and decoder-only layouts
        gpt_model = SimpleNamespace(transformer=SimpleNamespace(h=["l0", "l1", "l_last"]))
        dec_model = SimpleNamespace(model=SimpleNamespace(decoder=SimpleNamespace(layers=["d0", "d_last"])))
        self.assertEqual(_locate_last_decoder_layer(gpt_model), "l_last")
        self.assertEqual(_locate_last_decoder_layer(dec_model), "d_last")

        # 3. resolve_cuda_arch respects explicit/env arch and never silently hardcodes sm_103a on CPU
        self.assertEqual(resolve_cuda_arch("sm_90a"), "sm_90a")
        old_env = os.environ.pop("OPENCOMPILER_CUDA_ARCH", None)
        try:
            try:
                import torch
                has_cuda = torch.cuda.is_available()
            except Exception:
                has_cuda = False
            if not has_cuda:
                with self.assertRaises(RuntimeError):
                    resolve_cuda_arch()
        finally:
            if old_env is not None:
                os.environ["OPENCOMPILER_CUDA_ARCH"] = old_env

        # 4. CAS root is dynamically resolved (zero hardcoded personal paths)
        self.assertNotIn("/nonexistent_hardcoded", str(default_cas_root()))

    def test_dict_item_transactional_patches(self) -> None:
        from opencompiler.engine.patches import CandidatePatches

        tactics = {"existing": (1, 2), "keep": 99}
        p = CandidatePatches()
        p.add_dict_item(tactics, "existing", (4, 8))
        p.add_dict_item(tactics, "inserted", (16, 10))
        self.assertEqual(p.commit(), 2)
        self.assertEqual(tactics["existing"], (4, 8))
        self.assertEqual(tactics["inserted"], (16, 10))
        p.restore()
        self.assertEqual(tactics, {"existing": (1, 2), "keep": 99})

    def test_hidden_state_verifier_and_orphan_recovery(self) -> None:
        from opencompiler.engine.queue_transport import FileQueueTransport
        from opencompiler.engine.verifier import verify_hidden_state_panel

        ref = [[1.0, -2.0, 0.5, 3.0], [0.2, 0.4, -0.8, 1.5]]
        ok = verify_hidden_state_panel(ref, [[1.01, -1.99, 0.5, 3.01], [0.2, 0.4, -0.79, 1.51]])
        self.assertTrue(ok["passed"])
        bad = verify_hidden_state_panel(ref, [[-1.0, 2.0, 0.5, 3.0], [0.2, 0.4, -0.8, 1.5]])
        self.assertFalse(bad["passed"])
        nan_bad = verify_hidden_state_panel(ref, [[float("nan"), -2.0, 0.5, 3.0], [0.2, 0.4, -0.8, 1.5]])
        self.assertFalse(nan_bad["passed"])
        self.assertFalse(nan_bad["all_finite"])

        with tempfile.TemporaryDirectory() as td:
            q = FileQueueTransport(Path(td) / "fast")
            enq = q.enqueue({"action": "evaluate_candidate", "candidate_id": "c-crash"})
            claimed = q.claim_next()
            self.assertIsNotNone(claimed)
            # Simulate worker crash & restart
            recovered = q.recover_orphaned_running("GPU_CRASH_SIM")
            self.assertEqual(recovered, [enq["job_id"]])
            st = q.get_status(enq["job_id"])
            self.assertEqual(st["kind"], "failed")
            self.assertFalse(st["ok"])
            self.assertEqual(q.queue_depth(), 0)

    def test_transient_error_classifier_and_pinned_board(self) -> None:
        from opencompiler.harness.agy_session import is_transient_transport_error
        from opencompiler.harness.board import SharedBoard

        self.assertTrue(is_transient_transport_error('Post "https://oauth2.googleapis.com/token": Bad Gateway'))
        self.assertTrue(is_transient_transport_error("model gemini-4-neon-high is not recognized as a known model"))
        self.assertTrue(is_transient_transport_error("Eligibility check failed: EOF"))
        self.assertFalse(is_transient_transport_error("SyntaxError: invalid syntax in forward.py"))

        with tempfile.TemporaryDirectory() as td:
            b = SharedBoard(Path(td) / "board.jsonl")
            b.post("w1", "PINNED: PDL gate_ptr must sit after gdc_wait()", pin=True)
            for i in range(5):
                b.post("w2", f"regular update {i}")
            rd = b.read(limit=2)
            self.assertEqual(len(rd["messages"]), 2)
            self.assertEqual(len(rd["pinned_messages"]), 1)
            sr = b.read(limit=10, query="gdc_wait")
            self.assertEqual(len(sr["messages"]), 1)

    def test_critical_path_cupti_frontier_sweep(self) -> None:
        from opencompiler.engine.cupti_critical_path import compute_critical_path_attribution

        # Timeline:
        # [0, 50] moe_gemm (critical: 50us)
        # [10, 30] shared_expert on alt_stream (100% hidden inside moe_gemm -> adds=0, hidden=20us!)
        # [55, 70] hc_combine (5us gap before it, 15us critical adds)
        rep = compute_critical_path_attribution(
            [
                (0.0, 50.0, "moe_gemm"),
                (10.0, 30.0, "shared_expert"),
                (55.0, 70.0, "hc_combine"),
            ]
        )
        self.assertEqual(rep["invariant_err_us"], 0.0)
        self.assertAlmostEqual(rep["total_span_ms"], 0.07, places=4)
        self.assertAlmostEqual(rep["total_gap_ms"], 0.005, places=4)
        by_name = {k["name"]: k for k in rep["kernels"]}
        self.assertEqual(by_name["moe_gemm"]["critical_adds_ms"], 0.05)
        self.assertEqual(by_name["shared_expert"]["critical_adds_ms"], 0.0)
        self.assertEqual(by_name["shared_expert"]["hidden_pct"], 100.0)
        self.assertEqual(by_name["hc_combine"]["gap_before_ms"], 0.005)

    def test_ptxas_audit_and_scratch_arena(self) -> None:
        from opencompiler.engine.jit_cas import audit_ptxas_log
        from opencompiler.engine.scratch_arena import StaticScratchArena

        good_log = (
            "ptxas info    : Compiling entry function '_Z9my_kernelv' for 'sm_103a'\n"
            "ptxas info    : Function properties for _Z9my_kernelv\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 48 registers, 1024 bytes smem\n"
        )
        rep_ok = audit_ptxas_log(good_log, expected_arch="sm_103a")
        self.assertTrue(rep_ok["ok"])
        self.assertEqual(rep_ok["max_registers"], 48)

        bad_log = (
            "ptxas info    : Compiling entry function '_Z10bad_kernelv' for 'sm_103a'\n"
            "    64 bytes stack frame, 32 bytes spill stores, 32 bytes spill loads\n"
            "ptxas info    : Used 128 registers\n"
        )
        rep_bad = audit_ptxas_log(bad_log, expected_arch="sm_103a")
        self.assertFalse(rep_bad["ok"])
        self.assertEqual(rep_bad["total_spill_bytes"], 128)

        # StaticScratchArena check (works with torch on CPU too if installed; skip if torch absent)
        try:
            import torch
        except ImportError:
            torch = None
        if torch is not None:
            arena = StaticScratchArena(device="cpu", capacity_bytes=1024 * 1024)
            v1 = arena.alloc_view("act", (8, 512), torch.float32)
            v1_again = arena.alloc_view("act", (8, 512), torch.float32)
            self.assertEqual(v1.data_ptr(), v1_again.data_ptr())
            v2 = arena.alloc_view("gate", (8,), torch.float32)
            self.assertEqual(arena.allocation_table()["gate"]["offset_bytes"] % 256, 0)
            arena.reset_cursor()
            self.assertEqual(arena.used_bytes, 0)

    def test_multistep_decode_verifier_and_slow_cupti_isolation(self) -> None:
        from opencompiler.engine.verifier import verify_multistep_decode

        ref = [
            {"output_ids": [10, 20, 30, 40], "step_top_logprobs": [{"10": -0.1, "11": -2.5}, {"20": -0.2, "21": -2.0}]},
            {"output_ids": [11, 22, 33, 44], "step_top_logprobs": [{"11": -0.1, "12": -2.5}, {"22": -0.2, "23": -2.0}]},
        ]
        # Identical passes
        self.assertTrue(verify_multistep_decode(ref, ref)["passed"])
        # Decode-only step-1 bug (step 0 prefill matched 100%, step 1..3 diverged!) MUST FAIL!
        bad_decode = [
            {"output_ids": [10, 99, 98, 97], "step_top_logprobs": [{"10": -0.1, "11": -2.5}, {"99": -0.1, "20": -5.0}]},
            {"output_ids": [11, 88, 87, 86], "step_top_logprobs": [{"11": -0.1, "12": -2.5}, {"88": -0.1, "22": -5.0}]},
        ]
        res_bad = verify_multistep_decode(ref, bad_decode)
        self.assertFalse(res_bad["passed"])
        self.assertEqual(res_bad["token_match_rate"], 0.25)

        # Slow Tier blocks CUPTI profiling by default to prevent CUDA context contamination
        with tempfile.TemporaryDirectory() as td:
            slow_w = PersistentTierWorker(Path(td), "slow", MockEngineBackend("slow"), ["p1", "p2"])
            ok, out = slow_w.execute_job({"action": "profile_cupti"})
            self.assertFalse(ok)
            self.assertIn("CUPTI_ISOLATION_POLICY", out["error"])

    def test_isolated_kernel_bench_cpu(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed on CPU host")
        from opencompiler.engine.kernel_bench import run_isolated_kernel_bench

        good_script = (
            "import torch\n"
            "def build_benchmark(ctx):\n"
            "    x = torch.randn(16, 64, device=ctx.device)\n"
            "    return {'ref_fn': lambda: x * 2.0 + 1.0, 'cand_fn': lambda: x.mul(2.0).add(1.0), 'iters': 6, 'l2_evict_mb': 0}\n"
        )
        res = run_isolated_kernel_bench(good_script)
        self.assertTrue(res["ok"])
        self.assertGreater(res["speedup"], 0.0)

        bad_script = (
            "import torch\n"
            "def build_benchmark(ctx):\n"
            "    x = torch.randn(16, 64, device=ctx.device)\n"
            "    return {'ref_fn': lambda: x * 2.0, 'cand_fn': lambda: -x * 2.0, 'iters': 4, 'l2_evict_mb': 0}\n"
        )
        res_bad = run_isolated_kernel_bench(bad_script)
        self.assertFalse(res_bad["ok"])

    def test_trimmed_phase_timing_and_token_lock_lifecycle(self) -> None:
        from opencompiler.engine.gpu_timing import PhaseTimingCollector
        from opencompiler.engine.worker_server import PersistentTierWorker

        c = PhaseTimingCollector()
        # 18 normal 5.0ms steps + 1 outlier 9.0ms + 1 outlier 1.0ms -> trimmed_mean must stay 5.0ms
        for _ in range(18):
            c.record("decode_graph", 8, 8, 0.005)
        c.record("decode_graph", 8, 8, 0.009)
        c.record("decode_graph", 8, 8, 0.001)
        b = c.summary()["buckets"]["decode_graph/8/8"]
        self.assertAlmostEqual(b["trimmed_mean_ms"], 5.0, places=4)
        self.assertAlmostEqual(b["median_ms"], 5.0, places=4)

        # Verify PersistentTierWorker toggles token_lock record -> off -> lock -> off cleanly
        class _TrackingMock(MockEngineBackend):
            def __init__(self) -> None:
                super().__init__(tier="slow")
                self.lock_history: list[str] = []

            def set_token_lock(self, mode: str) -> dict:
                self.lock_history.append(mode)
                return {"ok": True, "mode": mode}

        with tempfile.TemporaryDirectory() as td:
            mb = _TrackingMock()
            w = PersistentTierWorker(Path(td), "slow", mb, ["p1", "p2"], repetitions=3)
            ok, out = w.execute_job({"action": "noop_calibration"})
            self.assertTrue(ok)
            self.assertIn("record", mb.lock_history)
            self.assertIn("lock", mb.lock_history)
            # Must always leave token_lock OFF after measurement so KV verification is never locked
            self.assertEqual(mb.lock_history[-1], "off")

    def test_fail_fast_kv_abort_and_parallel_bench_pool(self) -> None:
        import threading
        import time
        from opencompiler.engine.worker_server import PersistentTierWorker

        # 1. Fail-Fast KV abort: broken candidate must abort before candidate & b1 timing
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cand_dir = tdp / "bad_cand"
            cand_dir.mkdir()
            (cand_dir / "forward.py").write_text(
                "def build(ctx):\n"
                "    class _Bad:\n"
                "        def forward(self, *a, **kw):\n"
                "            return ctx.baseline_forward(*a, **kw)\n"
                "    return _Bad()\n",
                encoding="utf-8",
            )
            mb = MockEngineBackend(tier="slow")
            # Force candidate KV logits to fail numerical gate
            orig_sample = mb.run_workload_sample
            measure_calls = 0

            def _counting_sample(prompts, *, max_new_tokens=32, collect_logits=False):
                nonlocal measure_calls
                out = orig_sample(prompts, max_new_tokens=max_new_tokens, collect_logits=collect_logits)
                if collect_logits and mb.active_candidate != "baseline":
                    out["logits"] = [[-x for x in row] for row in out["logits"]]
                elif not collect_logits and max_new_tokens == 32:
                    measure_calls += 1
                return out

            mb.run_workload_sample = _counting_sample  # type: ignore[method-assign]
            w = PersistentTierWorker(tdp / "rt", "slow", mb, ["p1", "p2"], repetitions=3)
            ok, res = w.execute_job({"action": "evaluate_candidate", "candidate_id": "c-bad", "bundle_dir": str(cand_dir)})
            self.assertFalse(ok)
            self.assertTrue(res.get("fail_fast"))
            self.assertIsNone(res.get("paired_aba"))
            # Only boot record (1) + b0 (3) should have run (cand=3 & b1=3 skipped!)
            self.assertEqual(measure_calls, 4)

        # 2. Parallel bench_kernel CPU compile pool in run_forever
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mb = MockEngineBackend(tier="fast")
            active_now = 0
            max_concurrent = 0
            cnt_lock = threading.Lock()

            def _slow_compile_bench(script_source: str, *, gpu_lock_path: Path | None = None):
                nonlocal active_now, max_concurrent
                with cnt_lock:
                    active_now += 1
                    max_concurrent = max(max_concurrent, active_now)
                time.sleep(0.25)
                with cnt_lock:
                    active_now -= 1
                return {"ok": True, "speedup": 1.2, "compile_build_s": 0.25, "gpu_exec_s": 0.01}

            mb.bench_kernel = _slow_compile_bench  # type: ignore[method-assign]
            w = PersistentTierWorker(tdp / "rt", "fast", mb, ["p1"], repetitions=3)
            j1 = w.queue.enqueue({"action": "bench_kernel", "script_source": "x=1"})["job_id"]
            j2 = w.queue.enqueue({"action": "bench_kernel", "script_source": "x=2"})["job_id"]
            t = threading.Thread(target=w.run_forever, kwargs={"poll_interval_s": 0.02}, daemon=True)
            t.start()
            t0 = time.monotonic()
            while time.monotonic() - t0 < 5.0:
                s1 = w.queue.get_status(j1).get("kind")
                s2 = w.queue.get_status(j2).get("kind")
                if s1 == "finished" and s2 == "finished":
                    break
                time.sleep(0.02)
            w.stop()
            t.join(timeout=2.0)
            self.assertGreaterEqual(max_concurrent, 2)

    def test_v3_microscope_cupti_diff_and_prefill_guard(self) -> None:
        from opencompiler.engine.cupti_critical_path import (
            compute_critical_path_attribution,
            diff_critical_path_profiles,
        )
        from opencompiler.engine.jit_cas import audit_ptxas_log
        from opencompiler.engine.worker_server import PersistentTierWorker

        # 1. Contrastive CUPTI diff invariant
        ref_p = compute_critical_path_attribution([(0.0, 50.0, "moe"), (55.0, 75.0, "attn")])
        cand_p = compute_critical_path_attribution([(0.0, 35.0, "moe"), (38.0, 62.0, "attn")])
        diff = diff_critical_path_profiles(ref_p, cand_p)
        self.assertLess(diff["invariant_err_ms"], 1e-3)
        self.assertEqual(diff["top_wins"][0]["name"], "moe")
        self.assertLess(diff["top_wins"][0]["delta_critical_ms"], 0.0)
        self.assertEqual(diff["top_regressions"][0]["name"], "attn")
        self.assertGreater(diff["top_regressions"][0]["delta_critical_ms"], 0.0)

        # 2. ptxas occupancy & limiter audit
        log_reg = (
            "ptxas info    : Compiling entry function '_Z3foo' for 'sm_103a'\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 128 registers, 4096 bytes smem\n"
        )
        rep = audit_ptxas_log(log_reg, expected_arch="sm_103a")
        self.assertTrue(rep["ok"])
        k0 = rep["kernels"][0]
        self.assertEqual(k0["smem_bytes"], 4096)
        self.assertEqual(k0["limiter"], "registers")
        self.assertLessEqual(k0["theoretical_occupancy_pct"], 25.0)

        # 3. Slow Prefill non-regression guard rejects >5% extend regression
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cand_dir = tdp / "slow_prefill_cand"
            cand_dir.mkdir()
            (cand_dir / "forward.py").write_text(
                "def build(ctx):\n"
                "    class _C:\n"
                "        def forward(self, *a, **kw):\n"
                "            return ctx.baseline_forward(*a, **kw)\n"
                "    return _C()\n",
                encoding="utf-8",
            )
            mb = MockEngineBackend(tier="slow")
            orig_sample = mb.run_workload_sample

            def _prefill_regressing_sample(prompts, *, max_new_tokens=32, collect_logits=False):
                out = orig_sample(prompts, max_new_tokens=max_new_tokens, collect_logits=collect_logits)
                if not collect_logits:
                    ext_s = 0.25 if mb.active_candidate != "baseline" else 0.20
                    out["gpu_buckets"] = {"extend/8/256": {"n": 1, "total_s": ext_s, "mean_ms": ext_s * 1000.0}}
                return out

            mb.run_workload_sample = _prefill_regressing_sample  # type: ignore[method-assign]
            w = PersistentTierWorker(tdp / "rt", "slow", mb, ["p1", "p2"], repetitions=3)
            ok, res = w.execute_job({"action": "evaluate_candidate", "candidate_id": "c-pfreg", "bundle_dir": str(cand_dir)})
            self.assertFalse(ok)
            self.assertFalse(res["prefill"]["passed"])
            self.assertAlmostEqual(res["prefill"]["speedup"], 0.8, places=2)

    def test_v32_configurable_objective_phase_cupti_and_single_gpu(self) -> None:
        from opencompiler.engine.worker_server import (
            PersistentTierWorker,
            compute_objective_score,
            normalize_objective,
        )

        # 1. Pure math check for decode multi-BS, prefill, and joint (Prefill^w * Decode^(1-w))
        obj_dec = normalize_objective({"mode": "decode", "batch_sizes": [1, 8, 32]})
        s_dec = compute_objective_score(obj_dec, decode_speedup=1.40, prefill_speedup=0.98, multi_bs_geomean=1.32, tier="slow")
        self.assertTrue(s_dec["passed"])
        self.assertEqual(s_dec["decode_source"], "multi_bs_geomean")
        self.assertAlmostEqual(s_dec["score"], 1.32, places=4)

        obj_pf = normalize_objective({"mode": "prefill", "decode_min_speedup": 0.95})
        s_pf_ok = compute_objective_score(obj_pf, decode_speedup=0.97, prefill_speedup=1.25, tier="slow")
        s_pf_bad = compute_objective_score(obj_pf, decode_speedup=0.88, prefill_speedup=1.40, tier="slow")
        self.assertTrue(s_pf_ok["passed"])
        self.assertAlmostEqual(s_pf_ok["score"], 1.25, places=4)
        self.assertFalse(s_pf_bad["passed"])

        obj_joint = normalize_objective({"mode": "joint", "batch_sizes": [1, 8, 32], "prefill_weight": 0.3})
        s_j = compute_objective_score(obj_joint, decode_speedup=1.45, prefill_speedup=1.20, multi_bs_geomean=1.40, tier="slow")
        self.assertTrue(s_j["passed"])
        self.assertAlmostEqual(s_j["score"], (1.20 ** 0.3) * (1.40 ** 0.7), places=4)

        # 2. End-to-end single-GPU mode (`tiers=["slow"]`) + joint objective + phase-aware CUPTI
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mb = MockEngineBackend(tier="slow")
            seen_profile_args: list[tuple[str, int | None]] = []

            def _phase_profile(prompts, *, max_new_tokens=16, phase="decode", batch_size=None):
                seen_profile_args.append((phase, batch_size))
                return {
                    "kind": "cupti_critical_path_v1",
                    "phase": phase,
                    "batch_size": batch_size or len(prompts),
                    "total_span_ms": 10.0,
                    "total_gap_ms": 0.5,
                    "kernels": [{"name": f"{phase}_kernel", "critical_adds_ms": 9.5, "total_ms": 9.5, "calls": 10}],
                }

            orig_sample = mb.run_workload_sample

            def _joint_sample(prompts, *, max_new_tokens=32, collect_logits=False):
                out = orig_sample(prompts, max_new_tokens=max_new_tokens, collect_logits=collect_logits)
                if not collect_logits:
                    ext_s = 0.16 if mb.active_candidate != "baseline" else 0.20  # 1.25x prefill speedup
                    out["gpu_buckets"] = {"extend/8/256": {"n": 1, "total_s": ext_s, "mean_ms": ext_s * 1000.0}}
                return out

            mb.profile_cupti = _phase_profile  # type: ignore[method-assign]
            mb.run_workload_sample = _joint_sample  # type: ignore[method-assign]

            cand_dir = tdp / "ws" / "joint_opt"
            cand_dir.mkdir(parents=True)
            (cand_dir / "forward.py").write_text(
                "# MOCK_SPEEDUP=1.40\n"
                "def build(ctx):\n"
                "    class _C:\n"
                "        def forward(self, *a, **kw): return ctx.baseline_forward(*a, **kw)\n"
                "    return _C()\n",
                encoding="utf-8",
            )
            w = PersistentTierWorker(
                tdp / "rt", "slow", mb, ["p1", "p2"], repetitions=3,
                objective={"mode": "joint", "prefill_weight": 0.3},
            )
            ok, res = w.execute_job({"action": "evaluate_candidate", "candidate_id": "c-j1", "bundle_dir": str(cand_dir)})
            self.assertTrue(ok)
            self.assertEqual(res["objective"]["mode"], "joint")
            self.assertAlmostEqual(res["speedup"], (1.25 ** 0.3) * (1.40 ** 0.7), places=2)

            # Phase-aware CUPTI passes phase & batch_size cleanly
            ok_p, res_p = w.execute_job({"action": "profile_cupti", "allow_slow_cupti": True, "phase": "prefill", "batch_size": 16})
            self.assertTrue(ok_p)
            self.assertEqual(seen_profile_args[-1], ("prefill", 16))

            # Single-GPU tools (`tiers=["slow"]`) routes bench_kernel & profile_candidate cleanly without requiring 'fast'
            cfg = {"target": "TestModel", "tiers": ["slow"], "objective": {"mode": "joint", "batch_sizes": [1, 8, 32], "prefill_weight": 0.3}}
            tools = CompilerTools(tdp / "run", tdp / "rt", tdp / "ws", "w1", cfg)
            st = tools.call("protocol_status")
            self.assertEqual(st["objective"]["mode"], "joint")
            (tdp / "ws" / "k.py").write_text("x=1\n", encoding="utf-8")
            sub_bk = tools.call("bench_kernel", {"script_path": "k.py"})
            self.assertEqual(sub_bk["tier"], "slow")
            sub_pr = tools.call("profile_candidate", {"phase": "prefill", "batch_size": 8})
            self.assertEqual(sub_pr["tier"], "slow")
            # Verify allow_slow_cupti was set in queued job payload
            q_files = list((tdp / "rt" / "queues" / "slow" / "pending").glob("*.json"))
            self.assertTrue(any(json.loads(p.read_text()).get("payload", {}).get("allow_slow_cupti") is True for p in q_files))

            # Production auto-load hook (`OPENCOMPILER_CHAMPION_DIR`) binds champion before CUDA graph capture
            import os
            from opencompiler.engine.plugin import _load_production_champion_if_configured

            model = FakeModel()
            runner = SimpleNamespace(model=model, token_to_kv_pool=None, tp_rank=0)
            p_src = tdp / "prod_src"
            p_src.mkdir()
            (p_src / "forward.py").write_text(
                "def build(ctx):\n"
                "    class _P:\n"
                "        def forward(self, x): return ctx.baseline_forward(x) + 7\n"
                "    return _P()\n",
                encoding="utf-8",
            )
            pub_p = publish_bundle(p_src, tdp / "prod_pub", "c-prod")
            old_env = os.environ.get("OPENCOMPILER_CHAMPION_DIR")
            os.environ["OPENCOMPILER_CHAMPION_DIR"] = pub_p["directory"]
            try:
                self.assertTrue(_load_production_champion_if_configured(runner))
                self.assertEqual(model.forward(5), 17)
                # Idempotent second call
                self.assertFalse(_load_production_champion_if_configured(runner))
            finally:
                if old_env is None:
                    os.environ.pop("OPENCOMPILER_CHAMPION_DIR", None)
                else:
                    os.environ["OPENCOMPILER_CHAMPION_DIR"] = old_env

    def test_v33_model_agnostic_cost_model_topk(self) -> None:
        from opencompiler.cost_model.planner import attach_tier3_e2e, select_topk_configs

        # Synthetic MoE FP8 model config (DeepSeek-v4.1-like with window/compression/sparse/indexer) + Dense BF16
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            moe_dir = tdp / "Synthetic-MoE-FP8"
            moe_dir.mkdir()
            (moe_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "deepseek_v41",
                        "quantization_config": {"quant_method": "fp8"},
                        "text_config": {
                            "num_hidden_layers": 40,
                            "hidden_size": 5120,
                            "num_attention_heads": 64,
                            "num_key_value_heads": 1,
                            "head_dim": 512,
                            "qk_rope_head_dim": 64,
                            "q_lora_rank": 1280,
                            "o_groups": 8,
                            "sliding_window": 128,
                            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
                            "index_topk": 512,
                            "index_n_heads": 32,
                            "index_head_dim": 128,
                            "n_routed_experts": 384,
                            "num_experts_per_tok": 6,
                            "n_shared_experts": 1,
                            "moe_intermediate_size": 2304,
                            "kv_source_layer_ids": [2, 8, 14, 20],
                            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
                        },
                    }
                ),
                encoding="utf-8",
            )
            res = select_topk_configs(moe_dir, total_gpus=8, two_tier=True, top_k=3, batch_sizes=(1, 8, 32), prefill_weight=0.3)
            self.assertEqual(res["schema"], "opencompiler_cost_model_v2_tiered")
            # TKCC §5.2 2x-replica dual-tier rule: 8 total GPUs -> max_replica_gpus = 4 (4 Fast + 4 Slow)!
            self.assertEqual(res["objective"]["max_replica_gpus"], 4)
            self.assertEqual(res["objective"]["tier_mode"], "two_tier_2x_replica")
            funnel = res["funnel"]
            # Layer 0 explores full 1..4 GPU admissible space (incl. hybrid EPxTP and DP-Attention)
            self.assertGreaterEqual(funnel["layer0_admissible_count"], 10)
            # Layer 1 prunes HBM-infeasible 1-GPU configs
            self.assertIn("tp1", funnel["layer1_pruned_hbm"])
            # Layer 2 -> Layer 3 narrows funnel monotonically down to Top-k (all 4-GPU replicas)
            self.assertGreaterEqual(funnel["layer1_survivor_count"], funnel["layer2_tier1_kept_count"])
            self.assertEqual(len(res["topk"]), 3)
            self.assertTrue(all(x["fits_hbm"] and x["config"]["gpus"] == 4 and "tier1_theoretical" in x for x in res["topk"]))
            # Layer 4 attaches Tier-3 E2E baseline and computes software-immaturity headroom
            l4 = attach_tier3_e2e(res, {res["topk"][0]["label"]: {"decode_geomean_ms": 12.0, "prefill_ms": 180.0}})
            self.assertEqual(len(l4["layer4_tier3_e2e_audit"]), 1)
            self.assertGreater(l4["layer4_tier3_e2e_audit"][0]["decode_software_headroom_x"], 1.0)

            dense_dir = tdp / "Synthetic-Dense-9B"
            dense_dir.mkdir()
            (dense_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_5",
                        "num_hidden_layers": 32,
                        "hidden_size": 4096,
                        "num_attention_heads": 32,
                        "num_key_value_heads": 8,
                        "intermediate_size": 12288,
                    }
                ),
                encoding="utf-8",
            )
            res_d = select_topk_configs(dense_dir, max_gpus=4, top_k=2)
            self.assertEqual(len(res_d["topk"]), 2)
            self.assertTrue(any(x["config"]["gpus"] == 1 and x["fits_hbm"] for x in res_d["all_evaluated"]))

    def test_v34_pd_prefill_mode_and_aux_offload_cost_model(self) -> None:
        from opencompiler.cost_model.planner import select_topk_configs
        from opencompiler.engine.worker_server import (
            PersistentTierWorker,
            compute_objective_score,
            normalize_objective,
        )

        # 1. Pure PD prefill objective skips decode floor & runs paired A-B-A cold prefill timing
        obj_pd_pf = normalize_objective({"mode": "prefill", "skip_decode_timing": True})
        self.assertTrue(obj_pd_pf["skip_decode_timing"])
        self.assertEqual(obj_pd_pf["decode_min_speedup"], 0.0)
        sc = compute_objective_score(obj_pd_pf, decode_speedup=0.5, prefill_speedup=1.35, tier="slow")
        self.assertTrue(sc["passed"])
        self.assertAlmostEqual(sc["score"], 1.35, places=4)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mb = MockEngineBackend(tier="slow")
            decode_probe_calls = 0

            def _fail_if_decode_probe(*args, **kwargs):
                nonlocal decode_probe_calls
                decode_probe_calls += 1
                return []

            mb.collect_multistep_decode_probe = _fail_if_decode_probe
            orig_sample = mb.run_workload_sample

            def _pf_fast_sample(prompts, *, max_new_tokens=32, collect_logits=False):
                out = orig_sample(prompts, max_new_tokens=max_new_tokens, collect_logits=collect_logits)
                if not collect_logits:
                    ext_s = 0.16 if mb.active_candidate != "baseline" else 0.20
                    out["gpu_buckets"] = {"extend/8/256": {"n": 1, "total_s": ext_s, "mean_ms": ext_s * 1000.0}}
                return out

            mb.run_workload_sample = _pf_fast_sample  # type: ignore[method-assign]
            worker = PersistentTierWorker(
                tdp / "rt",
                "slow",
                mb,
                ["prompt-a", "prompt-b"],
                repetitions=3,
                objective={"mode": "prefill", "skip_decode_timing": True},
            )
            bundle = tdp / "cand_pf"
            bundle.mkdir()
            (bundle / "forward.py").write_text(
                "def build(ctx):\n"
                "    class _C:\n"
                "        def forward(self, *a, **kw):\n"
                "            return ctx.baseline_forward(*a, **kw)\n"
                "    return _C()\n",
                encoding="utf-8",
            )
            ok, res = worker.execute_job({"action": "evaluate_candidate", "candidate_id": "c-pf1", "bundle_dir": str(bundle)})
            self.assertTrue(ok, res)
            self.assertEqual(decode_probe_calls, 0)
            self.assertTrue(res["prefill"]["paired_aba"])
            self.assertAlmostEqual(res["speedup"], 1.25, places=2)

            # 2. Cost model with aux table CPU offload unlocks 2-GPU replicas + outputs PD dual-track Top-k
            moe_dir = tdp / "Synthetic-Offload-MoE"
            moe_dir.mkdir()
            (moe_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "deepseek_v41",
                        "quantization_config": {"quant_method": "fp8", "expert_dtype": "fp4"},
                        "text_config": {
                            "num_hidden_layers": 40,
                            "hidden_size": 5120,
                            "num_attention_heads": 64,
                            "num_key_value_heads": 1,
                            "head_dim": 512,
                            "qk_rope_head_dim": 64,
                            "kv_lora_rank": 512,
                            "n_routed_experts": 384,
                            "num_experts_per_tok": 6,
                            "n_shared_experts": 1,
                            "moe_intermediate_size": 2304,
                            "engram_num_embeddings": [384000000, 384000000],
                            "engram_head_dim": 256,
                            "engram_n_heads": 8,
                            "engram_max_ngram_size": 4,
                        },
                    }
                ),
                encoding="utf-8",
            )
            plan = select_topk_configs(
                moe_dir,
                total_gpus=4,
                two_tier=True,
                top_k=3,
                rank_by="prefill_efficiency",
                offload_aux_cpu=True,
            )
            self.assertEqual(plan["objective"]["max_replica_gpus"], 2)
            self.assertGreater(plan["model"]["offloadable_aux_gb"], 150.0)
            self.assertTrue(len(plan["pd_disaggregated"]["prefill_topk"]) >= 2)
            self.assertTrue(len(plan["pd_disaggregated"]["decode_topk"]) >= 2)
            self.assertTrue(all(x["gpus"] == 2 for x in plan["pd_disaggregated"]["prefill_topk"]))

    def test_v35_multibatch_unaligned_blind_prefill_matrix(self) -> None:
        from opencompiler.engine.worker_server import PersistentTierWorker

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mb = MockEngineBackend(tier="fast")
            mb.dp_size = 2
            mb.enable_dp_attention = True
            seen_calls: list[tuple[str, int, int]] = []
            orig_sample = mb.run_workload_sample

            def _blind_sample(prompts, *, max_new_tokens=32, collect_logits=False):
                out = orig_sample(prompts, max_new_tokens=max_new_tokens, collect_logits=collect_logits)
                if not collect_logits:
                    bs = len(prompts)
                    plen = len(prompts[0]) if prompts else 0
                    seen_calls.append((mb.active_candidate, bs, plen))
                    # Regime-specific speedups: B2=2.0x, B4=1.5x, B8=1.25x -> exact GeoMean = (2*1.5*1.25)^(1/3)
                    base_map = {2: 0.06, 4: 0.18, 8: 0.45}
                    sp_map = {2: 2.0, 4: 1.5, 8: 1.25}
                    base_s = base_map.get(bs, 0.20)
                    ext_s = base_s / sp_map.get(bs, 1.0) if mb.active_candidate != "baseline" else base_s
                    out["gpu_buckets"] = {f"extend/{bs}/{plen}": {"n": 1, "total_s": ext_s, "mean_ms": ext_s * 1000.0}}
                return out

            mb.run_workload_sample = _blind_sample  # type: ignore[method-assign]
            worker = PersistentTierWorker(
                tdp / "rt",
                "fast",
                mb,
                ["doc-alpha-" * 500, "doc-beta-" * 500, "doc-gamma-" * 500, "doc-delta-" * 500],
                repetitions=3,
                objective={
                    "mode": "prefill",
                    "skip_decode_timing": True,
                    "prefill_regimes": [
                        {"bs": 2, "tokens": 1291},
                        {"bs": 4, "tokens": 3573},
                        {"bs": 8, "tokens": 4877},
                        {"bs": 2, "cached_prefix_tokens": 4096, "tokens": 517},
                    ],
                    "prefill_length_jitter": 63,
                },
            )
            bundle = tdp / "cand_blind"
            bundle.mkdir()
            (bundle / "forward.py").write_text(
                "def build(ctx):\n"
                "    class _C:\n"
                "        def forward(self, *a, **kw):\n"
                "            return ctx.baseline_forward(*a, **kw)\n"
                "    return _C()\n",
                encoding="utf-8",
            )
            ok1, res1 = worker.execute_job({"action": "evaluate_candidate", "candidate_id": "c-b1", "bundle_dir": str(bundle)})
            self.assertTrue(ok1, res1)
            expected_geo = (2.0 * 1.5 * 1.25 * 2.0) ** (1.0 / 4.0)
            self.assertAlmostEqual(res1["speedup"], expected_geo, places=2)
            self.assertTrue(res1["diagnostics"]["candidate"]["blind_multibatch_unaligned"])
            self.assertEqual(
                set(res1["diagnostics"]["candidate"]["prefill_regimes_ms"].keys()),
                {"B2_R0", "B4_R1", "B8_R2", "B2_P4K_R3"},
            )

            # Verify exact A-B-A pairing: b0, cand, b1 saw identical (bs, plen) sequences,
            # while consecutive reps within an arm saw strictly distinct unaligned lengths!
            # 3 arms x (3 cold regimes * 4 passes + 1 prefix-hit regime * (1 prewarm + 4 passes)) = 3 * 17 = 51 calls
            self.assertGreaterEqual(len(seen_calls), 51)
            eval1_calls = list(seen_calls)[-51:]
            arm_b0 = [(bs, pl) for _, bs, pl in eval1_calls[:17]]
            arm_c = [(bs, pl) for _, bs, pl in eval1_calls[17:34]]
            arm_b1 = [(bs, pl) for _, bs, pl in eval1_calls[34:51]]
            self.assertEqual(arm_b0, arm_c)
            self.assertEqual(arm_b0, arm_b1)
            # Within b0, regime 0 (BS=2) lengths across warmup, rep1, rep2, rep3 are all distinct!
            r0_lens = [arm_b0[i][1] for i in range(4)]
            self.assertEqual(len(set(r0_lens)), 4)

            # Second eval samples fresh hidden jittered lengths (anti-overfitting across evals)
            seen_calls.clear()
            ok2, _ = worker.execute_job({"action": "evaluate_candidate", "candidate_id": "c-b2", "bundle_dir": str(bundle)})
            self.assertTrue(ok2)
            arm2_b0 = [(bs, pl) for _, bs, pl in seen_calls[:17]]
            self.assertNotEqual(arm_b0, arm2_b0)

    def test_v36_vllm_backend_and_worker_extension(self) -> None:
        from opencompiler.engine.vllm_backend import VLLMEngineBackend
        from opencompiler.engine.vllm_worker_ext import OpenCompilerVLLMWorkerExtension, _classify_vllm_step

        # 1. Step classifier accurately distinguishes Prefill vs Decode
        pf_out = SimpleNamespace(total_num_scheduled_tokens=4096, num_scheduled_tokens={"r0": 4096}, scheduled_new_reqs=["r0"])
        dc_out = SimpleNamespace(total_num_scheduled_tokens=8, num_scheduled_tokens={"r0": 1, "r1": 1}, scheduled_new_reqs=[])
        self.assertEqual(_classify_vllm_step(pf_out), ("extend", 1, 4096))
        self.assertEqual(_classify_vllm_step(dc_out), ("decode", 2, 8))

        # 2. Fake vLLM worker + Fake LLM exercising collective_rpc -> OpenCompilerVLLMWorkerExtension
        class _FakeParam:
            def __init__(self, ptr: int) -> None:
                self._ptr = ptr
                self.shape = (4, 4)
                self.dtype = "bfloat16"

            def data_ptr(self) -> int:
                return self._ptr

        class _FakeVLLMModel:
            def __init__(self) -> None:
                self._p = _FakeParam(1001)

            def named_parameters(self):
                return [("w0", self._p)]

            def forward(self, x):
                return x + 1

        class _FakeVLLMWorker(OpenCompilerVLLMWorkerExtension):
            def __init__(self) -> None:
                self.rank = 0
                self.model_runner = SimpleNamespace(model=_FakeVLLMModel(), kv_caches=[_FakeParam(2002)])

        class _FakeTokenizer:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [ord(c) for c in text]

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return "".join(chr(i) for i in ids)

        class _FakeLLM:
            def __init__(self, w: _FakeVLLMWorker) -> None:
                self.w = w
                self.flushed = 0
                self.tok = _FakeTokenizer()

            def collective_rpc(self, method: str, args=()):
                return [getattr(self.w, method)(*args)]

            def reset_prefix_cache(self) -> None:
                self.flushed += 1

            def get_tokenizer(self):
                return self.tok

            def generate(self, prompts, sampling_params=None, use_tqdm=False):
                # Record simulated extend timing on worker collector
                self.w._oc_ensure_initialized()
                is_cand = self.w._oc_slot.snapshot().get("active_candidate_id") != "baseline"
                self.w._oc_timing.record("extend", len(prompts), 2048, 0.10 if is_cand else 0.15)
                lp = [{10: SimpleNamespace(logprob=-0.1), 20: SimpleNamespace(logprob=-2.3)}]
                return [SimpleNamespace(outputs=[SimpleNamespace(logprobs=lp)]) for _ in prompts]

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            fw = _FakeVLLMWorker()
            fllm = _FakeLLM(fw)
            vb = VLLMEngineBackend(
                model_path="/fake/model",
                tier="fast",
                tp_size=1,
                ep_size=2,
                dp_size=2,
                cache_dir=tdp / "cache",
                _llm_override=fllm,
            )
            self.assertEqual(vb.info()["backend"], "vllm")
            sliced = vb.slice_prefill_prompts(["abcdefg" * 50], target_tokens=127, offset_tokens=5)
            self.assertEqual(len(sliced[0]), 127)
            vb.flush_cache()
            self.assertEqual(fllm.flushed, 1)

            # Publish a clean candidate bundle and run transactional direct_swap -> sample -> restore
            src = tdp / "cand_src"
            src.mkdir()
            (src / "forward.py").write_text(
                "def build(ctx):\n"
                "    class _C:\n"
                "        def forward(self, x): return ctx.baseline_forward(x) + 10\n"
                "    return _C()\n",
                encoding="utf-8",
            )
            pub = publish_bundle(src, tdp / "pub", "c-vllm1")
            sw = vb.direct_swap(Path(pub["directory"]))
            self.assertTrue(sw["ok"])
            self.assertTrue(sw["memory_contract"]["weights_ok"])
            self.assertTrue(sw["memory_contract"]["kv_pool_ok"])
            self.assertEqual(fw.model_runner.model.forward(5), 16)
            samp = vb.run_workload_sample(["hello", "world"], max_new_tokens=1, collect_logits=True)
            self.assertEqual(len(samp["logits"]), 2)
            self.assertIn("10", samp["logits"][0])
            rst = vb.restore_baseline()
            self.assertTrue(rst["ok"])
            self.assertEqual(fw.model_runner.model.forward(5), 6)


if __name__ == "__main__":
    unittest.main()
