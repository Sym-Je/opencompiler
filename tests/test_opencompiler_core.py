"""Comprehensive CPU unit & end-to-end mock tests for OpenCompiler."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from opencompiler.cost_model.planner import (
    B300_THEORETICAL_SPEC,
    QWEN4_35B_A3B_SPEC,
    admissible_configs,
    estimate_decode_step_ms,
    freeze_blind_predictions,
    score_blind_predictions,
)
from opencompiler.engine.artifacts import publish_bundle, read_bundle, static_preflight_check
from opencompiler.engine.gpu_timing import PhaseTimingCollector, compute_paired_aba_ratio
from opencompiler.engine.layer_subset import build_subset_manifest, default_fast_layer_ids, remap_weight_stream
from opencompiler.engine.patches import CandidatePatches
from opencompiler.engine.slot import CandidateSlot
from opencompiler.engine.verifier import verify_kv_preservation, verify_logits_panel
from opencompiler.engine.worker_server import MockEngineBackend, PersistentTierWorker
from opencompiler.harness.board import SharedBoard
from opencompiler.harness.tools import CompilerTools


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
            fast_worker.start_http()
            slow_worker.start_http()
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

    def test_cost_model_qwen4_b300(self) -> None:
        cfgs = admissible_configs(QWEN4_35B_A3B_SPEC, max_chips=4)
        self.assertTrue(any(c.chips == 2 and c.tp_attn == 2 for c in cfgs))
        self.assertTrue(any(c.chips == 2 and c.ep_moe == 2 for c in cfgs))
        # All 2-chip configs must fit comfortably inside 2xB300 (576 GB HBM3e)
        two_chip = [c for c in cfgs if c.chips == 2]
        for c in two_chip:
            est = estimate_decode_step_ms(B300_THEORETICAL_SPEC, QWEN4_35B_A3B_SPEC, c, batch_size=16, context_len=16384)
            self.assertTrue(est["fits_hbm"])
            self.assertGreater(est["c_memory"], 100)

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "frozen_cost.json"
            grid = [(two_chip[0], b, l) for b in (1, 8, 32) for l in (1024, 16384)]
            manifest = freeze_blind_predictions(B300_THEORETICAL_SPEC, QWEN4_35B_A3B_SPEC, grid, out)
            measured = {row["id"]: row["predicted_step_ms"] * 1.02 for row in manifest["predictions"]}
            score = score_blind_predictions(manifest, measured)
            self.assertTrue(score["passed_gate"])
            self.assertEqual(score["pairwise_accuracy_pct"], 100.0)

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


if __name__ == "__main__":
    unittest.main()
