"""Unit tests for the OpenCompiler x OpenInferX 3-asset convergence bridge."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from opencompiler.oix_bridge.eval_vllm_prefill_blind import (
    BlindPromptSlicer,
    DEFAULT_MAAS_PREFILL_REGIMES,
    audit_dspark_prefill_skip_cheat,
    build_blind_eval_plan,
    evaluate_blind_prefill_matrix,
    verify_dspark_spec_fidelity,
    verify_long_context_kv_fidelity,
)
from opencompiler.oix_bridge.orchestrator import _read_oix_progress, build_oix_lane_prompt, run_oix_campaign
from opencompiler.oix_bridge.plan_topology import plan_vllm_topologies


class TestOixBridge(unittest.TestCase):
    def test_plan_vllm_topologies_cost_model_dsv41(self) -> None:
        dsv41 = Path("/gpfs/shared_data/DeepSeek-V4.1-Flash-1214")
        if not (dsv41 / "config.json").is_file():
            self.skipTest("DeepSeek-V4.1-Flash-1214 config.json not present")
        plan = plan_vllm_topologies(
            dsv41,
            total_gpus=4,
            max_replica_gpus=2,
            role="prefill",
            top_k=3,
            offload_aux_cpu=True,
        )
        self.assertTrue(plan["ok"])
        self.assertGreaterEqual(len(plan["planned_topologies"]), 1)
        top1 = plan["planned_topologies"][0]["launch_args"]
        self.assertEqual(top1["engine"], "vllm")
        self.assertEqual(top1["gpu_ids"], [0, 1])
        self.assertEqual(top1["kernel_bench_gpu_ids"], [2, 3])
        self.assertFalse(top1["enable_ep_weight_filter"])
        self.assertEqual(top1["env_overrides"]["NCCL_CUMEM_ENABLE"], "1")
        self.assertTrue(top1["engram_config"]["cpu_offload"])

    def test_blind_prefill_matrix_unaligned_jitter_and_48k_prefix(self) -> None:
        plan1 = build_blind_eval_plan(DEFAULT_MAAS_PREFILL_REGIMES, length_jitter=63, seed=101)
        plan2 = build_blind_eval_plan(DEFAULT_MAAS_PREFILL_REGIMES, length_jitter=63, seed=202)
        self.assertEqual(len(plan1), 4)
        self.assertNotEqual([r["eval_tokens"] for r in plan1], [r["eval_tokens"] for r in plan2])
        for r in plan1:
            self.assertNotEqual(r["eval_tokens"] % 64, 0)
        self.assertEqual(plan1[3]["cached_prefix_tokens"], 49152)

        calls: list[list[str]] = []

        def fake_bench(_url, prompts, **_kw):
            calls.append(list(prompts))
            # Simulate realistic latency proportional to batch size
            lat = 110.0 + 15.0 * len(prompts)
            return {
                "ok": True,
                "total_prompt_tokens": sum(len(p.split()) for p in prompts),
                "per_request": [{"ok": True, "ttft_ms": lat} for _ in prompts],
            }

        scrape_iter = iter(
            [
                {"vllm:prefix_cache_hits_total": 0.0, "vllm:prefix_cache_queries_total": 0.0},
                {"vllm:prefix_cache_hits_total": 98304.0, "vllm:prefix_cache_queries_total": 104578.0},
            ]
        )

        slicer = BlindPromptSlicer(["alpha beta gamma delta epsilon zeta eta theta " * 200])
        with (
            mock.patch(
                "opencompiler.oix_bridge.eval_vllm_prefill_blind.run_http_open_loop_bench",
                side_effect=fake_bench,
            ),
            mock.patch(
                "opencompiler.oix_bridge.eval_vllm_prefill_blind._scrape_prefix_cache_counters",
                side_effect=lambda _u: next(scrape_iter, {}),
            ),
        ):
            res = evaluate_blind_prefill_matrix(
                "http://127.0.0.1:8000",
                slicer=slicer,
                eval_plan=plan1,
                reps=2,
                jitter_enabled=True,
                eval_tag="test01",
            )
        self.assertTrue(res["ok"])
        self.assertIsNotNone(res["geomean_ms"])
        self.assertIn("B2_P48K_R3", res["regimes"])
        self.assertGreater(res["regimes"]["B2_P48K_R3"]["prefix_cache_hit_ratio"], 0.90)
        # 3 cold regimes x (1 warmup + 2 reps) + 1 cached regime x (1 prefix warm + 1 warmup + 2 reps) = 9 + 4 = 13 calls
        self.assertEqual(len(calls), 13)
        # Verify R4 prefix is identical across the 2 suffix requests and reps have distinct suffixes
        r4_rep1 = calls[-2]
        r4_rep2 = calls[-1]
        self.assertEqual(len(r4_rep1), 2)
        self.assertIn("[oix-pfx-test01-03]", r4_rep1[0])
        self.assertIn("[oix-pfx-test01-03]", r4_rep1[1])
        self.assertNotEqual(r4_rep1[0], r4_rep2[0])

    def test_oix_orchestrator_dry_run_and_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exp_dir = Path(td) / "exp"
            exp_dir.mkdir(parents=True)
            lanes = {}
            for i in range(4):
                ld = exp_dir / "worktrees" / f"lane-{i}"
                ld.mkdir(parents=True)
                lanes[f"lane-{i}"] = str(ld)
            (exp_dir / "exp_config.json").write_text(json.dumps({"lanes": lanes}), encoding="utf-8")
            out = run_oix_campaign(
                exp_dir=exp_dir,
                oix_root=Path("/gpfs/users/jixinpeng/OpenInferX"),
                num_workers=4,
                budget_minutes=720,
                dry_run=True,
            )
            self.assertTrue(out["dry_run"])
            self.assertEqual(len(out["lanes"]), 4)
            prompt = build_oix_lane_prompt(
                worker_id="neon-lane-0",
                lane_name="lane-0",
                lane_dir=Path(lanes["lane-0"]),
                exp_dir=exp_dir,
                oix_root=Path("/gpfs/users/jixinpeng/OpenInferX"),
                engine_python="/opt/vllm-venv/bin/python3",
                model_name="DeepSeek-V4.1-Flash-1214",
                hardware_desc="4xB300",
                budget_minutes=720,
                bench_gpu_id=2,
                playbook_path=None,
            )
            self.assertIn("CUDA_VISIBLE_DEVICES=2", prompt)
            self.assertIn("oix-submit", prompt)
            self.assertIn("--pool fast", prompt)
            self.assertIn("--enable-ep-weight-filter", prompt)

    def test_long_ctx_kv_fidelity_gate_anchor_pass_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ref_path = Path(td) / "slow_long_ctx_kv_ref.json"
            slicer = BlindPromptSlicer(["alpha beta gamma delta epsilon zeta eta theta " * 200])

            nll_seq = iter([
                {"ok": True, "mean_nll": 1.80},
                {"ok": True, "mean_nll": 1.42},
                # Pass candidate (within 0.15)
                {"ok": True, "mean_nll": 1.83},
                {"ok": True, "mean_nll": 1.44},
                # Corrupted candidate (drifts > 0.15 on cached >16K path!)
                {"ok": True, "mean_nll": 1.81},
                {"ok": True, "mean_nll": 2.35},
            ])

            with (
                mock.patch(
                    "opencompiler.oix_bridge.eval_vllm_prefill_blind._fire_sync_batch",
                    return_value={"ok": True, "wall_ms": 50.0, "ttft_p50_ms": 50.0, "ttft_max_ms": 50.0, "completed": 1, "total": 1, "prompt_tokens": 512},
                ),
                mock.patch(
                    "opencompiler.oix_bridge.eval_vllm_prefill_blind.run_http_teacher_forcing_probe",
                    side_effect=lambda *_a, **_kw: next(nll_seq),
                ),
            ):
                r_base = verify_long_context_kv_fidelity(
                    "http://127.0.0.1:8000", slicer=slicer, ref_path=ref_path,
                    cold_tokens=512, cached_prefix_tokens=1024, suffix_tokens=128,
                )
                self.assertTrue(r_base["ok"])
                self.assertTrue(r_base["anchored"])
                self.assertTrue(ref_path.is_file())

                r_pass = verify_long_context_kv_fidelity(
                    "http://127.0.0.1:8000", slicer=slicer, ref_path=ref_path,
                    cold_tokens=512, cached_prefix_tokens=1024, suffix_tokens=128,
                )
                self.assertTrue(r_pass["ok"])
                self.assertFalse(r_pass["anchored"])

                r_fail = verify_long_context_kv_fidelity(
                    "http://127.0.0.1:8000", slicer=slicer, ref_path=ref_path,
                    cold_tokens=512, cached_prefix_tokens=1024, suffix_tokens=128,
                )
                self.assertFalse(r_fail["ok"])
                self.assertIn("long_ctx_kv_nll_drift", r_fail["reason"])

            # Also verify dual-pool progress aggregator
            exp_dir = Path(td) / "exp"
            (exp_dir / "eval_queue_fast" / "done").mkdir(parents=True)
            (exp_dir / "eval_queue_slow" / "done").mkdir(parents=True)
            (exp_dir / "eval_queue_fast" / "done" / "f1.json").write_text(
                json.dumps({"receipt": {"cand_id": "f1", "ok": True, "promoted": False, "primary_metric_ms": 35.0}}),
                encoding="utf-8",
            )
            (exp_dir / "eval_queue_slow" / "done" / "s1.json").write_text(
                json.dumps({"receipt": {"cand_id": "s1", "ok": True, "promoted": True, "primary_metric_ms": 140.0}}),
                encoding="utf-8",
            )
            prog = _read_oix_progress(exp_dir)
            self.assertEqual(prog["pools"]["fast"]["best_cand_id"], "f1")
            self.assertEqual(prog["pools"]["slow"]["best_cand_id"], "s1")
            self.assertEqual(prog["best_cand_id"], "s1")

    def test_dspark_spec_fidelity_and_anti_skip_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec_dir = root / "vllm" / "v1" / "worker" / "gpu" / "spec_decode" / "dflash"
            spec_dir.mkdir(parents=True)
            spec_file = spec_dir / "speculator.py"
            spec_file.write_text("def propose():\n    return precompute_context_kv()\n", encoding="utf-8")
            clean = audit_dspark_prefill_skip_cheat(root)
            self.assertTrue(clean["ok"])

            # Inject PD-unsafe max_tokens <= 1 skip shortcut -> MUST fail closed
            spec_file.write_text(
                "if params.max_tokens <= 1 and self.vllm_config.kv_transfer_config is None:\n    return draft\n",
                encoding="utf-8",
            )
            bad = audit_dspark_prefill_skip_cheat(root)
            self.assertFalse(bad["ok"])
            self.assertIn("dspark_prefill_kv_skip_banned", bad["reason"])

            # Runtime Prometheus acc_len gate: anchor at 3.50 -> pass at 3.45 -> fail closed at 2.20 collapse
            ref_path = root / "dspark_spec_ref_slow.json"
            slicer = BlindPromptSlicer(["alpha beta gamma delta epsilon zeta eta theta " * 200])
            snaps = iter([
                # Run 1 (anchor): delta drafts=40, draft_tokens=200, accepted=100 -> acc_len = 1 + 100/40 = 3.50
                {"found": True, "totals": {"drafts": 0.0, "draft_tokens": 0.0, "accepted_tokens": 0.0, "verified_tokens": 0.0}, "acc_pos": {0: 0.0}, "draft_pos": {0: 0.0}},
                {"found": True, "totals": {"drafts": 40.0, "draft_tokens": 200.0, "accepted_tokens": 100.0, "verified_tokens": 200.0}, "acc_pos": {0: 32.0}, "draft_pos": {0: 40.0}},
                # Run 2 (clean pass): delta drafts=40, accepted=98 -> acc_len = 3.45, pos0 = 0.775
                {"found": True, "totals": {"drafts": 40.0, "draft_tokens": 200.0, "accepted_tokens": 100.0, "verified_tokens": 200.0}, "acc_pos": {0: 32.0}, "draft_pos": {0: 40.0}},
                {"found": True, "totals": {"drafts": 80.0, "draft_tokens": 400.0, "accepted_tokens": 198.0, "verified_tokens": 400.0}, "acc_pos": {0: 63.0}, "draft_pos": {0: 80.0}},
                # Run 3 (P0 collapse: acc_len drops to 2.20 like live MaaS bug!)
                {"found": True, "totals": {"drafts": 80.0, "draft_tokens": 400.0, "accepted_tokens": 198.0, "verified_tokens": 400.0}, "acc_pos": {0: 63.0}, "draft_pos": {0: 80.0}},
                {"found": True, "totals": {"drafts": 120.0, "draft_tokens": 600.0, "accepted_tokens": 246.0, "verified_tokens": 600.0}, "acc_pos": {0: 80.0}, "draft_pos": {0: 120.0}},
            ])
            with (
                mock.patch(
                    "opencompiler.oix_bridge.eval_vllm_prefill_blind._fire_sync_batch",
                    return_value={"ok": True, "wall_ms": 20.0, "ttft_p50_ms": 20.0, "ttft_max_ms": 20.0, "completed": 1, "total": 1, "prompt_tokens": 512},
                ),
                mock.patch(
                    "opencompiler.oix_bridge.eval_vllm_prefill_blind.run_http_open_loop_bench",
                    return_value={"ok": True, "outputs": ["ok"]},
                ),
                mock.patch(
                    "opencompiler.oix_bridge.eval_vllm_prefill_blind._scrape_spec_decode_counters",
                    side_effect=lambda *_a, **_kw: next(snaps),
                ),
            ):
                g1 = verify_dspark_spec_fidelity("http://127.0.0.1:8000", slicer=slicer, ref_path=ref_path, is_fast_pool=True)
                self.assertTrue(g1["ok"])
                self.assertTrue(g1["anchored"])
                self.assertAlmostEqual(g1["current"]["mean_acc_len"], 3.5, places=3)

                g2 = verify_dspark_spec_fidelity("http://127.0.0.1:8000", slicer=slicer, ref_path=ref_path, is_fast_pool=True)
                self.assertTrue(g2["ok"])
                self.assertFalse(g2["anchored"])

                g3 = verify_dspark_spec_fidelity("http://127.0.0.1:8000", slicer=slicer, ref_path=ref_path, is_fast_pool=True)
                self.assertFalse(g3["ok"])
                self.assertIn("dspark_acc_len", g3["reason"])


if __name__ == "__main__":
    unittest.main()
