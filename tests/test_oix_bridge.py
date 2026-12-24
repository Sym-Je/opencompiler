"""Unit tests for the OpenCompiler x OpenInferX 3-asset convergence bridge."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from opencompiler.oix_bridge.eval_vllm_prefill_blind import (
    BlindPromptSlicer,
    DEFAULT_MAAS_PREFILL_REGIMES,
    build_blind_eval_plan,
    evaluate_blind_prefill_matrix,
    evaluate_spec_kv_counters,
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
        # 3 cold regimes x (2 warmups + 2 reps) + 1 cached regime x (1 prefix warm + 2 warmups + 2 reps) = 12 + 5 = 17 calls
        self.assertEqual(len(calls), 17)
        self.assertEqual(res["score_metric"], "ttft_max_ms")
        self.assertEqual(res["bench_max_tokens"], 2)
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
                model_name="GenericModel-X",
                hardware_desc="4xGPU",
                budget_minutes=720,
                bench_gpu_id=2,
                playbook_path=None,
                exp_name="generic-exp",
                hard_invariants=["Never enable --enable-ep-weight-filter"],
            )
            self.assertIn("CUDA_VISIBLE_DEVICES=2", prompt)
            self.assertIn("oix-submit", prompt)
            self.assertIn("eval_queue/done", prompt)
            self.assertIn("eval_queue/pool_status.json", prompt)
            self.assertNotIn("baseline_radar.json", prompt)
            self.assertIn("refs/oix/generic-exp/champion", prompt)
            self.assertIn("refs/oix/generic-exp/cand-<cand_id>", prompt)
            self.assertIn("git -C", prompt)
            self.assertIn("rebase refs/oix/generic-exp/champion", prompt)
            self.assertIn("NEVER run `git reset --hard`", prompt)
            self.assertIn("one clean, atomic Mode B commit", prompt)
            self.assertIn("Never bundle multiple unpromoted changes", prompt)
            self.assertNotIn("2+ orthogonal", prompt)
            self.assertIn("--enable-ep-weight-filter", prompt)
            # Framework prompt itself must be 100% model-agnostic (zero hardcoded DeepSeek/Engram/DSpark!)
            self.assertNotIn("deepseek_v41", prompt)
            self.assertNotIn("Engram", prompt)
            self.assertNotIn("DSpark", prompt)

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
            # Zero-overhead piggybacked Spec-KV gate: anchor 3.50 -> pass 3.45 -> fail closed on 2.20 P0 collapse
            ref_path = root / "dspark_spec_ref.json"
            b1 = {"found": True, "totals": {"drafts": 0.0, "draft_tokens": 0.0, "accepted_tokens": 0.0, "verified_tokens": 0.0}, "acc_pos": {0: 0.0}, "draft_pos": {0: 0.0}}
            a1 = {"found": True, "totals": {"drafts": 40.0, "draft_tokens": 200.0, "accepted_tokens": 100.0, "verified_tokens": 200.0}, "acc_pos": {0: 32.0}, "draft_pos": {0: 40.0}}
            g1 = evaluate_spec_kv_counters(b1, a1, ref_path=ref_path, allow_anchor=True)
            self.assertTrue(g1["ok"])
            self.assertTrue(g1["anchored"])
            self.assertAlmostEqual(g1["current"]["mean_acc_len"], 3.5, places=3)

            a2 = {"found": True, "totals": {"drafts": 80.0, "draft_tokens": 400.0, "accepted_tokens": 198.0, "verified_tokens": 400.0}, "acc_pos": {0: 63.0}, "draft_pos": {0: 80.0}}
            g2 = evaluate_spec_kv_counters(a1, a2, ref_path=ref_path, allow_anchor=False)
            self.assertTrue(g2["ok"])
            self.assertFalse(g2["anchored"])

            # Live MaaS P0 collapse (acc_len drops to 2.20) -> MUST fail closed
            a3 = {"found": True, "totals": {"drafts": 120.0, "draft_tokens": 600.0, "accepted_tokens": 246.0, "verified_tokens": 600.0}, "acc_pos": {0: 80.0}, "draft_pos": {0: 120.0}}
            g3 = evaluate_spec_kv_counters(a2, a3, ref_path=ref_path, allow_anchor=False)
            self.assertFalse(g3["ok"])
            self.assertIn("dspark_acc_len", g3["reason"])

            # Bypassed DSpark (0 drafts executed) -> MUST fail closed
            g4 = evaluate_spec_kv_counters(a3, a3, ref_path=ref_path, allow_anchor=False)
            self.assertFalse(g4["ok"])
            self.assertIn("dspark_no_drafts_executed", g4["reason"])

    def test_hot_patch_apc_reset_paired_baseline_and_rollback_fail_closed(self) -> None:
        import os
        import opencompiler.oix_bridge.eval_vllm_prefill_blind as ev_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exp_dir = root / "exp"
            (exp_dir / "artifacts").mkdir(parents=True)
            bdir = root / "bundle"
            bdir.mkdir()
            (bdir / "manifest.json").write_text(json.dumps({"entrypoint": "forward.py", "recapture_graphs": False}), encoding="utf-8")
            (bdir / "forward.py").write_text("def build(ctx): return None\n", encoding="utf-8")
            attached = root / "attached.json"
            attached.write_text(
                json.dumps({
                    "ok": True,
                    "inference_url": "http://127.0.0.1:8000",
                    "worker_rpc_urls": {"vllm-0": "http://127.0.0.1:18000"},
                }),
                encoding="utf-8",
            )
            res_json = root / "eval_metrics.json"

            # Case 1: Clean hot_patch -> swap -> APC reset -> eval -> rollback -> APC reset -> paired baseline (with jitter!)
            apc_resets: list[str] = []
            rpc_actions: list[str] = []
            jitter_flags: list[bool] = []

            def fake_rpc(_url, payload, **_kw):
                act = payload.get("action")
                rpc_actions.append(str(act))
                if act == "status":
                    return {"ok": True, "generation": 1, "retired": False, "active_candidate_id": None}
                if act in ("direct_swap", "restore_baseline", "timing_reset", "timing_snapshot", "audit_graphs", "inductor_radar"):
                    return {"ok": True, "generation": 2}
                return {"ok": True}

            matrix_lat = iter([140.0, 154.0])  # candidate=140ms, paired_baseline=154ms -> 1.10x!

            def fake_matrix(_url, **kw):
                jitter_flags.append(bool(kw.get("jitter_enabled")))
                ms = next(matrix_lat)
                return {"ok": True, "geomean_ms": ms, "geomean_cv_pct": 1.2, "regimes": {}}

            spec_iter = iter([
                {"found": True, "totals": {"drafts": 0.0, "draft_tokens": 0.0, "accepted_tokens": 0.0, "verified_tokens": 0.0}, "acc_pos": {0: 0.0}, "draft_pos": {0: 0.0}},
                {"found": True, "totals": {"drafts": 40.0, "draft_tokens": 200.0, "accepted_tokens": 100.0, "verified_tokens": 200.0}, "acc_pos": {0: 32.0}, "draft_pos": {0: 40.0}},
            ])
            env_patch = {
                "OIX_EXP_DIR": str(exp_dir),
                "OIX_CAND_ARTIFACT_DIR": str(root / "cand_art"),
                "OIX_EVAL_RESULT_JSON": str(res_json),
                "OIX_PD_ATTACHED_STARTUP_JSON": str(attached),
                "OIX_HOT_PATCH_BUNDLE_DIR": str(bdir),
                "OIX_HOT_PATCH_CAND_ID": "hp-test-1",
                "OIX_LAUNCH_ARGS_JSON": json.dumps({
                    "model_path": "/tmp/mock",
                    "speculative_config": {"method": "dspark", "num_speculative_tokens": 5},
                    "enable_long_ctx_kv_verify": False,
                    "prefill_length_jitter": 63,
                }),
            }
            with (
                mock.patch.dict(os.environ, env_patch, clear=False),
                mock.patch.object(ev_mod, "_post_worker_rpc", side_effect=fake_rpc),
                mock.patch.object(ev_mod, "_reset_vllm_prefix_cache", side_effect=lambda u: apc_resets.append(u) or {"ok": True}),
                mock.patch.object(ev_mod, "_scrape_spec_decode_counters", side_effect=lambda _u: next(spec_iter)),
                mock.patch.object(ev_mod, "run_http_open_loop_bench", return_value={"ok": True, "outputs": ["Prefill vs decode", "The answer is 1610", "def binary_search(arr, target): return -1", "NVLink switch provides full bisection bandwidth"]}),
                mock.patch.object(ev_mod, "run_http_teacher_forcing_probe", return_value={"ok": True, "logprobs": [-0.1, -0.2, -0.1, -0.1]}),
                mock.patch.object(ev_mod, "evaluate_blind_prefill_matrix", side_effect=fake_matrix),
                mock.patch("sys.argv", ["eval_vllm_prefill_blind.py"]),
            ):
                rc = ev_mod.main()
            self.assertEqual(rc, 0)
            out1 = json.loads(res_json.read_text(encoding="utf-8"))
            self.assertTrue(out1["ok"])
            self.assertFalse(out1["cluster_needs_restart"])
            self.assertEqual(len(apc_resets), 2)  # once after direct_swap, once after restore_baseline!
            self.assertEqual(jitter_flags, [True, True])  # paired baseline MUST match candidate jitter!
            self.assertAlmostEqual(out1["metrics"]["hot_patch"]["paired_same_process_speedup"], 1.1, places=3)

            # Case 2: restore_baseline fails -> MUST fail closed and set cluster_needs_restart=True!
            def fake_rpc_rb_fail(_url, payload, **_kw):
                act = payload.get("action")
                if act == "restore_baseline":
                    return {"ok": False, "retired": True, "error": "boom"}
                if act == "status":
                    return {"ok": True, "generation": 1, "retired": False, "active_candidate_id": None}
                return {"ok": True, "generation": 2}

            spec_iter2 = iter([
                {"found": True, "totals": {"drafts": 0.0, "draft_tokens": 0.0, "accepted_tokens": 0.0, "verified_tokens": 0.0}, "acc_pos": {0: 0.0}, "draft_pos": {0: 0.0}},
                {"found": True, "totals": {"drafts": 40.0, "draft_tokens": 200.0, "accepted_tokens": 100.0, "verified_tokens": 200.0}, "acc_pos": {0: 32.0}, "draft_pos": {0: 40.0}},
            ])
            with (
                mock.patch.dict(os.environ, env_patch, clear=False),
                mock.patch.object(ev_mod, "_post_worker_rpc", side_effect=fake_rpc_rb_fail),
                mock.patch.object(ev_mod, "_reset_vllm_prefix_cache", return_value={"ok": True}),
                mock.patch.object(ev_mod, "_scrape_spec_decode_counters", side_effect=lambda _u: next(spec_iter2)),
                mock.patch.object(ev_mod, "run_http_open_loop_bench", return_value={"ok": True, "outputs": ["Prefill vs decode", "The answer is 1610", "def binary_search(arr, target): return -1", "NVLink switch provides full bisection bandwidth"]}),
                mock.patch.object(ev_mod, "run_http_teacher_forcing_probe", return_value={"ok": True, "logprobs": [-0.1, -0.2, -0.1, -0.1]}),
                mock.patch.object(ev_mod, "evaluate_blind_prefill_matrix", return_value={"ok": True, "geomean_ms": 140.0, "geomean_cv_pct": 1.2, "regimes": {}}),
                mock.patch("sys.argv", ["eval_vllm_prefill_blind.py"]),
            ):
                rc2 = ev_mod.main()
            self.assertEqual(rc2, 1)
            out2 = json.loads(res_json.read_text(encoding="utf-8"))
            self.assertFalse(out2["ok"])
            self.assertTrue(out2["cluster_needs_restart"])
            self.assertIn("hot_patch_rollback_failed", out2["failure_reason"])

            # Verify model-agnostic prompt uses --patch-bundle-dir, dynamic champion ref, and no hardcoded model shortcuts
            p3 = build_oix_lane_prompt(
                worker_id="neon-lane-3",
                lane_name="lane-3",
                lane_dir=root,
                exp_dir=exp_dir,
                oix_root=Path("/gpfs/users/jixinpeng/OpenInferX"),
                engine_python="/opt/vllm-venv/bin/python3",
                model_name="AnyModel",
                hardware_desc="4xB300",
                budget_minutes=600,
                bench_gpu_id=None,
                playbook_path=None,
                exp_name="any-exp",
            )
            self.assertIn("--patch-bundle-dir", p3)
            self.assertIn("refs/oix/any-exp/champion", p3)
            self.assertNotIn("max_tokens=1", p3)
            self.assertNotIn("deepseek_v41", p3)

    def test_contender_only_agentx_holdout_gate(self) -> None:
        import opencompiler.oix_bridge.eval_vllm_prefill_blind as ev_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "traces"
            tdir.mkdir()
            # Synthesize authentic AgentX block-hash multi-turn trace (shared prefix blocks 10..13)
            (tdir / "t0.json").write_text(
                json.dumps({
                    "block_size": 64,
                    "requests": [
                        {"t": 0.0, "in": 256, "hash_ids": [10, 11, 12, 13]},
                        {"t": 1.0, "in": 320, "hash_ids": [10, 11, 12, 13, 14]},
                        {"t": 2.0, "in": 384, "hash_ids": [10, 11, 12, 13, 14, 15]},
                        {"t": 3.0, "in": 256, "hash_ids": [20, 21, 22, 23]},
                    ],
                }),
                encoding="utf-8",
            )
            slicer = BlindPromptSlicer(["alpha beta gamma delta epsilon zeta eta theta " * 200])
            prompts = ev_mod.load_holdout_prompts({"traces_dir": str(tdir), "num_requests": 4}, slicer=slicer)
            self.assertEqual(len(prompts), 4)
            # Request 1 is an exact prefix of Request 2 -> real multi-turn APC sharing preserved!
            self.assertTrue(prompts[1].startswith(prompts[0]))
            self.assertTrue(prompts[2].startswith(prompts[1]))
            self.assertFalse(prompts[3].startswith(prompts[0]))

            # Test holdout anchor (including independent holdout_dspark_ref.json!) -> pass -> fail closed on P99 & tight DSpark drop
            ref_path = root / "holdout_ref.json"
            dspark_ref = root / "holdout_dspark_ref.json"

            def _run(ttfts: list[float], acc_toks: float, pos0_acc: float) -> dict:
                spec_seq = iter([
                    {"found": True, "totals": {"drafts": 0.0, "draft_tokens": 0.0, "accepted_tokens": 0.0, "verified_tokens": 0.0}, "acc_pos": {0: 0.0}, "draft_pos": {0: 0.0}},
                    {"found": True, "totals": {"drafts": 400.0, "draft_tokens": 2000.0, "accepted_tokens": acc_toks, "verified_tokens": 2000.0}, "acc_pos": {0: pos0_acc}, "draft_pos": {0: 400.0}},
                ])
                with (
                    mock.patch.object(ev_mod, "_reset_vllm_prefix_cache", return_value={"ok": True}),
                    mock.patch.object(ev_mod, "_scrape_prefix_cache_counters", return_value={}),
                    mock.patch.object(ev_mod, "_scrape_spec_decode_counters", side_effect=lambda _u: next(spec_seq)),
                    mock.patch.object(
                        ev_mod,
                        "run_http_open_loop_bench",
                        return_value={"ok": True, "per_request": [{"ok": True, "ttft_ms": x} for x in ttfts]},
                    ),
                ):
                    return ev_mod.run_holdout_replay_gate(
                        "http://127.0.0.1:8000",
                        holdout_cfg={"traces_dir": str(tdir), "num_requests": 4, "concurrency": 2, "max_p50_regression_pct": 5.0, "max_p99_regression_pct": 8.0},
                        slicer=slicer,
                        ref_path=ref_path,
                        dspark_ref_path=dspark_ref,
                        has_spec_cfg=True,
                    )

            # 1. Anchor clean contender (p50=100, p99=200, acc_len=3.0, pos0=0.75)
            r_anchor = _run([90.0, 100.0, 110.0, 200.0], acc_toks=800.0, pos0_acc=300.0)
            self.assertTrue(r_anchor["ok"])
            self.assertTrue(r_anchor["anchored"])
            self.assertTrue(ref_path.is_file())

            # 2. Faster contender passes and ratchets holdout_ref downward
            r_win = _run([80.0, 90.0, 100.0, 180.0], acc_toks=796.0, pos0_acc=296.0)
            self.assertTrue(r_win["ok"])

            # 3. Tail P99 regresses badly (260ms vs 180ms ref) -> MUST fail closed!
            r_p99_fail = _run([85.0, 90.0, 105.0, 260.0], acc_toks=796.0, pos0_acc=296.0)
            self.assertFalse(r_p99_fail["ok"])
            self.assertIn("holdout_p99_regressed", r_p99_fail["reason"])

            # 4. Tight large-sample DSpark drop (acc_len=2.80, drop=0.20 > 0.14) -> MUST fail closed!
            r_spec_fail = _run([80.0, 88.0, 95.0, 175.0], acc_toks=720.0, pos0_acc=296.0)
            self.assertFalse(r_spec_fail["ok"])
            self.assertIn("holdout_dspark_acc_len_regressed", r_spec_fail["reason"])

    def test_blind_eval_cascade_early_stop_skips_matrix_and_rolls_back_hot_patch(self) -> None:
        """Cascade Early-Stop: golden accuracy failure skips 4-regime blind matrix & paired baseline while still rolling back hot_patch."""
        import opencompiler.oix_bridge.eval_vllm_prefill_blind as ev_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exp_dir = root / "exp"
            art_dir = exp_dir / "artifacts" / "cand-bad-acc"
            art_dir.mkdir(parents=True)
            result_json = art_dir / "eval_metrics.json"
            bundle_dir = root / "bundle"
            bundle_dir.mkdir()
            (bundle_dir / "manifest.json").write_text(json.dumps({"entrypoint": "patch.py"}), encoding="utf-8")
            (bundle_dir / "patch.py").write_text("def build(ctx): return None\n", encoding="utf-8")

            # Seed golden_ref & attached startup json for resident hot_patch cluster.
            (exp_dir / "artifacts" / "golden_ref_prod1.json").write_text(
                json.dumps({"outputs": ["correct output"], "logprobs": []}), encoding="utf-8"
            )
            attached = root / "attached.json"
            attached.write_text(
                json.dumps({
                    "ok": True,
                    "inference_url": "http://127.0.0.1:8000",
                    "worker_rpc_urls": {"vllm-0": "http://127.0.0.1:18000"},
                }),
                encoding="utf-8",
            )

            rpc_calls: list[dict] = []
            apc_resets = {"n": 0}
            matrix_calls = {"n": 0}
            long_kv_calls = {"n": 0}

            def _fake_rpc(_url, payload, **_kw):
                rpc_calls.append(dict(payload))
                if payload.get("action") == "status":
                    return {"ok": True, "generation": 1, "retired": False, "active_candidate_id": None}
                return {"ok": True, "generation": 2}

            env_patch = {
                "OIX_EXP_DIR": str(exp_dir),
                "OIX_CAND_ID": "cand-bad-acc",
                "OIX_CAND_ARTIFACT_DIR": str(art_dir),
                "OIX_EVAL_RESULT_JSON": str(result_json),
                "OIX_PD_ATTACHED_STARTUP_JSON": str(attached),
                "OIX_EVAL_POOL": "prod1",
                "OIX_EVAL_MODE": "hot_patch",
                "OIX_EVAL_SUITE": "core",
                "OIX_HOT_PATCH_BUNDLE_DIR": str(bundle_dir),
                "OIX_HOT_PATCH_CAND_ID": "cand-bad-acc",
                "OIX_LAUNCH_ARGS_JSON": json.dumps({"model_path": "/tmp/mock-model", "mode": "colocated"}),
            }
            with (
                mock.patch.dict(os.environ, env_patch, clear=False),
                mock.patch.object(ev_mod, "_post_worker_rpc", side_effect=_fake_rpc),
                mock.patch.object(ev_mod, "_reset_vllm_prefix_cache", side_effect=lambda *_a, **_k: apc_resets.__setitem__("n", apc_resets["n"] + 1) or {"ok": True}),
                mock.patch.object(ev_mod, "run_http_open_loop_bench", return_value={"ok": True, "outputs": ["corrupted garbage"]}),
                mock.patch.object(ev_mod, "run_http_teacher_forcing_probe", return_value={"ok": False, "logprobs": []}),
                mock.patch.object(ev_mod, "verify_sequence_accuracy_gate", return_value={"ok": False, "violations": ["exact_match=0.0"]}),
                mock.patch.object(ev_mod, "verify_long_context_kv_fidelity", side_effect=lambda *a, **k: long_kv_calls.__setitem__("n", long_kv_calls["n"] + 1) or {"ok": True}),
                mock.patch.object(ev_mod, "evaluate_blind_prefill_matrix", side_effect=lambda *a, **k: matrix_calls.__setitem__("n", matrix_calls["n"] + 1) or {"ok": True, "geomean_ms": 100.0}),
                mock.patch("sys.argv", ["eval_vllm_prefill_blind.py"]),
            ):
                rc = ev_mod.main()

            self.assertEqual(rc, 1)
            self.assertEqual(matrix_calls["n"], 0)  # Skipped BOTH 4-regime blind matrix AND paired baseline!
            self.assertEqual(long_kv_calls["n"], 0)  # Skipped long-context KV check!
            actions = [c.get("action") for c in rpc_calls]
            self.assertIn("direct_swap", actions)
            self.assertIn("restore_baseline", actions)  # Hot-patch MUST still roll back cleanly!
            self.assertGreaterEqual(apc_resets["n"], 2)  # Post-swap + post-rollback APC resets!

            out = json.loads(result_json.read_text(encoding="utf-8"))
            self.assertFalse(out["ok"])
            self.assertEqual(out["status"], "rejected")
            self.assertEqual(out["failure_reason"], "golden_sequence_accuracy_failed")
            self.assertTrue(out["metrics"]["prefill_blind_matrix"]["skipped"])
            self.assertTrue(out["metrics"]["hot_patch"]["rollback_ok"])
            self.assertIsNone(out["primary_metric_ms"])


if __name__ == "__main__":
    unittest.main()
