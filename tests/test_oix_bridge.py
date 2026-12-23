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
    build_blind_eval_plan,
    evaluate_blind_prefill_matrix,
)
from opencompiler.oix_bridge.orchestrator import build_oix_lane_prompt, run_oix_campaign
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
            self.assertIn("--enable-ep-weight-filter", prompt)


if __name__ == "__main__":
    unittest.main()
