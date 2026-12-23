"""OpenCompiler x OpenInferX Convergence Bridge.

Grafts OpenCompiler's 3 core control-plane assets onto OpenInferX's vLLM/SGLang VMM execution plane:
1. `orchestrator.py`            -- Multi-`agy` Gemini Neon unattended orchestrator driving `lane-0..N` + `oix-submit` + `oix-worker`.
2. `plan_topology.py`           -- 0-GPU 4-layer physics Cost Model pruning invalid topologies before touching GPUs.
3. `eval_vllm_prefill_blind.py` -- Real MaaS 4-regime unaligned variable-length + prime-offset + 48K prefix-hit blind Prefill evaluator.
"""

from .plan_topology import plan_vllm_topologies

__all__ = ["plan_vllm_topologies"]
