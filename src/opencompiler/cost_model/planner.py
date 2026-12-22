"""Paper-faithful 4-layer model-agnostic parallelism Cost Model (TKCC §4.3 + Appendix D).

Implements the exact multi-layer screening funnel from Together Compiler (arXiv:2611.14681):
  Layer 0 — Admissible Search Space (Appendix D, p.33):
      Enumerates all structurally valid single-node `(N, TP_attn, DP_attn, EP_moe, TP_moe)`
      parallelism topologies up to `max_gpus` (pure TP, hybrid MoE EP×TP, hybrid DP-Attention).
  Layer 1 — Physical & SLA Hard Pruning (§4.3 Step 2 + Appendix D.1 Eq. 12-13):
      Parses any HF `config.json` (GQA, MLA absorbed/unabsorbed, sliding window W, per-layer
      KV compression r_L, sparse top-s + Indexer, cross-layer KV/index sharing, MoE, FP8/BF16)
      and prunes configs that violate HBM capacity (`C_memory < 1`) or SLA feasibility
      (`C_speed < 1` under TTFT / per-user Decode TPS SLAs).
  Layer 2 — Tier-1 Theoretical Ceiling Screening (§4.3 Step 3a + Appendix D.3 Eq. 15):
      Evaluates Layer-1 survivors using datasheet specs + switch link model (optimistic ceiling)
      with exact Appendix D.2 discrete-CDF MoE straggler imbalance `E[max_j A_j]` / `E[max_j Z_j]`,
      filtering out hardware-dominated topologies while preserving high-ceiling candidates.
  Layer 3 — Tier-2 Measured Micro/Collective Calibration & Top-k Selection (§4.3 Step 3a + Fig 4b + Eq. 14):
      Re-scores Tier-1 survivors using measured HBM BW, GEMM TFLOP/s, and measured collective
      latency/BW curves (log-log interpolated or library-fitted `alpha + S*phi(n)/BW_su`),
      exposing per-call collective latency penalties missed by spec sheets, applying Appendix D
      epsilon-tie-break (prefer fewest chips), and outputting ranked Top-k configs.
  Layer 4 — Tier-3 E2E Baseline Software-Immaturity Gap (`attach_tier3_e2e`):
      Compares real engine E2E measurements against Tier-2 hardware floor to quantify software
      optimization headroom for each Top-k config before continual compilation.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Hardware parameter tiers (Appendix D.4: theoretical -> measured_micro -> vendor_library)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HardwareSpec:
    name: str
    tier: str  # "theoretical" | "measured_micro" | "vendor_library"
    hbm_gb: float
    hbm_bw_gbps: float
    bf16_tflops: float
    fp8_tflops: float
    nvlink_bw_gbps: float  # unidirectional scale-up BW per chip
    scale_up_domain: int = 8
    topology: str = "switch"  # "switch" | "full_mesh" | "torus"
    hop_lat_us: float = 0.8
    # Library-fit collective params (Eq. 14): T_comm = alpha + S * phi(n) / BW_su
    allreduce_lat_us: float = 0.0
    alltoall_lat_us: float = 0.0
    allgather_lat_us: float = 0.0
    launch_overhead_us_per_layer: float = 0.0
    # Optional log-log interpolated measured collective curves: {"allreduce": [[bytes, us], ...], ...}
    collective_curves: dict[str, list[list[float]]] = field(default_factory=dict)


def b300_theoretical_spec() -> HardwareSpec:
    """Tier-1 theoretical datasheet ceiling for NVIDIA B300 SXM6 AC (SM103, NVSwitch 5)."""
    return HardwareSpec(
        name="NVIDIA-B300-SXM6-AC",
        tier="theoretical",
        hbm_gb=267.69,
        hbm_bw_gbps=8000.0,
        bf16_tflops=2250.0,
        fp8_tflops=4500.0,
        nvlink_bw_gbps=900.0,
        scale_up_domain=8,
        topology="switch",
        hop_lat_us=0.7,
        allreduce_lat_us=0.0,
        alltoall_lat_us=0.0,
        allgather_lat_us=0.0,
        launch_overhead_us_per_layer=0.0,
    )


def b300_measured_spec() -> HardwareSpec:
    """Tier-2 measured micro/library baseline for NVIDIA B300 SXM6 AC (SM103)."""
    return HardwareSpec(
        name="NVIDIA-B300-SXM6-AC",
        tier="measured_micro",
        hbm_gb=267.69,
        hbm_bw_gbps=6318.0,
        bf16_tflops=1451.0,
        fp8_tflops=2902.0,
        nvlink_bw_gbps=760.0,
        scale_up_domain=8,
        topology="switch",
        hop_lat_us=1.2,
        allreduce_lat_us=5.8,
        alltoall_lat_us=11.5,
        allgather_lat_us=5.0,
        launch_overhead_us_per_layer=16.0,
    )


def load_hardware_spec(path: str | Path) -> HardwareSpec:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    allowed = {f.name for f in HardwareSpec.__dataclass_fields__.values()}
    return HardwareSpec(**{k: v for k, v in raw.items() if k in allowed})


# ---------------------------------------------------------------------------
# Model-agnostic HF Architecture Parser (Appendix D.1 & D.2)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_type: str
    attn_family: str  # "gqa" | "mla"
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    qk_rope_head_dim: int
    kv_lora_rank: int
    o_groups: int
    intermediate_size: int
    n_routed_experts: int
    top_k: int
    n_shared_experts: int
    moe_intermediate_size: int
    weight_bytes_per_param: float
    kv_bytes_per_elem: float
    # Appendix D.1 key restrictions & sharing
    sliding_window: int  # 0 means no window
    compress_ratios: tuple[int, ...]  # per-layer r (0 = window-only, 1 = uncompressed, 2 = 2:1)
    sparse_topk: int  # s (0 = dense)
    index_n_heads: int
    index_head_dim: int
    index_cand_tokens: int  # N_cand * r cap for indexer shortlist (0 = full context)
    n_kv_owned_layers: int
    n_index_owned_layers: int
    # Weight footprints (GB)
    total_weights_gb: float
    attn_weights_gb: float
    moe_weights_gb: float
    sharded_extra_gb: float  # TP-sharded auxiliary tables (e.g. vocab/engram)
    replicated_small_gb: float  # norms/routers/small projections
    offloadable_aux_gb: float = 0.0  # Host-offloadable lookup tables (e.g. Engram)
    offload_bytes_per_token: float = 0.0  # Per-token host->GPU bytes when aux tables are offloaded
    supports_dp_attention: bool = False


def model_spec_from_hf_config(
    model_path: str | Path,
    *,
    offload_aux_cpu: bool = False,
) -> ModelSpec:
    """Auto-parse any HF `config.json` + disk safetensors size with zero model hardcoding."""
    mpath = Path(model_path).expanduser().resolve()
    cfg = json.loads((mpath / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    qcfg = cfg.get("quantization_config") or tc.get("quantization_config") or {}
    qmethod = str(qcfg.get("quant_method") or "").lower()
    exp_dtype = str(qcfg.get("expert_dtype") or "").lower()
    w_bytes = 1.0 if "fp8" in qmethod else (0.5 if "fp4" in qmethod or "int4" in qmethod else 2.0)
    exp_w_bytes = 0.53125 if ("fp4" in exp_dtype or "int4" in exp_dtype) else w_bytes

    n_layers = int(tc.get("num_hidden_layers") or tc.get("num_layers") or tc.get("n_layer"))
    h = int(tc["hidden_size"])
    n_heads = int(tc["num_attention_heads"])
    n_kv = int(tc.get("num_key_value_heads") or n_heads)
    head_dim = int(tc.get("head_dim") or (h // max(1, n_heads)))
    qk_rope = int(tc.get("qk_rope_head_dim") or 0)
    q_lora = int(tc.get("q_lora_rank") or 0)
    kv_lora = int(tc.get("kv_lora_rank") or (head_dim if (q_lora > 0 and n_kv == 1) else 0))
    o_groups = int(tc.get("o_groups") or 0)
    is_mla = (q_lora > 0) or (kv_lora > 0)
    attn_family = "mla" if is_mla else "gqa"

    inter = int(tc.get("intermediate_size") or (4 * h))
    n_exp = int(tc.get("n_routed_experts") or tc.get("num_experts") or tc.get("num_local_experts") or 0)
    top_k = int(tc.get("num_experts_per_tok") or tc.get("top_k") or (1 if n_exp else 0))
    n_shared = int(tc.get("n_shared_experts") or 0)
    moe_inter = int(tc.get("moe_intermediate_size") or inter)

    # Appendix D.1 key restrictions & cross-layer KV/index ownership
    sliding_window = int(tc.get("sliding_window") or 0)
    raw_cr = tc.get("compress_ratios")
    if isinstance(raw_cr, list) and len(raw_cr) >= n_layers:
        compress_ratios = tuple(int(x) for x in raw_cr[:n_layers])
    else:
        compress_ratios = tuple(1 for _ in range(n_layers))

    sparse_topk = int(tc.get("index_topk") or 0)
    index_n_heads = int(tc.get("index_n_heads") or 0)
    index_head_dim = int(tc.get("index_head_dim") or 0)
    cand_blocks = int(tc.get("candidate_topk_blocks") or 0)
    cand_blk_sz = int(tc.get("candidate_block_size") or 1)
    index_cand_tokens = cand_blocks * cand_blk_sz if cand_blocks > 0 else 0

    kv_src = tc.get("kv_source_layer_ids")
    n_kv_owned = len(kv_src) if isinstance(kv_src, list) and kv_src else n_layers
    idx_src = tc.get("index_source_layer_ids")
    n_idx_owned = len(idx_src) if isinstance(idx_src, list) and idx_src else (n_layers if sparse_topk > 0 else 0)

    # Weight breakdown reconciled with actual disk safetensors
    if is_mla:
        o_lora = int(tc.get("o_lora_rank") or 0)
        q_params = (h * q_lora + q_lora * n_heads * (head_dim + qk_rope)) if q_lora > 0 else (h * n_heads * head_dim)
        kv_params = h * (kv_lora + qk_rope)
        o_params = (n_heads * head_dim * o_lora + o_lora * h) if o_lora > 0 else (n_heads * head_dim * h)
        idx_params = (h * index_n_heads * index_head_dim + h * index_head_dim) if index_n_heads > 0 else 0
        attn_params_layer = q_params + kv_params + o_params + idx_params
    else:
        attn_params_layer = h * (n_heads + 2 * n_kv) * head_dim + n_heads * head_dim * h

    attn_gb = (n_layers * attn_params_layer * w_bytes) / 1e9
    if n_exp > 0:
        moe_gb = (n_layers * n_exp * (3.0 * h * moe_inter) * exp_w_bytes) / 1e9
        shared_gb = (n_layers * n_shared * (3.0 * h * moe_inter) * w_bytes) / 1e9
    else:
        moe_gb = 0.0
        shared_gb = (n_layers * (3.0 * h * inter) * w_bytes) / 1e9

    vocab = int(tc.get("vocab_size") or 128000)
    embed_gb = (2.0 * vocab * h * 2.0) / 1e9
    # Large auxiliary embedding tables (e.g. Engram) can be TP-sharded on GPU or offloaded to host RAM
    engram_rows = tc.get("engram_num_embeddings") or []
    engram_dim = int(tc.get("engram_head_dim") or 0)
    engram_quant = str(qcfg.get("engram_embed_quant") or ("fp8" if "fp8" in qmethod else "bf16")).lower()
    engram_row_bytes = (
        (engram_dim // 2 + engram_dim // 32)
        if "fp4" in engram_quant
        else ((engram_dim + engram_dim // 32) if "fp8" in engram_quant else (engram_dim * 2))
    )
    engram_gb = (sum(int(r) for r in engram_rows) * engram_row_bytes) / 1e9 if engram_rows and engram_dim else 0.0
    engram_n_layers = len(engram_rows)
    engram_n_heads = int(tc.get("engram_n_heads") or 0)
    engram_max_ngram = int(tc.get("engram_max_ngram_size") or 0)
    offload_b_per_tok = (
        float(engram_n_layers * max(1, engram_max_ngram - 1) * engram_n_heads * engram_row_bytes)
        if (offload_aux_cpu and engram_gb > 0 and engram_n_heads > 0)
        else 0.0
    )

    analytical_gb = attn_gb + moe_gb + shared_gb + embed_gb + engram_gb
    shards = list(mpath.glob("*.safetensors"))
    # Trust actual safetensors size on disk when present (exact for FP8/FP4/Engram mixed precision!)
    disk_total_gb = (sum(s.stat().st_size for s in shards) / 1e9) if shards else analytical_gb
    offloaded_gb = min(engram_gb, disk_total_gb * 0.6) if offload_aux_cpu else 0.0
    total_gb = max(1.0, disk_total_gb - offloaded_gb)

    # Residual GPU bytes beyond attn+moe: split into TP-sharded (shared MLP, vocab, GPU aux) vs small replicated
    # Include ~10% HBM alignment/padding overhead for FP4 MoE & streaming dequantized projections
    pad_overhead_gb = (moe_gb * 0.12) if ("fp4" in exp_dtype) else 0.0
    residual_gb = max(0.0, total_gb - attn_gb - moe_gb) + pad_overhead_gb
    replicated_small_gb = min(residual_gb, max(0.2, n_layers * h * 24.0 * 2.0 / 1e9))
    sharded_extra_gb = max(0.0, residual_gb - replicated_small_gb)

    mtype = str(cfg.get("model_type") or tc.get("model_type") or "unknown")
    supports_dp_attn = is_mla or ("deepseek" in mtype.lower())

    return ModelSpec(
        name=mpath.name,
        model_type=mtype,
        attn_family=attn_family,
        num_layers=n_layers,
        hidden_size=h,
        num_attention_heads=n_heads,
        num_kv_heads=n_kv,
        head_dim=head_dim,
        qk_rope_head_dim=qk_rope,
        kv_lora_rank=kv_lora,
        o_groups=o_groups,
        intermediate_size=inter,
        n_routed_experts=n_exp,
        top_k=top_k,
        n_shared_experts=n_shared,
        moe_intermediate_size=moe_inter,
        weight_bytes_per_param=w_bytes,
        kv_bytes_per_elem=2.0,  # BF16 KV cache default
        sliding_window=sliding_window,
        compress_ratios=compress_ratios,
        sparse_topk=sparse_topk,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        index_cand_tokens=index_cand_tokens,
        n_kv_owned_layers=n_kv_owned,
        n_index_owned_layers=n_idx_owned,
        total_weights_gb=round(total_gb, 2),
        attn_weights_gb=round(attn_gb, 2),
        moe_weights_gb=round(moe_gb, 2),
        sharded_extra_gb=round(sharded_extra_gb, 2),
        replicated_small_gb=round(replicated_small_gb, 2),
        offloadable_aux_gb=round(offloaded_gb, 2),
        offload_bytes_per_token=round(offload_b_per_tok, 1),
        supports_dp_attention=supports_dp_attn,
    )


# ---------------------------------------------------------------------------
# Layer 0: Admissible Parallelism Search Space (Appendix D, p.33)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParallelConfig:
    gpus: int  # N
    tp_size: int  # N (replica TP domain in SGLang)
    attn_tp_size: int  # TP_attn = N / DP_attn
    dp_size: int  # DP_attn (1 when disabled)
    ep_size: int  # EP_MoE (1 for pure MoE-TP; divides E and N for EP / hybrid EP×TP)
    moe_tp_size: int  # TP_MoE = N / EP_MoE
    enable_dp_attention: bool = False

    @property
    def label(self) -> str:
        parts = [f"tp{self.tp_size}"]
        if self.ep_size > 1:
            parts.append(f"ep{self.ep_size}")
        if self.enable_dp_attention and self.dp_size > 1:
            parts.append(f"dp{self.dp_size}")
        return "_".join(parts)

    def sglang_cli_flags(self) -> list[str]:
        flags = ["--tp-size", str(self.tp_size)]
        if self.ep_size > 1:
            flags += ["--ep-size", str(self.ep_size)]
        if self.enable_dp_attention and self.dp_size > 1:
            flags += ["--enable-dp-attention", "--dp-size", str(self.dp_size)]
        return flags


def admissible_configs(model: ModelSpec, *, max_gpus: int = 8) -> list[ParallelConfig]:
    """Layer 0: Enumerate all structurally admissible single-node SGLang schemes (Appendix D, p.33)."""
    out: list[ParallelConfig] = []
    seen: set[tuple[int, int, int, int, bool]] = set()
    gpu_counts = [g for g in (1, 2, 4, 8, 16) if g <= max_gpus]
    for n in gpu_counts:
        # Admissible Attention DP splits: DP in {1, 2, 4, ..., N} where TP_attn = N / DP divides H (and o_groups)
        dp_choices = [1]
        if model.supports_dp_attention and n > 1:
            dp_choices = [d for d in (1, 2, 4, 8, 16) if d <= n and n % d == 0]
        # Admissible MoE EP splits: EP=1 (MoE-TP) + all EP | N and EP | E where TP_MoE = N/EP divides moe_inter
        ep_choices = [1]
        if model.n_routed_experts > 0 and n > 1:
            for ep in (2, 4, 8, 16):
                if ep <= n and n % ep == 0 and model.n_routed_experts % ep == 0:
                    moe_tp = n // ep
                    if model.moe_intermediate_size % moe_tp == 0:
                        ep_choices.append(ep)
        for dp in dp_choices:
            attn_tp = n // dp
            if model.num_attention_heads % attn_tp != 0:
                continue
            if model.o_groups > 0 and model.o_groups % attn_tp != 0:
                continue
            enable_dpa = dp > 1
            for ep in ep_choices:
                moe_tp = n // ep
                if model.n_routed_experts > 0 and model.moe_intermediate_size % moe_tp != 0:
                    continue
                if model.n_routed_experts == 0 and model.intermediate_size % n != 0:
                    continue
                # In SGLang, DP-Attention pairs cleanly with EP or pure TP; keep full admissible grid
                key = (n, attn_tp, dp, ep, enable_dpa)
                if key not in seen:
                    seen.add(key)
                    out.append(
                        ParallelConfig(
                            gpus=n,
                            tp_size=n,
                            attn_tp_size=attn_tp,
                            dp_size=dp,
                            ep_size=ep,
                            moe_tp_size=moe_tp,
                            enable_dp_attention=enable_dpa,
                        )
                    )
    return out


# ---------------------------------------------------------------------------
# Appendix D.1 Attention FLOPs + KV Stored/Read (Eq. 7–13)
# ---------------------------------------------------------------------------

def _qk_pairs(q: int, c: int, m: int) -> float:
    """Eq. 7-8: causal query-key pairs for q new tokens after c cached tokens with key cap m."""
    if q <= 0 or m <= 0:
        return 0.0
    u = max(0, min(q, m - c - 1))
    return u * c + (u * (u + 1)) / 2.0 + (q - u) * m


def _attention_kv_and_flops(
    model: ModelSpec,
    *,
    q_tokens: int,
    cached_tokens: int,
    is_decode: bool,
) -> tuple[float, float, float]:
    """Compute (total_kv_stored_bytes_per_req, total_kv_read_bytes_per_seq, total_attn_flops_per_seq).

    Implements Appendix D.1 Eq. 7–13 across all layers (window W, compression r_L, sparse top-s, indexer).
    """
    n_ctx = cached_tokens + q_tokens
    if model.attn_family == "mla":
        w_kv = model.kv_lora_rank + model.qk_rope_head_dim
        # Absorbed in decode (d_qk = d_c + d_r, d_v = d_c); unabsorbed in prefill (d_qk = head_dim + d_r, d_v = head_dim)
        d_qk = (model.kv_lora_rank + model.qk_rope_head_dim) if is_decode else (model.head_dim + model.qk_rope_head_dim)
        d_v = model.kv_lora_rank if is_decode else model.head_dim
    else:
        w_kv = model.num_kv_heads * (2 * model.head_dim)
        d_qk = model.head_dim
        d_v = model.head_dim

    b_kv = model.kv_bytes_per_elem
    W = model.sliding_window
    s = model.sparse_topk
    d_idx = model.index_head_dim if s > 0 else 0

    stored_kv_layers = 0.0
    stored_idx_layers = 0.0
    total_read_bytes = 0.0
    total_flops = 0.0

    for r in model.compress_ratios:
        n_win = min(n_ctx, W) if W > 0 else 0
        if r == 0:
            # Window-only layer
            n_kv = 0
            p_layer = _qk_pairs(q_tokens, cached_tokens, W) if W > 0 else _qk_pairs(q_tokens, cached_tokens, n_ctx)
            read_l = b_kv * n_win * w_kv
            idx_flops = 0.0
        else:
            n_kv = math.ceil(n_ctx / r)
            p_win = _qk_pairs(q_tokens, cached_tokens, W) if W > 0 else 0.0
            cap_lr = (s * r) if s > 0 else n_ctx
            p_lr = _qk_pairs(q_tokens, cached_tokens, cap_lr) / float(r)
            p_layer = p_win + p_lr
            attended_kv = min(n_kv, s) if s > 0 else n_kv
            read_l = b_kv * (n_win + attended_kv) * w_kv
            if s > 0 and model.index_n_heads > 0:
                n_cand = min(n_kv, math.ceil(model.index_cand_tokens / r)) if model.index_cand_tokens > 0 else n_kv
                read_l += b_kv * n_cand * d_idx
                p_idx = _qk_pairs(q_tokens, cached_tokens, n_cand * r) / float(r)
                idx_flops = 2.0 * p_idx * model.index_n_heads * d_idx
            else:
                idx_flops = 0.0

        stored_kv_layers += b_kv * (n_win + n_kv) * w_kv
        if r > 0 and s > 0:
            stored_idx_layers += b_kv * n_kv * d_idx
        total_read_bytes += read_l
        total_flops += (2.0 * p_layer * model.num_attention_heads * (d_qk + d_v)) + idx_flops

    # Cross-layer KV/Index ownership sharing (Appendix D.1 p.36: only owning layers allocate KV/index memory)
    kv_own_ratio = model.n_kv_owned_layers / max(1, model.num_layers)
    idx_own_ratio = model.n_index_owned_layers / max(1, model.num_layers)
    total_stored_bytes = stored_kv_layers * kv_own_ratio + stored_idx_layers * idx_own_ratio
    return total_stored_bytes, total_read_bytes, total_flops


# ---------------------------------------------------------------------------
# Appendix D.2 Exact Discrete-CDF MoE Expert Imbalance
# ---------------------------------------------------------------------------

def _zipf_routing_probs(n_experts: int, top_k: int, alpha: float = 0.65) -> list[float]:
    """Appendix D.2: pi_(i) = min(1, c / i^a) with sum_i pi_(i) = k."""
    if n_experts <= 0 or top_k <= 0:
        return []
    if alpha <= 0.0:
        p = min(1.0, top_k / float(n_experts))
        return [p] * n_experts
    weights = [1.0 / ((i + 1) ** alpha) for i in range(n_experts)]
    # Binary search scale c so sum_i min(1, c * w_i) == top_k
    lo, hi = 0.0, float(top_k) * n_experts
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        s = sum(min(1.0, mid * w) for w in weights)
        if s < top_k:
            lo = mid
        else:
            hi = mid
    c = 0.5 * (lo + hi)
    return [min(1.0, c * w) for w in weights]


def _binomial_cdf(n: int, p: float) -> list[float]:
    """Exact discrete Binomial(n, p) CDF F(0..n) in O(n) via log-safe recurrence."""
    if n <= 0 or p <= 0.0:
        return [1.0] * (n + 1)
    if p >= 1.0:
        return [0.0] * n + [1.0]
    pmf = [0.0] * (n + 1)
    # Start near mode to prevent underflow for large n
    mode = int((n + 1) * p)
    log_mode = math.lgamma(n + 1) - math.lgamma(mode + 1) - math.lgamma(n - mode + 1) + mode * math.log(p) + (n - mode) * math.log(1.0 - p)
    pmf[mode] = math.exp(max(-700.0, log_mode))
    ratio_up = p / (1.0 - p)
    for k in range(mode, n):
        pmf[k + 1] = pmf[k] * ((n - k) / (k + 1)) * ratio_up
        if pmf[k + 1] < 1e-18:
            break
    ratio_dn = (1.0 - p) / p
    for k in range(mode, 0, -1):
        pmf[k - 1] = pmf[k] * (k / (n - k + 1)) * ratio_dn
        if pmf[k - 1] < 1e-18:
            break
    total = sum(pmf) or 1.0
    cdf: list[float] = []
    acc = 0.0
    for v in pmf:
        acc += v / total
        cdf.append(min(1.0, acc))
    return cdf


def _poisson_binomial_cdf(probs: list[float]) -> list[float]:
    """Exact CDF of sum of independent Bernoulli(R_e) variables over a rank's experts."""
    m = len(probs)
    dp = [0.0] * (m + 1)
    dp[0] = 1.0
    for r in probs:
        if r <= 0.0:
            continue
        if r >= 1.0:
            for k in range(m, 0, -1):
                dp[k] = dp[k - 1]
            dp[0] = 0.0
            continue
        one_m = 1.0 - r
        for k in range(m, 0, -1):
            dp[k] = dp[k] * one_m + dp[k - 1] * r
        dp[0] *= one_m
    cdf: list[float] = []
    acc = 0.0
    for v in dp:
        acc += v
        cdf.append(min(1.0, acc))
    return cdf


def _expected_max_from_cdfs(cdfs: list[list[float]]) -> float:
    """Exact Appendix D.2 formula: E[max_j X_j] = sum_{x>=0} (1 - prod_j F_j(x))."""
    if not cdfs:
        return 0.0
    max_x = max(len(c) for c in cdfs)
    ev = 0.0
    for x in range(max_x):
        prod = 1.0
        for c in cdfs:
            prod *= c[x] if x < len(c) else 1.0
        tail = 1.0 - prod
        if tail <= 1e-12 and x > 0:
            break
        ev += tail
    return ev


@functools.lru_cache(maxsize=2048)
def _expected_max_experts_cached(n_experts: int, top_k: int, ep_size: int, batch_size: int, zipf_alpha: float) -> tuple[float, float]:
    pi = _zipf_routing_probs(n_experts, top_k, alpha=zipf_alpha)
    if ep_size <= 1:
        ez = sum(1.0 - (1.0 - p) ** max(1, batch_size) for p in pi)
        return float(batch_size * top_k), ez
    per_rank = n_experts // ep_size
    n_pairs = batch_size * top_k
    a_cdfs: list[list[float]] = []
    z_cdfs: list[list[float]] = []
    for r in range(ep_size):
        sl = pi[r * per_rank : (r + 1) * per_rank]
        fj = min(1.0, sum(sl) / max(1e-9, float(top_k)))
        a_cdfs.append(_binomial_cdf(n_pairs, fj))
        re_list = [1.0 - (1.0 - p) ** max(1, batch_size) for p in sl]
        z_cdfs.append(_poisson_binomial_cdf(re_list))
    return _expected_max_from_cdfs(a_cdfs), _expected_max_from_cdfs(z_cdfs)


def expected_max_experts_per_rank(
    n_experts: int,
    top_k: int,
    ep_size: int,
    batch_size: int,
    *,
    zipf_alpha: float = 0.65,
    empirical_pi: list[float] | None = None,
) -> tuple[float, float]:
    """Exact Appendix D.2 `(E[max_j A_j], E[max_j Z_j])` across EP ranks."""
    if n_experts <= 0 or top_k <= 0:
        return 0.0, 0.0
    if empirical_pi is None:
        return _expected_max_experts_cached(n_experts, top_k, ep_size, batch_size, zipf_alpha)
    pi = list(empirical_pi)
    if ep_size <= 1:
        ez = sum(1.0 - (1.0 - p) ** max(1, batch_size) for p in pi)
        return float(batch_size * top_k), ez
    per_rank = n_experts // ep_size
    n_pairs = batch_size * top_k
    a_cdfs: list[list[float]] = []
    z_cdfs: list[list[float]] = []
    for r in range(ep_size):
        sl = pi[r * per_rank : (r + 1) * per_rank]
        fj = min(1.0, sum(sl) / max(1e-9, float(top_k)))
        a_cdfs.append(_binomial_cdf(n_pairs, fj))
        re_list = [1.0 - (1.0 - p) ** max(1, batch_size) for p in sl]
        z_cdfs.append(_poisson_binomial_cdf(re_list))
    return _expected_max_from_cdfs(a_cdfs), _expected_max_from_cdfs(z_cdfs)


# ---------------------------------------------------------------------------
# Appendix D.3 Collective Communication (Measured curves / Eq. 14 / Eq. 15)
# ---------------------------------------------------------------------------

def _interp_loglog_us(curve: list[list[float]], msg_bytes: float) -> float:
    """Log-log interpolation of measured collective curve; constant below smallest measured size."""
    pts = sorted(curve, key=lambda p: p[0])
    if not pts:
        return 0.0
    if msg_bytes <= pts[0][0]:
        return float(pts[0][1])
    if msg_bytes >= pts[-1][0]:
        # Extrapolate using last segment slope
        if len(pts) >= 2 and pts[-1][0] > pts[-2][0]:
            bw = (pts[-1][0] - pts[-2][0]) / max(1e-9, pts[-1][1] - pts[-2][1])
            return float(pts[-1][1] + (msg_bytes - pts[-1][0]) / max(1e-9, bw))
        return float(pts[-1][1])
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= msg_bytes <= x1:
            t = (math.log(max(1.0, msg_bytes)) - math.log(max(1.0, x0))) / max(1e-9, math.log(max(1.0, x1)) - math.log(max(1.0, x0)))
            return math.exp(math.log(max(1e-6, y0)) * (1.0 - t) + math.log(max(1e-6, y1)) * t)
    return float(pts[-1][1])


def collective_time_us(hw: HardwareSpec, kind: str, n_chips: int, msg_bytes: float) -> float:
    """Appendix D.3: time one collective via (1) measured curve, (2) library fit Eq. 14, or (3) link model Eq. 15."""
    if n_chips <= 1 or msg_bytes <= 0:
        return 0.0
    # 1. Measured curves (highest fidelity)
    if hw.collective_curves and kind in hw.collective_curves and hw.collective_curves[kind]:
        base = _interp_loglog_us(hw.collective_curves[kind], msg_bytes)
        # Scale smoothly if curve was measured at scale_up_domain and n_chips differs
        phi_n = (2.0 * (n_chips - 1) / n_chips) if kind == "allreduce" else ((n_chips - 1) / n_chips)
        phi_dom = (2.0 * (hw.scale_up_domain - 1) / hw.scale_up_domain) if kind == "allreduce" else ((hw.scale_up_domain - 1) / hw.scale_up_domain)
        return base * (phi_n / max(1e-9, phi_dom))

    # 3. Theoretical link model (Eq. 15, spec-sheet only — ignores per-call software latency!)
    if hw.tier == "theoretical":
        if hw.topology == "switch":
            hops = 1.0
            s_link = msg_bytes * (2.0 - 1.0 / n_chips if kind == "allreduce" else (n_chips - 1.0) / n_chips)
            bw_link = hw.nvlink_bw_gbps * 1e3  # bytes/us
        else:
            hops = max(1.0, math.log2(n_chips))
            s_link = msg_bytes * ((n_chips - 1.0) / n_chips)
            bw_link = (hw.nvlink_bw_gbps / max(1, hw.scale_up_domain - 1)) * max(1, n_chips - 1) * 1e3
        return hops * hw.hop_lat_us + s_link / max(1e-9, bw_link)

    # 2. Library fit (Eq. 14): alpha + S * phi(n) / BW_su
    if kind == "allreduce":
        alpha = hw.allreduce_lat_us
        phi = 2.0 * (n_chips - 1.0) / n_chips
    elif kind == "alltoall":
        alpha = hw.alltoall_lat_us
        phi = (n_chips - 1.0) / n_chips
    else:
        alpha = hw.allgather_lat_us
        phi = (n_chips - 1.0) / n_chips
    return alpha + (msg_bytes * phi) / (hw.nvlink_bw_gbps * 1e3)


# ---------------------------------------------------------------------------
# Forward-Pass Estimator + Eq. 1-6 TPM & Joint Score
# ---------------------------------------------------------------------------

def _decode_step_ms(
    hw: HardwareSpec,
    model: ModelSpec,
    cfg: ParallelConfig,
    batch_size: int,
    *,
    context_len: int,
    zipf_alpha: float = 0.65,
    empirical_pi: list[float] | None = None,
) -> float:
    """Eq. 1: T_pass^decode = sum_L [max(T_c^L, D^L / BW_HBM) + sum_i T_comm^{L,i}]."""
    local_bs = max(1.0, batch_size / float(cfg.dp_size)) if cfg.enable_dp_attention else float(batch_size)
    tflops = hw.fp8_tflops if model.weight_bytes_per_param <= 1.0 else hw.bf16_tflops

    _, kv_read_all_layers, attn_qk_flops_all = _attention_kv_and_flops(
        model, q_tokens=1, cached_tokens=context_len, is_decode=True
    )
    kv_shard_div = 1 if (cfg.enable_dp_attention or model.attn_family == "mla") else min(cfg.attn_tp_size, max(1, model.num_kv_heads))
    attn_w_layer = (model.attn_weights_gb * 1e9) / max(1, model.num_layers)
    attn_proj_flops_layer = local_bs * 2.0 * (attn_w_layer / max(0.5, model.weight_bytes_per_param)) / max(1, cfg.attn_tp_size)

    attn_mem_bytes_layer = (attn_w_layer / max(1, cfg.attn_tp_size)) + (local_bs * (kv_read_all_layers / max(1, model.num_layers)) / max(1, kv_shard_div))
    attn_flops_layer = attn_proj_flops_layer + local_bs * (attn_qk_flops_all / max(1, model.num_layers)) / max(1, cfg.attn_tp_size)
    t_attn_us = max(attn_mem_bytes_layer / (hw.hbm_bw_gbps * 1e3), attn_flops_layer / (hw.bf16_tflops * 1e6))

    # MoE / Dense FFN
    shared_w_layer = (model.sharded_extra_gb * 0.25 * 1e9) / max(1, model.num_layers)
    if model.n_routed_experts > 0:
        max_a, max_z = expected_max_experts_per_rank(
            model.n_routed_experts, model.top_k, cfg.ep_size, batch_size, zipf_alpha=zipf_alpha, empirical_pi=empirical_pi
        )
        expert_bytes = 3.0 * model.hidden_size * model.moe_intermediate_size * model.weight_bytes_per_param
        moe_slice = 1.0 / max(1, cfg.moe_tp_size)
        moe_w_bytes = max_z * expert_bytes * moe_slice + shared_w_layer / max(1, cfg.tp_size)
        moe_flops = max_a * (6.0 * model.hidden_size * model.moe_intermediate_size) * moe_slice
        t_moe_us = max(moe_w_bytes / (hw.hbm_bw_gbps * 1e3), moe_flops / (tflops * 1e6))
    else:
        mlp_w = (3.0 * model.hidden_size * model.intermediate_size * model.weight_bytes_per_param) / max(1, cfg.tp_size)
        mlp_f = batch_size * (6.0 * model.hidden_size * model.intermediate_size) / max(1, cfg.tp_size)
        t_moe_us = max(mlp_w / (hw.hbm_bw_gbps * 1e3), mlp_f / (tflops * 1e6))

    # Collectives per layer (Appendix D.3 table)
    msg_bytes = batch_size * model.hidden_size * 2.0
    t_comm_us = 0.0
    if cfg.attn_tp_size > 1:
        t_comm_us += collective_time_us(hw, "allreduce", cfg.attn_tp_size, local_bs * model.hidden_size * 2.0)
    if cfg.enable_dp_attention and cfg.dp_size > 1 and cfg.ep_size == 1:
        # Gather DP attention tokens into TP MoE, then all-reduce MoE output
        t_comm_us += collective_time_us(hw, "allgather", cfg.dp_size, local_bs * model.hidden_size * 2.0)
    if cfg.ep_size > 1:
        # All-to-all dispatch + combine across EP group; plus MoE-TP all-reduce if hybrid EP×TP
        a2a_bytes = (msg_bytes / max(1, cfg.tp_size)) * model.top_k
        t_comm_us += 2.0 * collective_time_us(hw, "alltoall", cfg.ep_size, a2a_bytes)
        if cfg.moe_tp_size > 1:
            t_comm_us += collective_time_us(hw, "allreduce", cfg.moe_tp_size, msg_bytes / max(1, cfg.ep_size))
    elif cfg.tp_size > 1:
        t_comm_us += collective_time_us(hw, "allreduce", cfg.tp_size, msg_bytes)

    layer_us = t_attn_us + t_moe_us + t_comm_us + hw.launch_overhead_us_per_layer
    return (layer_us * model.num_layers) / 1000.0


def _prefill_pass_ms(
    hw: HardwareSpec,
    model: ModelSpec,
    cfg: ParallelConfig,
    batch_size: int,
    *,
    isl: int,
) -> float:
    """Eq. 2: T_pass^prefill = sum_L [T_c^L + sum_i T_comm^{L,i}] (compute-bound)."""
    tflops = hw.fp8_tflops if model.weight_bytes_per_param <= 1.0 else hw.bf16_tflops
    total_tokens = batch_size * isl
    local_tokens = total_tokens / max(1, cfg.dp_size) if cfg.enable_dp_attention else float(total_tokens)

    _, _, attn_qk_flops_all = _attention_kv_and_flops(model, q_tokens=isl, cached_tokens=0, is_decode=False)
    attn_w_all = model.attn_weights_gb * 1e9
    attn_proj_flops = local_tokens * 2.0 * (attn_w_all / max(0.5, model.weight_bytes_per_param)) / max(1, cfg.attn_tp_size)
    attn_core_flops = (batch_size / max(1, cfg.dp_size) if cfg.enable_dp_attention else float(batch_size)) * attn_qk_flops_all / max(1, cfg.attn_tp_size)
    t_attn_ms = (attn_proj_flops + attn_core_flops) / (hw.bf16_tflops * 1e9)

    if model.n_routed_experts > 0:
        moe_flops = model.num_layers * total_tokens * (model.top_k + model.n_shared_experts) * (6.0 * model.hidden_size * model.moe_intermediate_size) / max(1, cfg.gpus)
    else:
        moe_flops = model.num_layers * total_tokens * (6.0 * model.hidden_size * model.intermediate_size) / max(1, cfg.gpus)
    t_moe_ms = moe_flops / (tflops * 1e9)

    msg_bytes = total_tokens * model.hidden_size * 2.0
    comm_us = 0.0
    if cfg.attn_tp_size > 1:
        comm_us += collective_time_us(hw, "allreduce", cfg.attn_tp_size, local_tokens * model.hidden_size * 2.0)
    if cfg.enable_dp_attention and cfg.dp_size > 1 and cfg.ep_size == 1:
        # Gather DP attention outputs before MoE-TP, then scatter back (symmetric with decode)
        comm_us += collective_time_us(hw, "allgather", cfg.dp_size, local_tokens * model.hidden_size * 2.0)
    if cfg.ep_size > 1:
        comm_us += 2.0 * collective_time_us(hw, "alltoall", cfg.ep_size, (msg_bytes / max(1, cfg.tp_size)) * model.top_k)
        if cfg.moe_tp_size > 1:
            comm_us += collective_time_us(hw, "allreduce", cfg.moe_tp_size, msg_bytes / max(1, cfg.ep_size))
    elif cfg.tp_size > 1:
        comm_us += collective_time_us(hw, "allreduce", cfg.tp_size, msg_bytes)

    # PCIe Gen5 host-offloaded auxiliary table lookup cost (when offload_aux_cpu=True)
    t_offload_ms = 0.0
    if model.offload_bytes_per_token > 0:
        pcie_gbps = 45.0  # conservative effective PCIe Gen5 x16 gather/DMA BW per GPU
        host_bytes = local_tokens * model.offload_bytes_per_token / max(1, cfg.tp_size)
        t_offload_ms = (host_bytes / (pcie_gbps * 1e9)) * 1000.0 + 0.15

    return t_attn_ms + t_moe_ms + (comm_us * model.num_layers) / 1000.0 + t_offload_ms


def evaluate_config_at_tier(
    hw: HardwareSpec,
    model: ModelSpec,
    cfg: ParallelConfig,
    *,
    batch_sizes: tuple[int, ...] = (1, 8, 32),
    isl: int = 4096,
    osl: int = 512,
    prefill_weight: float = 0.3,
    mem_fraction: float = 0.80,
    ttft_sla_s: float = 1.5,
    decode_tps_sla: float = 40.0,
    zipf_alpha: float = 0.65,
    empirical_pi: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate a single ParallelConfig under a specific hardware tier (`theoretical` or `measured_micro`)."""
    # 1. HBM capacity & C_memory (Eq. 12)
    sharded_moe = model.moe_weights_gb / max(1, cfg.gpus)
    sharded_attn = model.attn_weights_gb / max(1, cfg.attn_tp_size)
    sharded_extra = model.sharded_extra_gb / max(1, cfg.tp_size)
    weight_per_gpu_gb = sharded_moe + sharded_attn + sharded_extra + model.replicated_small_gb

    kv_stored_bytes, _, _ = _attention_kv_and_flops(model, q_tokens=0, cached_tokens=isl + osl, is_decode=True)
    kv_shard_div = 1 if (cfg.enable_dp_attention or model.attn_family == "mla") else min(cfg.attn_tp_size, max(1, model.num_kv_heads))
    kv_per_req_per_gpu_gb = (kv_stored_bytes / 1e9) / max(1, kv_shard_div)
    # Per-replica KV capacity multiplies by DP_attn replicas when DP-Attention is active
    kv_per_req_effective_gb = kv_per_req_per_gpu_gb / max(1, cfg.dp_size if cfg.enable_dp_attention else 1)

    usable_gb = hw.hbm_gb * mem_fraction
    runtime_overhead_gb = 16.0
    kv_free_gb = max(0.0, usable_gb - weight_per_gpu_gb - runtime_overhead_gb)
    c_memory = int(kv_free_gb // max(1e-6, kv_per_req_effective_gb)) if kv_free_gb > 0 else 0
    fits_hbm = c_memory >= max(1, min(batch_sizes))

    # 2. Decode step ms for configured batch sizes + SLA C_speed search (Appendix D Eq. 3)
    decode_ms_by_bs: dict[str, float] = {}
    for bs in batch_sizes:
        decode_ms_by_bs[f"B{bs}"] = round(
            _decode_step_ms(hw, model, cfg, bs, context_len=isl, zipf_alpha=zipf_alpha, empirical_pi=empirical_pi), 3
        )

    decode_lat_target_ms = 1000.0 / max(1e-3, decode_tps_sla)
    c_speed = 0
    # Binary search largest concurrency C in [1, max(c_memory, 256)] meeting Decode TPS SLA
    hi_c = max(1, min(max(c_memory, 1), 1024))
    t_b1 = _decode_step_ms(hw, model, cfg, 1, context_len=isl, zipf_alpha=zipf_alpha, empirical_pi=empirical_pi)
    if t_b1 <= decode_lat_target_ms:
        lo, hi = 1, hi_c
        while lo <= hi:
            mid = (lo + hi) // 2
            t_mid = _decode_step_ms(hw, model, cfg, mid, context_len=isl, zipf_alpha=zipf_alpha, empirical_pi=empirical_pi)
            if t_mid <= decode_lat_target_ms:
                c_speed = mid
                lo = mid + 1
            else:
                hi = mid - 1

    # 3. Prefill ms (B=1 for TTFT SLA, and cohort B=8 for joint objective)
    prefill_b1_ms = _prefill_pass_ms(hw, model, cfg, 1, isl=isl)
    prefill_cohort_ms = _prefill_pass_ms(hw, model, cfg, min(8, max(batch_sizes)), isl=isl)
    meets_ttft_sla = (prefill_b1_ms / 1000.0) <= ttft_sla_s
    meets_decode_sla = c_speed >= 1
    meets_sla = fits_hbm and meets_ttft_sla and meets_decode_sla

    # 4. Paper unified throughput TPM (Appendix D Eq. 3-6)
    c_eff = max(1, min(c_memory, c_speed)) if (c_memory >= 1 and c_speed >= 1) else 0
    if c_eff > 0:
        t_dec_c_s = _decode_step_ms(hw, model, cfg, c_eff, context_len=isl, zipf_alpha=zipf_alpha, empirical_pi=empirical_pi) / 1000.0
        chip_s_decode = (cfg.gpus * t_dec_c_s * osl) / float(c_eff)
        chip_s_prefill = (cfg.gpus * (prefill_b1_ms / 1000.0)) / 1.0
        tpm = (60.0 * (isl + osl)) / max(1e-9, chip_s_decode + chip_s_prefill)
    else:
        chip_s_decode = float("inf")
        chip_s_prefill = float("inf")
        tpm = 0.0

    # 5. Joint & PD-disaggregated phase scores
    dec_geo_ms = math.exp(sum(math.log(max(1e-6, v)) for v in decode_ms_by_bs.values()) / len(decode_ms_by_bs))
    w = max(0.0, min(1.0, prefill_weight))
    joint_lat_idx = ((max(1e-3, prefill_cohort_ms) / 1000.0) ** w) * ((max(1e-3, dec_geo_ms) / 10.0) ** (1.0 - w))
    joint_perf_score = round(1.0 / max(1e-9, joint_lat_idx), 4)
    prefill_perf_score = round(1000.0 / max(1e-3, prefill_cohort_ms), 4)
    prefill_efficiency = round(prefill_perf_score / max(1, cfg.gpus), 4)
    decode_perf_score = round(10.0 / max(1e-3, dec_geo_ms), 4)
    decode_efficiency = round((1.0 / chip_s_decode) if (math.isfinite(chip_s_decode) and chip_s_decode > 0) else 0.0, 4)

    return {
        "config": asdict(cfg),
        "label": cfg.label,
        "cli_flags": cfg.sglang_cli_flags(),
        "tier": hw.tier,
        "fits_hbm": fits_hbm,
        "meets_ttft_sla": meets_ttft_sla,
        "meets_decode_sla": meets_decode_sla,
        "meets_sla": meets_sla,
        "weight_per_gpu_gb": round(weight_per_gpu_gb, 2),
        "host_offload_gb": round(model.offloadable_aux_gb, 2),
        "usable_per_gpu_gb": round(usable_gb, 2),
        "kv_free_gb": round(kv_free_gb, 2),
        "kv_per_req_gb": round(kv_per_req_effective_gb, 4),
        "c_memory": c_memory,
        "c_speed": c_speed,
        "c_effective": c_eff,
        "pred_prefill_b1_ms": round(prefill_b1_ms, 2),
        "pred_prefill_ms": round(prefill_cohort_ms, 2),
        "pred_decode_ms": decode_ms_by_bs,
        "pred_decode_geomean_ms": round(dec_geo_ms, 3),
        "pred_b1_tps": round(1000.0 / max(1e-6, t_b1), 1),
        "chip_s_prefill": round(chip_s_prefill, 4) if math.isfinite(chip_s_prefill) else None,
        "chip_s_decode": round(chip_s_decode, 4) if math.isfinite(chip_s_decode) else None,
        "tpm": round(tpm, 1),
        "joint_perf_score": joint_perf_score,
        "per_gpu_efficiency": round(joint_perf_score / max(1, cfg.gpus), 4),
        "prefill_perf_score": prefill_perf_score,
        "prefill_efficiency": prefill_efficiency,
        "decode_perf_score": decode_perf_score,
        "decode_efficiency": decode_efficiency,
    }


def _rank_with_chip_tiebreak(rows: list[dict[str, Any]], key: str, epsilon: float = 0.02) -> list[dict[str, Any]]:
    """Appendix D p.34: rank descending by `key`; among schemes within `epsilon` of a leader, prefer fewest chips."""
    ordered = sorted(rows, key=lambda r: float(r.get(key, 0.0)), reverse=True)
    if len(ordered) <= 1 or epsilon <= 0.0:
        return ordered
    # Bubble any fewer-GPU candidate that is within `epsilon` relative gap of the leader ahead
    out: list[dict[str, Any]] = []
    pool = list(ordered)
    while pool:
        best_val = float(pool[0].get(key, 0.0))
        band = [r for r in pool if best_val > 0 and (best_val - float(r.get(key, 0.0))) / best_val <= epsilon]
        band.sort(key=lambda r: (int(r["config"]["gpus"]), -float(r.get(key, 0.0))))
        pick = band[0]
        out.append(pick)
        pool.remove(pick)
    return out


# ---------------------------------------------------------------------------
# Multi-Layer Funnel Entry Point (Layers 0 -> 1 -> 2 -> 3)
# ---------------------------------------------------------------------------

def select_topk_configs(
    model_path: str | Path,
    *,
    max_gpus: int | None = None,
    total_gpus: int = 8,
    two_tier: bool = True,
    top_k: int = 3,
    batch_sizes: tuple[int, ...] = (1, 8, 32),
    context_len: int = 4096,
    osl: int = 512,
    prefill_weight: float = 0.3,
    ttft_sla_s: float = 1.5,
    decode_tps_sla: float = 40.0,
    tier1_hw: HardwareSpec | None = None,
    tier2_hw: HardwareSpec | None = None,
    hw: HardwareSpec | None = None,  # alias for tier2_hw (backwards-compatible)
    rank_by: str = "per_gpu_efficiency",
    tier1_keep_count: int | None = None,
    chip_tiebreak_eps: float = 0.02,
    empirical_pi: list[float] | None = None,
    offload_aux_cpu: bool = False,
) -> dict[str, Any]:
    """Run the 4-layer paper Cost Model funnel:
    Layer 0 (Admissible Space, respecting 2x-replica dual-tier cap `max_replica_gpus = total_gpus // 2` when `two_tier=True`) ->
    Layer 1 (HBM + SLA Pruning) -> Layer 2 (Tier-1 Theoretical Ceiling) ->
    Layer 3 (Tier-2 Measured Micro/Collective Calibration) -> Top-k.
    """
    hw_t1 = tier1_hw or b300_theoretical_spec()
    hw_t2 = tier2_hw or hw or b300_measured_spec()
    model = model_spec_from_hf_config(model_path, offload_aux_cpu=offload_aux_cpu)

    # TKCC §5.2: Dual-tier persistent engine uses 2x the replica size (1 Fast + 1 Slow replica).
    # Automatically cap replica size at total_gpus // 2 when two_tier=True (falling back to total_gpus if nothing fits HBM).
    if max_gpus is not None:
        effective_max_gpus = max_gpus
        tier_mode = "explicit"
    elif two_tier and total_gpus >= 2:
        effective_max_gpus = total_gpus // 2
        tier_mode = "two_tier_2x_replica"
    else:
        effective_max_gpus = total_gpus
        tier_mode = "single_tier"

    # Layer 0: Admissible Search Space
    l0_cfgs = admissible_configs(model, max_gpus=effective_max_gpus)

    # Layer 1 + Layer 2: Evaluate all Layer-0 configs at Tier-1 (theoretical ceiling)
    t1_all = [
        evaluate_config_at_tier(
            hw_t1,
            model,
            cfg,
            batch_sizes=batch_sizes,
            isl=context_len,
            osl=osl,
            prefill_weight=prefill_weight,
            ttft_sla_s=ttft_sla_s,
            decode_tps_sla=decode_tps_sla,
            empirical_pi=empirical_pi,
        )
        for cfg in l0_cfgs
    ]
    # Auto-fallback to full total_gpus (single-tier) if model weights cannot fit in half the cluster
    if max_gpus is None and two_tier and not any(e["fits_hbm"] for e in t1_all) and effective_max_gpus < total_gpus:
        effective_max_gpus = total_gpus
        tier_mode = "single_tier_hbm_fallback"
        l0_cfgs = admissible_configs(model, max_gpus=effective_max_gpus)
        t1_all = [
            evaluate_config_at_tier(
                hw_t1,
                model,
                cfg,
                batch_sizes=batch_sizes,
                isl=context_len,
                osl=osl,
                prefill_weight=prefill_weight,
                ttft_sla_s=ttft_sla_s,
                decode_tps_sla=decode_tps_sla,
                empirical_pi=empirical_pi,
            )
            for cfg in l0_cfgs
        ]
    cfg_by_label = {c.label: c for c in l0_cfgs}

    # Layer 1 Pruning: HBM fit + SLA feasibility (fall back to HBM-only if strict SLA eliminates everything)
    l1_hbm = [e for e in t1_all if e["fits_hbm"]]
    l1_sla = [e for e in l1_hbm if e["meets_sla"]]
    l1_survivors = l1_sla if l1_sla else l1_hbm
    pruned_hbm = [e["label"] for e in t1_all if not e["fits_hbm"]]
    pruned_sla = [e["label"] for e in l1_hbm if not e["meets_sla"]]

    # Layer 2 Coarse Funnel: rank on Tier-1 theoretical ceiling and keep top M1 candidates
    t1_ranked = _rank_with_chip_tiebreak(l1_survivors, rank_by, epsilon=chip_tiebreak_eps)
    m1 = tier1_keep_count if tier1_keep_count is not None else max(top_k * 2, 6)
    l2_survivors = t1_ranked[:m1]
    t1_by_label = {e["label"]: e for e in t1_all}

    # Layer 3 Fine Funnel: re-score Layer-2 survivors with Tier-2 measured hardware / collective curves
    t2_scored: list[dict[str, Any]] = []
    for row_t1 in l2_survivors:
        cfg = cfg_by_label[row_t1["label"]]
        row_t2 = evaluate_config_at_tier(
            hw_t2,
            model,
            cfg,
            batch_sizes=batch_sizes,
            isl=context_len,
            osl=osl,
            prefill_weight=prefill_weight,
            ttft_sla_s=ttft_sla_s,
            decode_tps_sla=decode_tps_sla,
            empirical_pi=empirical_pi,
        )
        # Attach Tier-1 vs Tier-2 comparison (Fig 4b diagnostic: software/collective-latency gap)
        t1_score = float(row_t1.get(rank_by, 0.0))
        t2_score = float(row_t2.get(rank_by, 0.0))
        row_t2["tier1_theoretical"] = {
            "joint_perf_score": row_t1["joint_perf_score"],
            "tpm": row_t1["tpm"],
            "pred_prefill_ms": row_t1["pred_prefill_ms"],
            "pred_decode_geomean_ms": row_t1["pred_decode_geomean_ms"],
            "pred_b1_tps": row_t1["pred_b1_tps"],
        }
        row_t2["tier1_to_tier2_retention"] = round(t2_score / max(1e-9, t1_score), 4)
        t2_scored.append(row_t2)

    t2_ranked = _rank_with_chip_tiebreak(t2_scored, rank_by, epsilon=chip_tiebreak_eps)
    topk = t2_ranked[:top_k]

    # PD-disaggregated independent Top-k tracks (Prefill min chip-s vs Decode min chip-s)
    pf_eligible = [r for r in t2_scored if r["fits_hbm"] and r["meets_ttft_sla"]] or t2_scored
    dec_eligible = [r for r in t2_scored if r["fits_hbm"] and r["meets_decode_sla"]] or t2_scored
    pf_ranked = _rank_with_chip_tiebreak(pf_eligible, "prefill_efficiency", epsilon=chip_tiebreak_eps)
    dec_ranked = _rank_with_chip_tiebreak(dec_eligible, "decode_efficiency", epsilon=chip_tiebreak_eps)
    pd_ratio = None
    if pf_ranked and dec_ranked:
        p_cs = pf_ranked[0].get("chip_s_prefill")
        d_cs = dec_ranked[0].get("chip_s_decode")
        if p_cs and d_cs and d_cs > 0:
            pd_ratio = round(float(p_cs) / float(d_cs), 3)

    return {
        "schema": "opencompiler_cost_model_v2_tiered",
        "model": asdict(model),
        "hardware_tier1": asdict(hw_t1),
        "hardware_tier2": asdict(hw_t2),
        "objective": {
            "rank_by": rank_by,
            "total_gpus": total_gpus,
            "max_replica_gpus": effective_max_gpus,
            "tier_mode": tier_mode,
            "offload_aux_cpu": offload_aux_cpu,
            "batch_sizes": list(batch_sizes),
            "isl": context_len,
            "osl": osl,
            "prefill_weight": prefill_weight,
            "ttft_sla_s": ttft_sla_s,
            "decode_tps_sla": decode_tps_sla,
        },
        "pd_disaggregated": {
            "prefill_topk": [
                {
                    "label": r["label"],
                    "gpus": r["config"]["gpus"],
                    "cli_flags": r["cli_flags"],
                    "pred_prefill_b1_ms": r["pred_prefill_b1_ms"],
                    "pred_prefill_ms": r["pred_prefill_ms"],
                    "chip_s_prefill": r["chip_s_prefill"],
                    "prefill_efficiency": r["prefill_efficiency"],
                    "weight_per_gpu_gb": r["weight_per_gpu_gb"],
                    "kv_free_gb": r["kv_free_gb"],
                }
                for r in pf_ranked[:top_k]
            ],
            "decode_topk": [
                {
                    "label": r["label"],
                    "gpus": r["config"]["gpus"],
                    "cli_flags": r["cli_flags"],
                    "pred_decode_geomean_ms": r["pred_decode_geomean_ms"],
                    "pred_b1_tps": r["pred_b1_tps"],
                    "chip_s_decode": r["chip_s_decode"],
                    "decode_efficiency": r["decode_efficiency"],
                    "weight_per_gpu_gb": r["weight_per_gpu_gb"],
                    "kv_free_gb": r["kv_free_gb"],
                }
                for r in dec_ranked[:top_k]
            ],
            "recommended_pd_chip_ratio": pd_ratio,
        },
        "funnel": {
            "layer0_admissible_count": len(l0_cfgs),
            "layer0_labels": [c.label for c in l0_cfgs],
            "layer1_pruned_hbm": pruned_hbm,
            "layer1_pruned_sla": pruned_sla,
            "layer1_survivor_count": len(l1_survivors),
            "layer2_tier1_kept_count": len(l2_survivors),
            "layer2_tier1_ranking": [
                {
                    "label": r["label"],
                    "gpus": r["config"]["gpus"],
                    "joint_perf_score": r["joint_perf_score"],
                    "tpm": r["tpm"],
                    "pred_b1_tps": r["pred_b1_tps"],
                }
                for r in l2_survivors
            ],
            "layer3_tier2_ranking": [
                {
                    "label": r["label"],
                    "gpus": r["config"]["gpus"],
                    "joint_perf_score": r["joint_perf_score"],
                    "tpm": r["tpm"],
                    "pred_b1_tps": r["pred_b1_tps"],
                    "tier1_to_tier2_retention": r["tier1_to_tier2_retention"],
                }
                for r in t2_ranked
            ],
            "selected_topk_labels": [r["label"] for r in topk],
        },
        "total_admissible": len(l0_cfgs),
        "total_fitting_hbm": len(l1_hbm),
        "topk": topk,
        "tier1_all_evaluated": t1_all,
        "tier2_evaluated": t2_ranked,
        "all_evaluated": [t1_by_label[c.label] for c in l0_cfgs],
    }


def attach_tier3_e2e(
    plan: dict[str, Any],
    e2e_by_label: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Layer 4: Attach real Tier-3 E2E engine baseline timings and compute software-immaturity headroom."""
    out = dict(plan)
    l4_rows = []
    for entry in plan.get("topk", []):
        lbl = entry["label"]
        meas = e2e_by_label.get(lbl)
        if not meas:
            continue
        t2_dec = float(entry["pred_decode_geomean_ms"])
        t2_pf = float(entry["pred_prefill_ms"])
        e2e_dec = float(meas.get("decode_geomean_ms") or 0.0)
        e2e_pf = float(meas.get("prefill_ms") or 0.0)
        l4_rows.append(
            {
                "label": lbl,
                "tier1_decode_geomean_ms": entry["tier1_theoretical"]["pred_decode_geomean_ms"],
                "tier2_decode_geomean_ms": t2_dec,
                "tier3_e2e_decode_geomean_ms": round(e2e_dec, 3),
                "decode_software_headroom_x": round(e2e_dec / max(1e-6, t2_dec), 3) if e2e_dec > 0 else None,
                "tier2_prefill_ms": t2_pf,
                "tier3_e2e_prefill_ms": round(e2e_pf, 2),
                "prefill_software_headroom_x": round(e2e_pf / max(1e-6, t2_pf), 3) if e2e_pf > 0 else None,
                "e2e_raw": meas,
            }
        )
    out["layer4_tier3_e2e_audit"] = l4_rows
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="OpenCompiler 4-layer model-agnostic parallelism Cost Model (TKCC §4.3)")
    p.add_argument("--model-path", required=True)
    p.add_argument("--total-gpus", type=int, default=8, help="Total available GPUs (dual-tier caps replica at total_gpus // 2)")
    p.add_argument("--max-gpus", type=int, default=None, help="Explicit max GPUs per replica (overrides --total-gpus/--two-tier)")
    p.add_argument("--single-tier", action="store_true", help="Disable 2x-replica dual-tier cap (allow replica up to total-gpus)")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--batch-sizes", default="1,8,32")
    p.add_argument("--context-len", type=int, default=4096)
    p.add_argument("--osl", type=int, default=512)
    p.add_argument("--prefill-weight", type=float, default=0.3)
    p.add_argument("--ttft-sla-s", type=float, default=1.5)
    p.add_argument("--decode-tps-sla", type=float, default=40.0)
    p.add_argument("--tier2-hw-json", type=Path, default=None, help="Measured Tier-2 hardware spec JSON")
    p.add_argument(
        "--rank-by",
        choices=("per_gpu_efficiency", "tpm", "joint_perf_score", "prefill_efficiency", "prefill_perf_score", "decode_efficiency", "decode_perf_score"),
        default="per_gpu_efficiency",
    )
    p.add_argument("--offload-aux-cpu", "--offload-engram-cpu", dest="offload_aux_cpu", action="store_true", help="Offload large auxiliary lookup tables (e.g. Engram) to host RAM")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    bs = tuple(int(x.strip()) for x in a.batch_sizes.split(",") if x.strip())
    hw_t2 = load_hardware_spec(a.tier2_hw_json) if a.tier2_hw_json else None
    res = select_topk_configs(
        a.model_path,
        max_gpus=a.max_gpus,
        total_gpus=a.total_gpus,
        two_tier=not a.single_tier,
        top_k=a.top_k,
        batch_sizes=bs,
        context_len=a.context_len,
        osl=a.osl,
        prefill_weight=a.prefill_weight,
        ttft_sla_s=a.ttft_sla_s,
        decode_tps_sla=a.decode_tps_sla,
        tier2_hw=hw_t2,
        rank_by=a.rank_by,
        offload_aux_cpu=a.offload_aux_cpu,
    )
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"model": res["model"]["name"], "weights_gb": res["model"]["total_weights_gb"], "offload_gb": res["model"]["offloadable_aux_gb"], "objective": res["objective"], "funnel": res["funnel"], "pd_disaggregated": res["pd_disaggregated"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
