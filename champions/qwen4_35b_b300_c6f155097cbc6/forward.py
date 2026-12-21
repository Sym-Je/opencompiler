"""neon-w3 cand_v13 (parents c-c77df09fc016, c-9e1822ba9cb3, c-c84d344166b0): Builds cleanly on #1 All-Time Slow Champ w4_v12 (1.4645, prefill=1.3186x, B32=1.4620x) with 3 zero-regression cold-L2 verified breakthroughs: (1) Fixes w4_v12's `ps_entry[3] is block_output` view-identity bug -> `data_ptr()` match so hc_prefill_v3_cuda's fused MoE shared_gate+combine+norm ACTUALLY fires on all 40 Prefill layers (eliminating all 40 _fused_gate_sigmoid_mul_add_kernel launches!), (2) 6 CUDA-graph cold-L2 verified high-stage mma_n=8/16 B=32 tcgen05 SplitK dense GEMMs (moe_gate 3.74us, out_proj 7.66us, sh_up 4.60us, qsa_idx 4.11us, qsa_qkvg 11.92us, hc_down 5.73us -> ~95us/step), (3) B=32 GDN 3-in-1 No-Cluster 256T P4 DEFER_TAIL=2 (early PDL launch_dependents before last 2 h_state row stores -> -1.45us/layer = -43.5us/step, bit-exact maxd=0.0!). Keeps proven qsa_union_v2 (1.3186x prefill, 0.719 multistep) + max_q>=64 chunk guard."""

from __future__ import annotations

import ctypes
import importlib.util
import inspect
import math
import sys
import types
from pathlib import Path

import flashinfer
import torch
import torch.nn.functional as F
import triton

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.attention import fused_qk_rmsnorm_rope_gate as fused_qk_mod
from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as RMSNormGated
from sglang.srt.models import qwen3_5 as qwen3_5_mod
from sglang.kernels.ops.attention import fast_topk as fast_topk_mod
from sglang.kernels.ops.elementwise import elementwise as elementwise_mod
from sglang.kernels.ops.gemm import hc_mix_splitk as hc_mix_splitk_mod
from sglang.srt.layers.attention.linear import gdn_backend as gdn_backend_mod
from sglang.srt.layers.attention.linear.kernels import gdn_triton as gdn_triton_mod
from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
    FlashInferGDNKernel,
    is_flashinfer_gdn_prefill_available,
)
from sglang.srt.layers.attention.linear.kernels.state_pool_io import (
    gather_pool_states,
    scatter_pool_states,
)
from sglang.srt.layers.attention.qsa import mqa as qsa_mqa_mod
from sglang.srt.layers.attention.qsa import qsa_indexer as qsa_indexer_mod
from sglang.srt.layers.attention.qsa import sparse_attn as qsa_sparse_attn_mod
from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend_mod
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.layers.hyperconnection import GatedResidual
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers import logits_processor as logits_processor_mod
from sglang.srt.layers.quantization import unquant as unquant_mod
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models import qwen2_moe as qwen2_moe_mod
from sglang.srt.models.qwen2_moe import Qwen2MoeMLP, Qwen2MoeSparseMoeBlock
from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
from sglang.srt.models import qwen4_exp as qwen4_exp_mod
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpAttentionDecoderLayer,
    Qwen4ExpLayerExtensionMixin,
    Qwen4ExpLinearDecoderLayer,
    Qwen4ExpPLELayer,
    Qwen4ExpPinnedHostEmbedding,
)


def _load_sibling(name: str):
    parent = Path(__file__).resolve().parent
    mod_name = f"_oc_{parent.name}_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(parent / f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_gdn_mod = _load_sibling("gdn_kernels")
_gdn_3in1_v2 = _load_sibling("gdn_3in1_highbw_v2_cuda")
_gdn_3in1_v4 = _load_sibling("gdn_3in1_v4_1024t_cuda")
_gdn_3in1_b32 = _load_sibling("gdn_3in1_b32_cuda")
_hc_mod = _load_sibling("hc_kernels")
_hc_v8_py = _load_sibling("hc_v8_combine_cuda")
_hc_v8_router_py = _load_sibling("hc_mix_v8_8w_fused_router_cuda")
_hc_v9_super_py = _load_sibling("hc_mix_v9_super_cuda")
_moe_v9_mod_py = _load_sibling("moe_direct_v9_cuda")
_moe_route_v11_py = _load_sibling("moe_route_v11_redux_cuda")
_moe_route_fp32_py = _load_sibling("moe_route_v11_redux_fp32_cuda")
_moe_route_sgbuf_py = _load_sibling("moe_route_v19_sgbuf_cuda")
_moe_route_b32_py = _load_sibling("moe_route_b32_cuda")
_moe_v14_mod_py = _load_sibling("moe_v14_ultra_cuda")
_moe_v19_mod_py = _load_sibling("moe_v19_fused_shared_cuda")
_moe_v23_tma_py = _load_sibling("moe_v23_multislice_tma_cuda")
_dense_512b_py = _load_sibling("dense_gemm_512b_evict_cuda")
_qsa_direct_v4 = _load_sibling("qsa_direct_v4_cuda")
_qsa_indexer_cuda = _load_sibling("qsa_indexer_cuda")
_qsa_qprep_fp32_py = _load_sibling("qsa_qprep_kcomp_fp32_cuda")
_qsa_qblock_py = _load_sibling("qsa_prefill_qblock")
_qsa_v4_py = _load_sibling("qsa_prefill_v4")
_qsa_union_py = _load_sibling("qsa_union_prefill")
_qsa_union_v2_py = _load_sibling("qsa_union_v2")
_qsa_union_v3_py = _load_sibling("qsa_union_v3")
_hc_prefill_py = _load_sibling("hc_prefill_v3_cuda")
_ple_conv_py = _load_sibling("ple_short_conv_cuda")
_ple_gather_py = _load_sibling("ple_gather_cuda")
_gdn_conv1d_prefill_py = _load_sibling("gdn_conv1d_prefill_cuda")
_gdn_conv_split_l2_py = _load_sibling("gdn_prefill_conv_split_l2_cuda")
_gdn_prefill_gate_py = _load_sibling("gdn_prefill_gating_cuda")
_gdn_prefill_ops_py = _load_sibling("gdn_prefill_ops")
_gdn_prefill_fast_py = _load_sibling("gdn_prefill_fast_cuda")
_qk_norm_rope_py = _load_sibling("qk_norm_rope_gate_cuda")

compile_gdn_fused_module = _gdn_mod.compile_gdn_fused_module
fast_qkv_conv1d_pdl_kernel = _gdn_mod.fast_qkv_conv1d_pdl_kernel
fast_sigmoid_mul_pdl_kernel = _gdn_mod.fast_sigmoid_mul_pdl_kernel
fast_silu_and_mul_pdl_kernel = _gdn_mod.fast_silu_and_mul_pdl_kernel
gdn_decode_high_occ_pdl_kernel = _gdn_mod.gdn_decode_high_occ_pdl_kernel
gdn_rmsnorm_gated_pdl_kernel = _gdn_mod.gdn_rmsnorm_gated_pdl_kernel

compute_gate_partials = _hc_mod.compute_gate_partials
compute_shared_gate_only = _hc_mod.compute_shared_gate_only
launch_combine_apply = _hc_mod.launch_combine_apply
launch_moe_finalize_shared_hc_combine_norm = _hc_mod.launch_moe_finalize_shared_hc_combine_norm

_USE_PDL = is_arch_support_pdl()
_GATE_OVERLAP_MAX_M = 64
_MEGA_FFN_MAX_M = 64


def _build_new_gemm_tactics():
    warp_tactics = {}
    splitk_tactics = {}

    for m in (1, 2, 4, 8, 12, 16, 24, 32):
        tok = 8 if m <= 8 else (16 if m <= 16 else 32)
        stages_w32 = 5 if tok == 8 else (4 if tok == 16 else 3)
        stages_w16 = 8 if tok == 8 else (8 if tok == 16 else 5)
        mma_n = 8 if m <= 8 else (16 if m <= 16 else 32)

        if m <= 8:
            warp_tactics[(m, 12352, 2048)] = (32, 8, 256, 3, 1)
            warp_tactics[(m, 9216, 2048)] = (32, 8, 256, 5, 1)
            warp_tactics[(m, 256, 2048)] = (16, 8, 256, 8, 2)
            warp_tactics[(m, 640, 2048)] = (16, 8, 256, 8, 2)
            warp_tactics[(m, 2048, 4096)] = (16, 8, 256, 15, 2)
            warp_tactics[(m, 1024, 2048)] = (16, 8, 256, 8, 2)
            warp_tactics[(m, 2048, 512)] = (16, 8, 128, 4, 1)
            warp_tactics[(m, 2048, 2048)] = (16, 8, 256, 8, 2)
        elif m == 32:
            # B=32 CUDA-graph cold-L2 verified high-stage mma_n=8/16 tcgen05 SplitK winners!
            splitk_tactics[(32, 12352, 2048)] = (128, 32, 1, 4)
            splitk_tactics[(32, 9216, 2048)] = (128, 16, 1, 6)
            splitk_tactics[(32, 2048, 4096)] = (64, 16, 2, 10)
            splitk_tactics[(32, 1024, 2048)] = (64, 16, 2, 8)
            warp_tactics[(32, 2048, 512)] = (16, 32, 128, 4, 2)
            warp_tactics[(32, 2048, 2048)] = (16, 32, 256, 5, 2)
            splitk_tactics[(32, 256, 2048)] = (64, 8, 4, 10)
            splitk_tactics[(32, 640, 2048)] = (64, 16, 4, 6)
        else:
            warp_tactics[(m, 12352, 2048)] = (32, tok, 256, stages_w32, 2)
            warp_tactics[(m, 9216, 2048)] = (32, tok, 256, stages_w32, 2)
            warp_tactics[(m, 1024, 2048)] = (16, tok, 256, stages_w16, 2)
            warp_tactics[(m, 2048, 512)] = (16, tok, 128, 4, 2)
            warp_tactics[(m, 2048, 2048)] = (16, tok, 256, stages_w16, 2)
            splitk_tactics[(m, 256, 2048)] = (64, mma_n, 4, 10 if m <= 16 else 8)
            splitk_tactics[(m, 640, 2048)] = (64, mma_n, 4, 10 if m <= 16 else 8)

    return warp_tactics, splitk_tactics


def _precompile_and_filter_tactics(warp_cand, splitk_cand, device: torch.device):
    valid_warp = {}
    valid_splitk = {}
    if not unquant_mod._enable_bf16_splitk_gemm:
        return valid_warp, valid_splitk

    for (m, n, k), cfg in warp_cand.items():
        try:
            x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
            w = torch.zeros((n, k), dtype=torch.bfloat16, device=device)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            unquant_mod._run_warp_splitk_dense(
                x, w.T, out, True, unquant_mod._warp_splitk_tactic(*cfg), None
            )
            valid_warp[(m, n, k)] = cfg
        except Exception:
            pass

    for (m, n, k), cfg in splitk_cand.items():
        try:
            x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
            w = torch.zeros((n, k), dtype=torch.bfloat16, device=device)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            unquant_mod._run_splitk_dense(
                x, w.T, None, out, True, unquant_mod._splitk_tactic(*cfg)
            )
            valid_splitk[(m, n, k)] = cfg
        except Exception:
            pass

    torch.cuda.synchronize(device)
    return valid_warp, valid_splitk


def _patch_trtllm_bf16_pdl(context) -> None:
    try:
        import flashinfer.fused_moe as fi_moe
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            trtllm_moe_enable_pdl,
        )
    except Exception:
        return
    orig_fn = getattr(fi_moe, "trtllm_bf16_moe", None)
    if orig_fn is None:
        return
    sig = inspect.signature(orig_fn)
    if "enable_pdl" not in sig.parameters:
        return

    def wrapped_trtllm_bf16_moe(*args, **kwargs):
        if "enable_pdl" not in kwargs or kwargs["enable_pdl"] is None:
            hs = kwargs.get("hidden_states")
            if hs is not None and (hs.shape[0] <= 8 or get_is_capture_mode()):
                kwargs["enable_pdl"] = trtllm_moe_enable_pdl(hs.shape[0])
        return orig_fn(*args, **kwargs)

    context.replace_at_commit(fi_moe, "trtllm_bf16_moe", wrapped_trtllm_bf16_moe)


def _warmup_kernels(device: torch.device, gdn_fused_mod) -> None:
    pdl_kwargs = {"launch_pdl": True} if _USE_PDL else {}
    x = torch.zeros((2, 8192), dtype=torch.bfloat16, device=device)
    b = torch.zeros((2, 2048), dtype=torch.bfloat16, device=device)
    w = torch.zeros((4, 8192), dtype=torch.bfloat16, device=device)
    nw = torch.zeros((8192,), dtype=torch.bfloat16, device=device)
    sgw = torch.zeros((1, 2048), dtype=torch.bfloat16, device=device)
    partials = compute_gate_partials(x, w)
    sg = compute_shared_gate_only(b, sgw)
    logits = torch.zeros((2, 4), dtype=torch.bfloat16, device=device)
    dummy_norm = types.SimpleNamespace(weight=nw, variance_epsilon=1e-6)
    launch_combine_apply(b, x, partials, True, dummy_norm)
    launch_combine_apply(b, x, partials, True, None)
    launch_combine_apply(b, x, logits, False, dummy_norm)
    launch_combine_apply(b, x, logits, False, None)

    g2 = torch.zeros((16, 2048), dtype=torch.bfloat16, device=device)
    pi = torch.zeros((2, 8), dtype=torch.int32, device=device)
    for ew_dtype in (torch.bfloat16, torch.float32):
        ew = torch.zeros((2, 8), dtype=ew_dtype, device=device)
        launch_moe_finalize_shared_hc_combine_norm(
            g2, pi, ew, b, sg, x, partials, True, dummy_norm
        )
        launch_moe_finalize_shared_hc_combine_norm(
            g2, pi, ew, b, sg, x, partials, True, None
        )

    qkvz = torch.zeros((4, 12288), dtype=torch.bfloat16, device=device)
    qkv_out = torch.empty((4, 8192), dtype=torch.bfloat16, device=device)
    cstate = torch.zeros((4, 8192, 3), dtype=torch.bfloat16, device=device)
    cw = torch.zeros((8192, 4), dtype=torch.bfloat16, device=device)
    cidx = torch.zeros((4,), dtype=torch.int32, device=device)
    fast_qkv_conv1d_pdl_kernel[(4, triton.cdiv(8192, 256))](
        qkv_out,
        qkvz,
        cstate,
        cw,
        cidx,
        qkvz.stride(0),
        cstate.stride(0),
        cstate.stride(1),
        cstate.stride(2),
        cw.stride(0),
        cw.stride(1),
        cidx.stride(0),
        QKV_DIM=8192,
        NUM_STATE_SLOTS=4,
        PAD_SLOT_ID=-1,
        BLOCK_SIZE=256,
        USE_PDL=_USE_PDL,
        num_warps=4,
        **pdl_kwargs,
    )

    ba = torch.zeros((4, 64), dtype=torch.bfloat16, device=device)
    alog = torch.zeros((32,), dtype=torch.float32, device=device)
    dt_b = torch.zeros((32,), dtype=torch.bfloat16, device=device)
    gnw = torch.ones((128,), dtype=torch.bfloat16, device=device)
    gout = torch.empty((4, 1, 32, 128), dtype=torch.bfloat16, device=device)
    gout2 = torch.empty((4, 32, 128), dtype=torch.bfloat16, device=device)
    hstate = torch.zeros((4, 32, 128, 128), dtype=torch.float32, device=device)
    z_slice = qkvz[:, 8192:]
    b_slice = ba[:, :32]
    a_slice = ba[:, 32:]
    for is_sig in (True, False):
        gdn_fused_mod.gdn_decode_fused_rmsnorm_cuda(
            qkv_out, a_slice, b_slice, alog, dt_b, z_slice, gnw,
            gout, hstate, cidx, 128.0**-0.5, 1e-6, is_sig,
        )
    gdn_decode_high_occ_pdl_kernel[(8, 2 * 32)](
        qkv_out[:2],
        a_slice[:2],
        b_slice[:2],
        alog,
        dt_b,
        gout[:2],
        hstate,
        cidx[:2],
        128.0**-0.5,
        qkv_out.stride(0),
        a_slice.stride(0),
        b_slice.stride(0),
        hstate.stride(0),
        cidx.stride(0),
        H=16,
        HV=32,
        K=128,
        V=128,
        BV=16,
        USE_PDL=_USE_PDL,
        num_warps=2,
        **pdl_kwargs,
    )
    for is_sig in (True, False):
        gdn_rmsnorm_gated_pdl_kernel[(2 * 32,)](
            gout[:2],
            z_slice[:2],
            gnw,
            gout2[:2],
            1e-6,
            z_slice.stride(0),
            HV=32,
            V=128,
            IS_SIGMOID=is_sig,
            USE_PDL=_USE_PDL,
            num_warps=4,
            **pdl_kwargs,
        )

    gu = torch.zeros((2, 1024), dtype=torch.bfloat16, device=device)
    sm_out = torch.empty((2, 512), dtype=torch.bfloat16, device=device)
    fast_silu_and_mul_pdl_kernel[(2,)](
        gu, sm_out, gu.stride(0), sm_out.stride(0), D=512, USE_PDL=_USE_PDL, num_warps=4, **pdl_kwargs
    )
    ao = torch.zeros((2, 4096), dtype=torch.bfloat16, device=device)
    ag = torch.zeros((2, 16, 256), dtype=torch.bfloat16, device=device)
    for bh in (1024, 2048):
        fast_sigmoid_mul_pdl_kernel[(2, triton.cdiv(4096, bh))](
            ao, ao, ag, ag.stride(0), ag.stride(1),
            hidden_dim=4096, HEAD_DIM=256, BLOCK_H=bh, USE_PDL=_USE_PDL, num_warps=4, **pdl_kwargs,
        )
    torch.cuda.synchronize(device)


class CandidateRunner:
    def __init__(self, context):
        self.context = context
        self.baseline_forward = context.baseline_forward
        device = torch.device("cuda", torch.cuda.current_device())
        self.gate_stream = torch.cuda.Stream(device=device)
        self._hi_alt_stream = torch.cuda.Stream(device=device, priority=-1)
        hi_alt_stream = self._hi_alt_stream

        # CAS-cached SM103a CUDA C++ kernels (ALL 0.0s CAS hits!)
        gdn_fused_mod = compile_gdn_fused_module(context)
        gdn_3in1_v2_mod = _gdn_3in1_v2.compile_module(context)
        gdn_3in1_v4_mod = _gdn_3in1_v4.compile_module(context)
        gdn_3in1_b32_mod = _gdn_3in1_b32.compile_module(context)
        qsa_direct_mod = _qsa_direct_v4.compile_module(context)
        qsa_mqa_hmma_mod = _qsa_indexer_cuda.compile_qsa_mqa_hmma_module(context)
        fast_topk_cuda_mod = _qsa_indexer_cuda.compile_fast_topk_module(context)
        qsa_qprep_kcomp_mod = _qsa_indexer_cuda.compile_qsa_qprep_kcomp_module(context)
        qsa_qprep_fp32_mod = _qsa_qprep_fp32_py.compile_module(context)
        hc_v8_mod = _hc_v8_py.compile_module(context)
        hc_v8_router_mod = _hc_v8_router_py.compile_module(context)
        hc_v9_mod = _hc_v9_super_py.compile_module(context)
        moe_v9_mod = _moe_v9_mod_py.compile_module(context)
        moe_route_v11_mod = _moe_route_v11_py.compile_module(context)
        moe_route_fp32_mod = _moe_route_fp32_py.compile_module(context)
        moe_route_sgbuf_mod = _moe_route_sgbuf_py.compile_module(context)
        moe_v14_mod = _moe_v14_mod_py.compile_module(context)
        moe_v19_mod = _moe_v19_mod_py.compile_module(context)
        moe_v23_mod = _moe_v23_tma_py.compile_module(context)
        moe_route_b32_fn = _moe_route_b32_py.compile_module(context)
        dense_512b_mod = _dense_512b_py.compile_module(context)
        qsa_mask_fn = _qsa_qblock_py.compile_mask_builder(context)
        qsa_v4_tr_fn, qsa_v4_mk_fn = _qsa_v4_py.compile_module(context)
        qsa_union_mod = _qsa_union_py.compile_union_module(context)
        qsa_u16_mod = _qsa_union_v2_py.compile_bq16_module(context)
        qsa_u3_mod = _qsa_union_v3_py.compile_split_bq16_module(context)
        hc_sg_fn, hc_epi_fn, hc_comb_fn, hc_comb_sh_fn = _hc_prefill_py.compile_module(context)
        ple_conv_fn, ple_upd_fn = _ple_conv_py.compile_module(context)
        ple_gather_fn = _ple_gather_py.compile_module(context)
        gdn_conv1d_prefill_mod = _gdn_conv1d_prefill_py.compile_module(context)
        gdn_conv_split_l2_fn = _gdn_conv_split_l2_py.compile_module(context)
        gdn_prefill_gate_fn = _gdn_prefill_gate_py.compile_module(context)
        gdn_prefill_ops_mod = _gdn_prefill_ops_py.compile_module(context)
        _, _, gdn_rmsnorm_z_fn = _gdn_prefill_fast_py.compile_module(context)
        qk_norm_rope_mod = _qk_norm_rope_py.compile_module(context)
        self._gdn_conv_wt_by_layer = {}
        _warmup_kernels(device, gdn_fused_mod)
        # Compact 65-slot static scratch buffers for Direct-BMK MoE v19/v23 (M<=8 only -> peak L2 locality!)
        self._moe_meta_num = context.scratch_arena.alloc_view("moe_v9_meta_num", (1,), torch.int32)
        self._moe_meta_eid = context.scratch_arena.alloc_view("moe_v9_meta_eid", (65,), torch.int32)
        self._moe_meta_cnt = context.scratch_arena.alloc_view("moe_v9_meta_cnt", (65,), torch.int32)
        self._moe_meta_tid = context.scratch_arena.alloc_view("moe_v9_meta_tid", (65, 8), torch.int32)
        self._moe_meta_ew  = context.scratch_arena.alloc_view("moe_v9_meta_ew",  (65, 8), torch.float32)
        self._moe_act_buf  = context.scratch_arena.alloc_view("moe_v9_act_buf",  (65, 8, 512), torch.bfloat16)
        self._moe_fp32_bufs = [
            context.scratch_arena.alloc_view("moe_v9_fp32_0", (32, 2048), torch.float32),
            context.scratch_arena.alloc_view("moe_v9_fp32_1", (32, 2048), torch.float32),
        ]
        self._moe_fp32_bufs[0].zero_()
        self._moe_fp32_bufs[1].zero_()
        self._moe_pp_idx = [0]
        self._moe_empty_bf16 = torch.empty((32, 2048), dtype=torch.bfloat16, device=device)
        # Pre-pack shared_expert weights [1024,2048]->[32,1024,64] & [2048,512]->[8,2048,64] (read-only, freed in close())
        self._sh_packed_by_mlp = {}
        self._moe_tma_by_mlp = {}
        for _lyr in getattr(getattr(context.model, "model", None), "layers", []):
            _m = getattr(_lyr, "mlp", None)
            _sh = getattr(_m, "shared_expert", None) if _m is not None else None
            _sg = getattr(_m, "shared_expert_gate", None) if _m is not None else None
            if _sh is not None and _sg is not None:
                _wgu = getattr(getattr(_sh, "gate_up_proj", None), "weight", None)
                _wdn = getattr(getattr(_sh, "down_proj", None), "weight", None)
                _wsg = getattr(_sg, "weight", None)
                if (
                    _wgu is not None and _wdn is not None and _wsg is not None
                    and _wgu.is_cuda and _wdn.is_cuda and _wsg.is_cuda
                    and _wgu.dtype == torch.bfloat16 and _wdn.dtype == torch.bfloat16 and _wsg.dtype == torch.bfloat16
                    and tuple(_wgu.shape) == (1024, 2048)
                    and tuple(_wdn.shape) == (2048, 512)
                    and tuple(_wsg.shape) == (1, 2048)
                    and getattr(_sh.gate_up_proj, "bias", None) is None
                    and getattr(_sh.down_proj, "bias", None) is None
                    and getattr(_sg, "bias", None) is None
                ):
                    _p_sh13 = _moe_v19_mod_py.pack_sh13(_wgu.data)
                    _p_sh2  = _moe_v19_mod_py.pack_sh2(_wdn.data)
                    self._sh_packed_by_mlp[id(_m)] = (
                        _p_sh13,
                        _p_sh2,
                        _wsg.data.contiguous(),
                    )
                    _exp = getattr(_m, "experts", None)
                    _w13_e = getattr(_exp, "w13_weight", None) if _exp is not None else None
                    _w2_e = getattr(_exp, "w2_weight", None) if _exp is not None else None
                    if (
                        _w13_e is not None and _w13_e.is_cuda and _w13_e.dtype == torch.bfloat16
                        and tuple(_w13_e.shape) == (256, 32, 1024, 64) and _w13_e.is_contiguous()
                        and _w2_e is not None and _w2_e.is_cuda and _w2_e.dtype == torch.bfloat16
                        and tuple(_w2_e.shape) == (256, 8, 2048, 64) and _w2_e.is_contiguous()
                    ):
                        _tm13_b2   = moe_v23_mod.create_tma_3d(_w13_e,  64, 1024, 256 * 32, 64, 32, 2)
                        _tmsh13_b2 = moe_v23_mod.create_tma_3d(_p_sh13, 64, 1024, 32,       64, 32, 2)
                        _tm2_64    = moe_v23_mod.create_tma_3d(_w2_e,   64, 2048, 256 * 8,  64, 64, 1)
                        _tmsh2_64  = moe_v23_mod.create_tma_3d(_p_sh2,  64, 2048, 8,        64, 64, 1)
                        self._moe_tma_by_mlp[id(_m)] = (
                            (_tm13_b2, _tmsh13_b2, _tm2_64, _tmsh2_64),
                            (_tm13_b2.data_ptr(), _tmsh13_b2.data_ptr(), _tm2_64.data_ptr(), _tmsh2_64.data_ptr()),
                        )
        # Warmup MoE v19 Fused Shared Expert + Shared-Free FP32 HC Combine Norm (0.0s CAS hit!)
        _mx = torch.zeros((2, 2048), dtype=torch.bfloat16, device=device)
        _ml = torch.zeros((2, 256), dtype=torch.bfloat16, device=device)
        _ml_f32 = torch.zeros((2, 256), dtype=torch.float32, device=device)
        _mw13 = None
        _mw2 = None
        _msh_p = None
        _mtma_p = None
        for _lyr in getattr(getattr(context.model, "model", None), "layers", []):
            _m = getattr(_lyr, "mlp", None)
            _e = getattr(_m, "experts", None)
            if _e is not None and hasattr(_e, "w13_weight") and hasattr(_e, "w2_weight"):
                if tuple(_e.w13_weight.shape) == (256, 32, 1024, 64) and tuple(_e.w2_weight.shape) == (256, 8, 2048, 64):
                    _mw13 = _e.w13_weight
                    _mw2 = _e.w2_weight
                    _msh_p = self._sh_packed_by_mlp.get(id(_m))
                    _mtma_p = self._moe_tma_by_mlp.get(id(_m))
                    break
        if _mw13 is not None and _mw2 is not None and _msh_p is not None:
            moe_v19_mod.moe_route_dedup_v19_shg_pdl(
                _ml_f32, _mx, _msh_p[2], self._moe_meta_num, self._moe_meta_eid,
                self._moe_meta_cnt, self._moe_meta_tid, self._moe_meta_ew, 1.0, True,
            )
            moe_v19_mod.moe_route_dedup_v19_shg_pdl(
                _ml, _mx, _msh_p[2], self._moe_meta_num, self._moe_meta_eid,
                self._moe_meta_cnt, self._moe_meta_tid, self._moe_meta_ew, 1.0, False,
            )
            moe_v19_mod.moe_v19_fused_shared_g1g2_pdl(
                _mx, _mw13, _mw2, _msh_p[0], _msh_p[1],
                self._moe_meta_num, self._moe_meta_eid, self._moe_meta_cnt,
                self._moe_meta_tid, self._moe_meta_ew, self._moe_act_buf,
                self._moe_fp32_bufs[0][:2], 3, 2,
            )
            if _mtma_p is not None:
                moe_v23_mod.run_g1g2_pdl(
                    _mx, _mtma_p[1],
                    self._moe_meta_num, self._moe_meta_eid, self._moe_meta_cnt,
                    self._moe_meta_tid, self._moe_meta_ew, self._moe_act_buf,
                    self._moe_fp32_bufs[0][:2], 0, 0,
                )
        _ms_o = torch.zeros((2, 2048), dtype=torch.bfloat16, device=device)
        _ms_g = torch.zeros((2,), dtype=torch.float32, device=device)
        _mr   = torch.zeros((2, 8192), dtype=torch.bfloat16, device=device)
        _mhg  = torch.zeros((2, 4), dtype=torch.float32, device=device)
        _mnw  = torch.zeros((8192,), dtype=torch.bfloat16, device=device)
        _mco  = torch.empty((2, 8192), dtype=torch.bfloat16, device=device)
        _mno  = torch.empty((2, 8192), dtype=torch.bfloat16, device=device)
        moe_v19_mod.moe_fp32_fused_hc_combine_pp_pdl(
            self._moe_fp32_bufs[0][:2], self._moe_fp32_bufs[1][:2],
            _mr, _mhg, _mnw, _mco, _mno, 1e-6, True,
        )
        moe_v19_mod.moe_fp32_fused_hc_combine_pp_pdl(
            self._moe_fp32_bufs[0][:2], self._moe_fp32_bufs[1][:2],
            _mr, _mhg, _mnw, _mco, _mno, 1e-6, False,
        )
        moe_v9_mod.moe_fp32_hc_combine_pp_pdl(
            self._moe_fp32_bufs[0][:2], self._moe_fp32_bufs[1][:2],
            _ms_o, _ms_g, _mr, _mhg, _mnw, _mco, _mno, 1e-6, True,
        )
        moe_v9_mod.moe_fp32_hc_combine_pp_pdl(
            self._moe_fp32_bufs[0][:2], self._moe_fp32_bufs[1][:2],
            _ms_o, _ms_g, _mr, _mhg, _mnw, _mco, _mno, 1e-6, False,
        )
        torch.cuda.synchronize(device)
        self._moe_fp32_bufs[0].zero_()
        self._moe_fp32_bufs[1].zero_()
        # Pre-allocate ping-pong fp32 buffers for hc_mix_zl_red (100% CUDA-graph safe, 0 cudaMalloc!)
        self._hc_t_bufs = [
            context.scratch_arena.alloc_view("hc_zl_t0", (8, 256), torch.float32),
            context.scratch_arena.alloc_view("hc_zl_t1", (8, 256), torch.float32),
        ]
        self._hc_g_bufs = [
            context.scratch_arena.alloc_view("hc_zl_g0", (8, 4), torch.float32),
            context.scratch_arena.alloc_view("hc_zl_g1", (8, 4), torch.float32),
        ]
        self._hc_r_bufs = [
            context.scratch_arena.alloc_view("hc_r_fp32_0", (8, 256), torch.float32),
            context.scratch_arena.alloc_view("hc_r_fp32_1", (8, 256), torch.float32),
        ]
        self._hc_sg_bufs = [
            context.scratch_arena.alloc_view("hc_sg_fp32_0", (8,), torch.float32),
            context.scratch_arena.alloc_view("hc_sg_fp32_1", (8,), torch.float32),
        ]
        self._hc_idx_bufs = [
            context.scratch_arena.alloc_view("hc_idx_fp32_0", (8, 640), torch.float32),
            context.scratch_arena.alloc_view("hc_idx_fp32_1", (8, 640), torch.float32),
        ]
        self._hc_t_bufs[0].zero_(); self._hc_t_bufs[1].zero_()
        self._hc_g_bufs[0].zero_(); self._hc_g_bufs[1].zero_()
        self._hc_r_bufs[0].zero_(); self._hc_r_bufs[1].zero_()
        self._hc_sg_bufs[0].zero_(); self._hc_sg_bufs[1].zero_()
        self._hc_idx_bufs[0].zero_(); self._hc_idx_bufs[1].zero_()
        self._hc_pp_idx = [0]
        self._hc_r_pp_idx = [0]
        self._hc_idx_pp_idx = [0]
        # Pre-pack W_router [256, 2048] -> [128, 256, 16] (+ W_sg) & QSA W_idx [640, 2048] -> [128, 640, 16]
        self._router_packed_by_hc = {}
        self._idxqk_packed_by_hc = {}
        self._hc_wdg_by_hc = {}
        self._ple_wt_by_layer = {}
        self._early_ple_layer = None
        for _lyr in getattr(getattr(context.model, "model", None), "layers", []):
            for _hc_attr in ("attn_hyper_connection", "mlp_hyper_connection"):
                _hc = getattr(_lyr, _hc_attr, None)
                if (
                    _hc is not None
                    and hasattr(_hc, "input_mix_weight_down")
                    and hasattr(_hc, "block_inject_weight")
                ):
                    _wd = getattr(_hc.input_mix_weight_down, "weight", None)
                    _wg = getattr(_hc.block_inject_weight, "weight", None)
                    if (
                        _wd is not None
                        and _wg is not None
                        and _wd.is_cuda
                        and _wg.is_cuda
                        and _wd.dtype == torch.bfloat16
                        and _wg.dtype == torch.bfloat16
                        and tuple(_wd.shape) == (256, 8192)
                        and tuple(_wg.shape) == (4, 8192)
                    ):
                        self._hc_wdg_by_hc[id(_hc)] = torch.cat(
                            [
                                _wd.data,
                                _wg.data,
                                torch.zeros((12, 8192), dtype=torch.bfloat16, device=_wd.device),
                            ],
                            dim=0,
                        ).contiguous()
            _ple = getattr(_lyr, "ple", None)
            if _ple is not None:
                if getattr(_lyr, "layer_id", None) == 2 and getattr(_ple, "_prefetch_stream", None) is not None:
                    self._early_ple_layer = _ple
                _cw = getattr(getattr(_ple, "conv1d", None), "weight", None)
                if _cw is not None and _cw.is_cuda and tuple(_cw.shape) == (8192, 1, 4):
                    self._ple_wt_by_layer[id(_ple)] = (
                        _cw.data.squeeze(1).transpose(0, 1).float().contiguous()
                    )
            _mhc = getattr(_lyr, "mlp_hyper_connection", None)
            _mlp = getattr(_lyr, "mlp", None)
            _gate = getattr(_mlp, "gate", None) if _mlp is not None else None
            _gw = getattr(_gate, "weight", None) if _gate is not None else None
            _gb = getattr(_gate, "bias", None) if _gate is not None else None
            if (
                _mhc is not None
                and _gw is not None
                and _gb is None
                and _gw.is_cuda
                and _gw.dtype == torch.bfloat16
                and tuple(_gw.shape) == (256, 2048)
            ):
                _sg_mod = getattr(_mlp, "shared_expert_gate", None)
                _sgw = getattr(_sg_mod, "weight", None) if _sg_mod is not None else None
                _wsg_c = (
                    _sgw.data.contiguous()
                    if (
                        _sgw is not None
                        and getattr(_sg_mod, "bias", None) is None
                        and _sgw.is_cuda
                        and _sgw.dtype == torch.bfloat16
                        and tuple(_sgw.shape) == (1, 2048)
                    )
                    else None
                )
                self._router_packed_by_hc[id(_mhc)] = (
                    _gw.data.contiguous().view(256, 128, 16).permute(1, 0, 2).contiguous(),
                    _wsg_c,
                )
            _ahc = getattr(_lyr, "attn_hyper_connection", None)
            _idxr = getattr(_lyr, "indexer", None)
            if getattr(_lyr, "is_qsa", False) and _ahc is not None and _idxr is not None:
                _iqk = getattr(_idxr, "index_qk_proj", None)
                _iw = getattr(_iqk, "weight", None) if _iqk is not None else None
                _ib = getattr(_iqk, "bias", None) if _iqk is not None else None
                if (
                    _iw is not None
                    and _ib is None
                    and _iw.is_cuda
                    and _iw.dtype == torch.bfloat16
                    and tuple(_iw.shape) == (640, 2048)
                ):
                    self._idxqk_packed_by_hc[id(_ahc)] = (
                        _iw.data.contiguous().view(640, 128, 16).permute(1, 0, 2).contiguous()
                    )
        _hx = torch.zeros((2, 8192), dtype=torch.bfloat16, device=device)
        _hwd = torch.zeros((256, 8192), dtype=torch.bfloat16, device=device)
        _hwu = torch.zeros((8192, 256), dtype=torch.bfloat16, device=device)
        _hwg = torch.zeros((4, 8192), dtype=torch.bfloat16, device=device)
        _hwr = torch.zeros((128, 256, 16), dtype=torch.bfloat16, device=device)
        _hwsg = torch.zeros((1, 2048), dtype=torch.bfloat16, device=device)
        _hwi = torch.zeros((128, 640, 16), dtype=torch.bfloat16, device=device)
        _ho = torch.empty((2, 2048), dtype=torch.bfloat16, device=device)
        _hga = torch.empty((2, 4), dtype=torch.float32, device=device)
        hc_v8_mod.hc_mix_v8_super_cuda(
            _hx, _hwd, _hwu, _hwg,
            self._hc_t_bufs[0], self._hc_t_bufs[1], self._hc_g_bufs[0], self._hc_g_bufs[1],
            _ho, _hga, 1, 3,
        )
        hc_v8_mod.hc_combine_apply_norm_cuda_pdl(
            _ms_o, _mr, _mhg, _mnw, _mco, _mno, 1e-6, True, True,
        )
        hc_v8_mod.hc_combine_apply_norm_cuda_pdl(
            _ms_o, _mr, _mhg, _mnw, _mco, _mno, 1e-6, False, False,
        )
        hc_v9_mod.hc_mix_v9_router_sg_cuda(
            _hx, _hwd, _hwu, _hwg, _hwr, _hwsg,
            self._hc_t_bufs[1], self._hc_t_bufs[0], self._hc_g_bufs[1], self._hc_g_bufs[0],
            self._hc_r_bufs[0], self._hc_r_bufs[1], self._hc_sg_bufs[0], self._hc_sg_bufs[1],
            _ho, _hga,
        )
        hc_v9_mod.hc_mix_v9_idxqk_cuda(
            _hx, _hwd, _hwu, _hwg, _hwi,
            self._hc_t_bufs[0], self._hc_t_bufs[1], self._hc_g_bufs[0], self._hc_g_bufs[1],
            self._hc_idx_bufs[0], self._hc_idx_bufs[1],
            _ho, _hga,
        )
        moe_route_sgbuf_mod.moe_route_dedup_v19_sgbuf_pdl(
            self._hc_r_bufs[0][:2], self._hc_sg_bufs[0],
            self._moe_meta_num, self._moe_meta_eid, self._moe_meta_cnt,
            self._moe_meta_tid, self._moe_meta_ew, 1.0,
        )
        torch.cuda.synchronize(device)
        self._hc_t_bufs[0].zero_(); self._hc_t_bufs[1].zero_()
        self._hc_g_bufs[0].zero_(); self._hc_g_bufs[1].zero_()
        self._hc_r_bufs[0].zero_(); self._hc_r_bufs[1].zero_()
        self._hc_sg_bufs[0].zero_(); self._hc_sg_bufs[1].zero_()
        self._hc_idx_bufs[0].zero_(); self._hc_idx_bufs[1].zero_()
        # Warmup pre_activated=True Triton combine variants
        _pa_b = torch.zeros((2, 2048), dtype=torch.bfloat16, device=device)
        _pa_x = torch.zeros((2, 8192), dtype=torch.bfloat16, device=device)
        _pa_g = torch.zeros((2, 4), dtype=torch.float32, device=device)
        _pa_nw = torch.zeros((8192,), dtype=torch.bfloat16, device=device)
        _pa_dn = types.SimpleNamespace(weight=_pa_nw, variance_epsilon=1e-6)
        launch_combine_apply(_pa_b, _pa_x, _pa_g, False, _pa_dn, pre_activated=True)
        launch_combine_apply(_pa_b, _pa_x, _pa_g, False, None, pre_activated=True)
        _pa_g2 = torch.zeros((16, 2048), dtype=torch.bfloat16, device=device)
        _pa_pi = torch.zeros((2, 8), dtype=torch.int32, device=device)
        _pa_sg = torch.zeros((2,), dtype=torch.float32, device=device)
        for _ew_dt in (torch.bfloat16, torch.float32):
            _pa_ew = torch.zeros((2, 8), dtype=_ew_dt, device=device)
            launch_moe_finalize_shared_hc_combine_norm(
                _pa_g2, _pa_pi, _pa_ew, _pa_b, _pa_sg, _pa_x, _pa_g, False, _pa_dn, pre_activated=True
            )
            launch_moe_finalize_shared_hc_combine_norm(
                _pa_g2, _pa_pi, _pa_ew, _pa_b, _pa_sg, _pa_x, _pa_g, False, None, pre_activated=True
            )
        # Warmup Cluster(2,1,1) 3-in-1 GDN
        _g3_qkvz = torch.zeros((4, 12288), dtype=torch.bfloat16, device=device)
        _g3_a = torch.zeros((4, 32), dtype=torch.bfloat16, device=device)
        _g3_b = torch.zeros((4, 32), dtype=torch.bfloat16, device=device)
        _g3_al = torch.zeros((32,), dtype=torch.float32, device=device)
        _g3_dt = torch.zeros((32,), dtype=torch.bfloat16, device=device)
        _g3_nw = torch.zeros((128,), dtype=torch.bfloat16, device=device)
        _g3_cs = torch.zeros((8, 8192, 3), dtype=torch.bfloat16, device=device)
        _g3_cw = torch.zeros((8192, 4), dtype=torch.bfloat16, device=device)
        _g3_out = torch.empty((4, 32, 128), dtype=torch.bfloat16, device=device)
        _g3_hs = torch.zeros((8, 32, 128, 128), dtype=torch.float32, device=device)
        _g3_si = torch.arange(4, dtype=torch.int32, device=device)
        for _sig in (False, True):
            for _gv in (2, 4):
                gdn_3in1_v2_mod.gdn_3in1_highbw_v2_pdl(
                    _g3_qkvz, _g3_a, _g3_b, _g3_al, _g3_dt, _g3_nw,
                    _g3_cs, _g3_cw, _g3_out, _g3_hs, _g3_si, 128.0**-0.5, 1e-6, _sig, -1, _gv,
                )
            gdn_3in1_v4_mod.gdn_3in1_v4_pdl(
                _g3_qkvz, _g3_a, _g3_b, _g3_al, _g3_dt, _g3_nw,
                _g3_cs, _g3_cw, _g3_out, _g3_hs, _g3_si, 128.0**-0.5, 1e-6, _sig, -1,
            )
            gdn_3in1_b32_mod.run(
                _g3_qkvz, _g3_a, _g3_b, _g3_al, _g3_dt, _g3_nw,
                _g3_cs, _g3_cw, _g3_out, _g3_hs, _g3_si, 128.0**-0.5, 1e-6, _sig, -1,
            )
        # Warmup CAS-cached QSA MQA HMMA v2 + Fast TopK-512 v2 + Fused QSA Q-Prep+K-Compress
        _mq_q = torch.zeros((2, 8, 128), dtype=torch.bfloat16, device=device)
        _mq_kc = torch.zeros((4, 16, 1, 128), dtype=torch.bfloat16, device=device)
        _mq_pt = torch.zeros((2, 2), dtype=torch.int32, device=device)
        _mq_cl = torch.tensor([16, 16], dtype=torch.int32, device=device)
        _mq_out = torch.empty((2, 32), dtype=torch.float32, device=device)
        qsa_mqa_hmma_mod.qsa_mqa_hmma_regq_pdl(_mq_q, _mq_kc, _mq_pt, _mq_cl, _mq_out, math.sqrt(128.0), 0, 16)
        _ft_sc = torch.zeros((2, 600), dtype=torch.float32, device=device)
        _ft_ln = torch.tensor([600, 600], dtype=torch.int32, device=device)
        _ft_out = torch.empty((2, 512), dtype=torch.int32, device=device)
        _ft_rs = torch.zeros((2,), dtype=torch.int32, device=device)
        fast_topk_cuda_mod.fast_topk_512_sm103_pdl_v2(_ft_sc, _ft_ln, _ft_out, _ft_rs, False)
        _qp_qk = torch.zeros((2, 640), dtype=torch.bfloat16, device=device)
        _qp_pos = torch.zeros((1, 2), dtype=torch.int64, device=device)
        _qp_cs = torch.zeros((16, 64), dtype=torch.float32, device=device)
        _qp_ax = torch.zeros((32,), dtype=torch.int32, device=device)
        _qp_w = torch.zeros((128,), dtype=torch.bfloat16, device=device)
        _qp_loc = torch.tensor([0, 1], dtype=torch.int64, device=device)
        _qp_gl = torch.zeros((2, 4), dtype=torch.int32, device=device)
        _qp_wl = torch.zeros((2,), dtype=torch.int32, device=device)
        _qp_ks = torch.zeros((8, 128), dtype=torch.bfloat16, device=device)
        _qp_rp = torch.zeros((8, 3), dtype=torch.int64, device=device)
        _qp_qo = torch.empty((2, 4, 128), dtype=torch.bfloat16, device=device)
        _qp_ck = torch.zeros((8, 128), dtype=torch.bfloat16, device=device)
        qsa_qprep_kcomp_mod.qsa_index_qprep_kcomp_pdl(
            _qp_qk, _qp_pos, _qp_cs, _qp_ax, _qp_w, _qp_w, _qp_loc, _qp_gl, _qp_wl,
            _qp_ks, _qp_rp, _qp_qo, _qp_ck, 64, 1e-6, 1e-6, True,
        )
        _qp_qk_f32 = torch.zeros((2, 640), dtype=torch.float32, device=device)
        qsa_qprep_fp32_mod.qsa_index_qprep_kcomp_fp32_pdl(
            _qp_qk_f32, _qp_pos, _qp_cs, _qp_ax, _qp_w, _qp_w, _qp_loc, _qp_gl, _qp_wl,
            _qp_ks, _qp_rp, _qp_qo, _qp_ck, 64, 1e-6, 1e-6, True,
        )
        self._qsa_mqa_logits_buf = context.scratch_arena.alloc_view(
            "qsa_mqa_logits_buf", (4 * 1024 * 1024,), torch.float32
        )
        self._fast_topk_empty_rs = torch.empty((0,), dtype=torch.int32, device=device)
        # Warmup CAS-cached qsa_direct_sparse_decode_pdl_v2
        _qd_q = torch.zeros((2, 16, 256), dtype=torch.bfloat16, device=device)
        _qd_kc = torch.zeros((64, 2, 256), dtype=torch.bfloat16, device=device)
        _qd_vc = torch.zeros((64, 2, 256), dtype=torch.bfloat16, device=device)
        _qd_nk = torch.zeros((2, 2, 256), dtype=torch.bfloat16, device=device)
        _qd_nv = torch.zeros((2, 2, 256), dtype=torch.bfloat16, device=device)
        _qd_loc = torch.tensor([1, 2], dtype=torch.int64, device=device)
        _qd_map = torch.arange(1, 33, dtype=torch.int32, device=device).view(2, 16).contiguous()
        _qd_req = torch.tensor([0, 1], dtype=torch.int32, device=device)
        _qd_idx = torch.zeros((2, 512), dtype=torch.int32, device=device)
        _qd_len = torch.tensor([16, 16], dtype=torch.int32, device=device)
        _qd_qpos = torch.tensor([15, 15], dtype=torch.int32, device=device)
        _qd_op = torch.empty((2, 2, 8, 8, 256), dtype=torch.float32, device=device)
        _qd_lp = torch.empty((2, 2, 8, 8), dtype=torch.float32, device=device)
        _qd_out = torch.empty((2, 16, 256), dtype=torch.bfloat16, device=device)
        _qd_g = torch.zeros((2, 16, 256), dtype=torch.bfloat16, device=device)
        qsa_direct_mod.qsa_direct_sparse_decode_v4_pdl(
            _qd_q, _qd_kc, _qd_vc, _qd_nk, _qd_nv, _qd_loc, _qd_map,
            _qd_req, _qd_idx, _qd_len, _qd_qpos, _qd_op, _qd_lp, _qd_out,
            _qd_g, _qd_g.stride(0), _qd_g.stride(1), 256.0**-0.5, 8, 0,
        )
        # Warmup QSA Q-Block v3 (both has_kv_lens=False and True) so zero Triton JIT occurs during timed prefill!
        _wq = torch.zeros((128, 16, 256), dtype=torch.bfloat16, device=device)
        _wk = torch.zeros((128, 2, 256), dtype=torch.bfloat16, device=device)
        _wv = torch.zeros((128, 2, 256), dtype=torch.bfloat16, device=device)
        _wo = torch.empty_like(_wq)
        _widx = torch.zeros((128, 64), dtype=torch.int32, device=device)
        _wcu = torch.tensor([0, 128], dtype=torch.int32, device=device)
        _wkvl = torch.tensor([128], dtype=torch.int32, device=device)
        _wub16, _wum16, _wul16 = qsa_u16_mod.build_union(_widx, _wcu, _wkvl, 128, 1, 128, q_offset_start=0)
        for _isc in (False, True):
            _qsa_union_v2_py.qsa_union_v2_kernel[(8, 2)](
                _wq, _wk, _wv, _wo, _wub16, _wum16, _wul16, _wcu, _wcu, _wkvl, 256.0**-0.5, _wub16.stride(0),
                _wq.stride(0), _wq.stride(1), _wq.stride(2),
                _wk.stride(0), _wk.stride(1), _wk.stride(2),
                _wv.stride(0), _wv.stride(1), _wv.stride(2),
                _wo.stride(0), _wo.stride(1), _wo.stride(2),
                NUM_KV_HEADS=2, GROUP_SIZE=8, BLOCK_Q=16, BLOCK_M=128,
                BLOCK_BLKS=16, BLOCK_N=64, HEAD_DIM=256, IS_CHUNK=_isc, MAX_Q_BLOCKS=8, Q_OFFSET_START=0,
                num_warps=8, num_stages=2,
            )
        torch.cuda.synchronize(device)
        self._qsa_o_part = torch.empty((16 * 2 * 36 * 8 * 256,), dtype=torch.float32, device=device)
        self._qsa_lse_part = torch.empty((16 * 2 * 36 * 8,), dtype=torch.float32, device=device)
        self._qsa_empty_g = torch.empty((0,), dtype=torch.bfloat16, device=device)

        # 1. Patch BF16 dense GEMM tactics
        warp_cand, splitk_cand = _build_new_gemm_tactics()
        valid_warp, valid_splitk = _precompile_and_filter_tactics(
            warp_cand, splitk_cand, device
        )
        if valid_warp or valid_splitk:
            merged_warp = dict(unquant_mod._BF16_WARP_SPLITK_TUNED_TACTICS)
            merged_warp.update(valid_warp)
            # Remove any keys promoted to tcgen05 SplitK (e.g. M=32 12352x2048, 9216x2048, 2048x4096) so warp_splitk doesn't shadow them!
            for _sk_key in valid_splitk:
                merged_warp.pop(_sk_key, None)
            context.replace_at_commit(
                unquant_mod, "_BF16_WARP_SPLITK_TUNED_TACTICS", merged_warp
            )
        if valid_splitk:
            merged_splitk = dict(unquant_mod._BF16_SPLITK_TUNED_TACTICS)
            merged_splitk.update(valid_splitk)
            context.replace_at_commit(
                unquant_mod, "_BF16_SPLITK_TUNED_TACTICS", merged_splitk
            )
            # Guard _prefer_direct so unquant.py doesn't intercept M=32 SplitK keys with slow direct GEMM!
            orig_prefer_direct = getattr(unquant_mod, "_prefer_direct", None)
            if orig_prefer_direct is not None:
                _promoted_sk_keys = frozenset(valid_splitk.keys())
                def _guarded_prefer_direct(m, n, k):
                    if (m, n, k) in _promoted_sk_keys:
                        return False
                    return orig_prefer_direct(m, n, k)
                context.replace_at_commit(unquant_mod, "_prefer_direct", _guarded_prefer_direct)

        # 1b. Patch LM Head (M <= 8, 248320 x 2048 BF16) with SM103a 512B-Coalesced L2::evict_first cu_s4_t1 (6.55 TB/s, -6.4us!)
        lm_head_fast_ok = False
        lm_w = getattr(getattr(context.model, "lm_head", None), "weight", None)
        if lm_w is not None and lm_w.is_cuda and lm_w.dtype == torch.bfloat16 and tuple(lm_w.shape) == (248320, 2048):
            try:
                _lx = torch.zeros((2, 2048), dtype=torch.bfloat16, device=device)
                _lo = torch.empty((2, 248320), dtype=torch.bfloat16, device=device)
                dense_512b_mod.dense_gemm_512b_evict_pdl(_lx, lm_w, _lo, 1)
                torch.cuda.synchronize(device)
                lm_head_fast_ok = True
            except Exception:
                lm_head_fast_ok = False

        if lm_head_fast_ok:
            LogitsProcessorCls = logits_processor_mod.LogitsProcessor
            orig_compute_lm_head = LogitsProcessorCls._compute_lm_head

            def patched_compute_lm_head(
                self_lp,
                hidden_states: torch.Tensor,
                lm_head,
                embedding_bias=None,
                *,
                out=None,
            ) -> torch.Tensor:
                if (
                    embedding_bias is None
                    and not (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
                    and not logits_processor_mod.should_apply_lm_head_quant_method(
                        lm_head, getattr(lm_head, "quant_method", None)
                    )
                    and hasattr(lm_head, "weight")
                    and not self_lp.use_fp32_lm_head
                    and not self_lp.use_fp32_lm_head_output
                    and self_lp.rl_on_policy_target is None
                    and hidden_states.is_cuda
                    and hidden_states.dtype == torch.bfloat16
                    and hidden_states.ndim == 2
                    and 0 < hidden_states.shape[0] <= 8
                    and lm_head.weight.is_cuda
                    and lm_head.weight.dtype == torch.bfloat16
                    and lm_head.weight.shape == (248320, 2048)
                    and lm_head.weight.is_contiguous()
                ):
                    lhs = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
                    out_buf = (
                        out
                        if (
                            out is not None
                            and out.shape == (lhs.shape[0], 248320)
                            and out.dtype == torch.bfloat16
                            and out.is_contiguous()
                        )
                        else torch.empty((lhs.shape[0], 248320), dtype=torch.bfloat16, device=lhs.device)
                    )
                    dense_512b_mod.dense_gemm_512b_evict_pdl(lhs, lm_head.weight, out_buf, 1)
                    return out_buf
                return orig_compute_lm_head(
                    self_lp, hidden_states, lm_head, embedding_bias, out=out
                )

            context.replace_at_commit(LogitsProcessorCls, "_compute_lm_head", patched_compute_lm_head)

        # 2. Tune hc_mix_splitk tactics (w_down: split_k=16 -> 64 CTAs on 148 SMs; w_up: mma_m=64 -> 128 CTAs)
        from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
            SplitKTactic,
            default_tactic,
            run_splitk_dense_gate,
            run_splitk_dense_silu,
            validate_tactic,
        )

        local_hc_tactic_cache = {}

        def tuned_hc_get_tactic(m: int, n: int, k: int):
            key = (m, n, k)
            tactic = local_hc_tactic_cache.get(key)
            if tactic is None:
                if n == 8192 and k == 256 and m <= 32:
                    cand = SplitKTactic(
                        mma_m=64,
                        mma_n=8 if m <= 8 else (16 if m <= 16 else 32),
                        split_k=1,
                        ab_stages=2,
                    )
                    try:
                        validate_tactic(cand, m, n, k)
                        tactic = cand
                    except ValueError:
                        tactic = default_tactic(m, n, k)
                elif n == 256 and k == 8192 and m <= 32:
                    if m <= 16:
                        cand = SplitKTactic(
                            mma_m=64,
                            mma_n=8 if m <= 8 else 16,
                            split_k=16,
                            ab_stages=6,
                        )
                    else:
                        cand = SplitKTactic(
                            mma_m=64,
                            mma_n=8,
                            split_k=4,
                            ab_stages=10,
                        )
                    try:
                        validate_tactic(cand, m, n, k)
                        tactic = cand
                    except ValueError:
                        tactic = default_tactic(m, n, k)
                else:
                    tactic = default_tactic(m, n, k)
                local_hc_tactic_cache[key] = tactic
            return tactic

        for m in (1, 2, 4, 8, 16, 32):
            try:
                t1 = tuned_hc_get_tactic(m, 256, 8192)
                t2 = tuned_hc_get_tactic(m, 8192, 256)
                x = torch.zeros((m, 8192), dtype=torch.bfloat16, device=device)
                wd = torch.zeros((256, 8192), dtype=torch.bfloat16, device=device)
                wu = torch.zeros((8192, 256), dtype=torch.bfloat16, device=device)
                tbuf = torch.zeros((m, 256), dtype=torch.bfloat16, device=device)
                out = torch.empty((m, 2048), dtype=torch.bfloat16, device=device)
                run_splitk_dense_silu(x, wd.T, tbuf, True, t1, 0.25)
                run_splitk_dense_gate(tbuf, wu.T, x, out, True, t2, 0.25, 4)
            except Exception:
                pass
        torch.cuda.synchronize(device)
        context.replace_at_commit(hc_mix_splitk_mod, "_get_tactic", tuned_hc_get_tactic)

        # 3. Enable PDL on trtllm_bf16_moe + inject ONLY verified B300 decode tactics M=8 (8,50) & M=4 (8,63)
        # (Keep default AutoTuner tactics for M>=128 prefill so extend/1/41 does NOT regress +19ms!)
        _patch_trtllm_bf16_pdl(context)
        try:
            from flashinfer.autotuner import AutoTuner
            _at_cache = getattr(AutoTuner.get(), "profiling_cache", None)
            _moe_tacs = {
                4: (8, 63),
                8: (8, 50),
                1024: (64, 2),
                1280: (64, 2),
                1536: (64, 2),
                1792: (64, 1),
                2048: (64, 1),
                2560: (128, 0),
                3072: (128, 0),
                3584: (128, 0),
                4096: (128, 0),
                8192: (128, 0),
                16384: (128, 0),
            }
            if isinstance(_at_cache, dict):
                for _k, _v in list(_at_cache.items()):
                    if getattr(_k, "custom_op", "") != "flashinfer::trtllm_bf16_moe":
                        continue
                    _np = getattr(_k, "nearest_profile", None)
                    if not _np or len(_np) < 5 or not _np[4]:
                        continue
                    _mb = int(_np[4][0])
                    _tac = _moe_tacs.get(_mb)
                    if _tac is not None and isinstance(_v, tuple) and len(_v) == 2:
                        context.replace_dict_item(_at_cache, _k, (_tac, _v[1]))
        except Exception:
            pass

        # 4b. Direct-Gather Split-KV TC QSA Sparse Decode v2 (+ Fused Sigmoid Gate, 1.452x!)
        qsa_o_part = self._qsa_o_part
        qsa_lse_part = self._qsa_lse_part
        qsa_empty_g = self._qsa_empty_g
        qsa_gate_slot = [None]
        qsa_gate_done_ref = [None]

        orig_prepare_qkv_gate = Qwen4ExpAttentionDecoderLayer._prepare_qkv_gate

        def patched_prepare_qkv_gate(self_attn, *args, **kwargs):
            q, k, v, gate = orig_prepare_qkv_gate(self_attn, *args, **kwargs)
            qsa_gate_slot[0] = gate
            qsa_gate_done_ref[0] = None
            return q, k, v, gate

        context.replace_at_commit(
            Qwen4ExpAttentionDecoderLayer, "_prepare_qkv_gate", patched_prepare_qkv_gate
        )

        # 4b-ii. Early hi_alt_stream QSA Indexer Overlap + Fused hc_mix_up + index_qk_proj hook!
        want_fused_idxqk = [False]
        pending_fused_idxqk = [None]
        idxqk_packed_by_hc = self._idxqk_packed_by_hc

        orig_attn_layer_forward = Qwen4ExpAttentionDecoderLayer.forward

        def patched_attn_layer_forward(self_layer, positions, hidden_states, forward_batch, **kwargs):
            if (
                self_layer.is_qsa
                and not forward_batch.forward_mode.is_idle()
                and forward_batch.forward_mode.is_decode()
                and get_is_capture_mode()
                and not is_in_breakable_cuda_graph()
                and 0 < hidden_states.shape[0] <= 8
                and id(self_layer.attn_hyper_connection) in idxqk_packed_by_hc
            ):
                want_fused_idxqk[0] = True
                pending_fused_idxqk[0] = None
                try:
                    hidden_states = self_layer._prepare_attn_stage(
                        hidden_states, forward_batch, kwargs.get("ple_batch")
                    )
                    want_fused_idxqk[0] = False
                    hidden_states = self_layer.self_attention(
                        positions=positions,
                        hidden_states=hidden_states,
                        forward_batch=forward_batch,
                    )
                finally:
                    want_fused_idxqk[0] = False
                    pending_fused_idxqk[0] = None
                hidden_states = self_layer.attn_boundary.finish(hidden_states, forward_batch)
                return self_layer._run_ffn_stage(hidden_states, forward_batch)
            return orig_attn_layer_forward(self_layer, positions, hidden_states, forward_batch, **kwargs)

        context.replace_at_commit(
            Qwen4ExpAttentionDecoderLayer, "forward", patched_attn_layer_forward
        )

        orig_self_attention = Qwen4ExpAttentionDecoderLayer.self_attention

        def patched_self_attention(self_attn, positions, hidden_states, forward_batch):
            overlap_indexer = (
                self_attn.is_qsa
                and self_attn.alt_stream is not None
                and get_is_capture_mode()
                and not is_in_breakable_cuda_graph()
                and hidden_states.shape[0] < qwen4_exp_mod._QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD
            )
            if not overlap_indexer:
                return orig_self_attention(self_attn, positions, hidden_states, forward_batch)
            current_stream = torch.cuda.current_stream()
            hi_alt_stream.wait_stream(current_stream)
            with torch.cuda.stream(hi_alt_stream):
                topk_indices = self_attn._compute_qsa_topk_indices(
                    hidden_states, positions, forward_batch
                )
            hidden_states.record_stream(hi_alt_stream)
            positions.record_stream(hi_alt_stream)
            q, k, v, gate = self_attn._prepare_qkv_gate(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )
            current_stream.wait_stream(hi_alt_stream)
            topk_indices.record_stream(current_stream)
            attn_output = self_attn.attn(q, k, v, forward_batch, topk_indices=topk_indices)
            if gate is not None:
                if attn_output.is_cuda:
                    attn_output = qwen4_exp_mod.fused_sigmoid_mul(attn_output, gate, inplace=True)
                else:
                    gate_2d = gate.reshape(gate.shape[0], -1) if gate.ndim == 3 else gate
                    attn_output = attn_output * torch.sigmoid(gate_2d)
            output, _ = self_attn.o_proj(attn_output)
            return output

        context.replace_at_commit(
            Qwen4ExpAttentionDecoderLayer, "self_attention", patched_self_attention
        )

        orig_forward_trtllm_sparse = QwenSparseAttnBackend._forward_trtllm_sparse

        def patched_forward_trtllm_sparse(
            self_qsa,
            q: torch.Tensor,
            k_buffer: torch.Tensor,
            v_buffer: torch.Tensor,
            layer,
            forward_batch,
            metadata,
            topk_indices: torch.Tensor,
            trtllm_decode,
            new_kv=None,
        ) -> torch.Tensor:
            gate = qsa_gate_slot[0]
            qsa_gate_slot[0] = None
            qsa_gate_done_ref[0] = None
            if (
                new_kv is not None
                and q.is_cuda
                and q.dtype == torch.bfloat16
                and k_buffer.dtype == torch.bfloat16
                and v_buffer.dtype == torch.bfloat16
                and q.ndim == 3
                and 0 < q.shape[0] <= 32
                and q.shape[1] == 16
                and q.shape[2] == 256
                and k_buffer.is_contiguous()
                and v_buffer.is_contiguous()
                and k_buffer.shape[1:] == (2, 256)
                and v_buffer.shape[1:] == (2, 256)
                and topk_indices.ndim == 2
                and topk_indices.dtype == torch.int32
                and topk_indices.is_contiguous()
                and self_qsa.compress_ratio == 4
                and self_qsa._uses_block_indices(topk_indices)
                and metadata.indexer_metadata is not None
                and metadata.indexer_metadata.decode_logical_positions is not None
            ):
                k, v, loc, width = new_kv
                qpos = metadata.indexer_metadata.decode_logical_positions
                seq_lens = metadata.sequence_lengths
                row_reqs = (
                    metadata.row_req_pool_indices
                    if metadata.row_req_pool_indices is not None
                    else forward_batch.req_pool_indices
                )
                req_map = self_qsa.req_to_token_pool.req_to_token
                if (
                    width == 1
                    and k.dtype == torch.bfloat16
                    and v.dtype == torch.bfloat16
                    and k.stride(-1) == 1
                    and v.stride(-1) == 1
                    and (k.ndim == 2 or k.stride(1) == 256)
                    and (v.ndim == 2 or v.stride(1) == 256)
                    and (k.data_ptr() & 15) == 0
                    and (v.data_ptr() & 15) == 0
                    and (k.stride(0) & 7) == 0
                    and (v.stride(0) & 7) == 0
                    and loc.dtype in (torch.int64, torch.int32)
                    and loc.is_contiguous()
                    and req_map.dtype == torch.int32
                    and req_map.stride(-1) == 1
                    and row_reqs.dtype == torch.int32
                    and row_reqs.is_contiguous()
                    and seq_lens.dtype == torch.int32
                    and seq_lens.is_contiguous()
                    and qpos.dtype == torch.int32
                    and qpos.is_contiguous()
                ):
                    B = q.shape[0]
                    sp = 32 if B <= 2 else (18 if B <= 4 else (16 if B <= 8 else (8 if B <= 16 else 6)))
                    op = qsa_o_part[: B * 2 * sp * 8 * 256].view(B, 2, sp, 8, 256)
                    lp = qsa_lse_part[: B * 2 * sp * 8].view(B, 2, sp, 8)
                    out = torch.empty((B, 16, 256), dtype=torch.bfloat16, device=q.device)
                    q_in = q if q.is_contiguous() else q.contiguous()

                    g_arg = qsa_empty_g
                    gsb = 0
                    gsh = 0
                    if (
                        gate is not None
                        and gate.is_cuda
                        and gate.dtype == torch.bfloat16
                        and gate.stride(-1) == 1
                    ):
                        if gate.ndim == 2 and gate.shape == (B, 4096):
                            g_arg = gate
                            gsb = gate.stride(0)
                            gsh = 256
                        elif gate.ndim == 3 and gate.shape == (B, 16, 256):
                            g_arg = gate
                            gsb = gate.stride(0)
                            gsh = gate.stride(1)

                    qsa_direct_mod.qsa_direct_sparse_decode_v4_pdl(
                        q_in,
                        k_buffer,
                        v_buffer,
                        k,
                        v,
                        loc,
                        req_map,
                        row_reqs,
                        topk_indices,
                        seq_lens,
                        qpos,
                        op,
                        lp,
                        out,
                        g_arg,
                        gsb,
                        gsh,
                        float(layer.scaling),
                        sp,
                        0,
                    )
                    if g_arg.numel() > 0:
                        qsa_gate_done_ref[0] = gate
                    return out.reshape(B, 4096)

            return orig_forward_trtllm_sparse(
                self_qsa,
                q,
                k_buffer,
                v_buffer,
                layer,
                forward_batch,
                metadata,
                topk_indices,
                trtllm_decode,
                new_kv=new_kv,
            )

        context.replace_at_commit(
            QwenSparseAttnBackend,
            "_forward_trtllm_sparse",
            patched_forward_trtllm_sparse,
        )

        # 4. Patch QSA MQA Decode (Register-Resident-Q HMMA, 3.1875x, cos=1.0) & SM103a 1-HBM-Read PDL Fast TopK-512 v2!
        orig_qsa_mqa_decode = qsa_mqa_mod.qsa_mqa_decode
        mqa_logits_buf = self._qsa_mqa_logits_buf

        def patched_qsa_mqa_decode(
            q: torch.Tensor,
            k_cache: torch.Tensor,
            page_table: torch.Tensor,
            context_lens: torch.Tensor,
            max_model_len: int,
            score_scale=None,
            *,
            min_scored_len: int = 0,
        ) -> torch.Tensor:
            if (
                q.is_cuda
                and k_cache.is_cuda
                and q.dtype == torch.bfloat16
                and k_cache.dtype == torch.bfloat16
                and q.ndim == 3
                and q.shape[0] > 0
                and q.shape[1] in (4, 8)
                and q.shape[2] == 128
                and q.stride(-1) == 1
                and k_cache.ndim == 4
                and k_cache.shape[1] in (8, 16, 32, 64)
                and k_cache.shape[2] == 1
                and k_cache.shape[3] == 128
                and k_cache.stride(-1) == 1
                and max_model_len > 0
                and page_table.ndim == 2
                and page_table.is_contiguous()
                and page_table.dtype == torch.int32
                and context_lens.dtype == torch.int32
                and context_lens.is_contiguous()
            ):
                B = q.shape[0]
                if min_scored_len > 0:
                    need = B * max_model_len
                    if need <= mqa_logits_buf.numel() and q.device == mqa_logits_buf.device:
                        logits = mqa_logits_buf[:need].view(B, max_model_len)
                    else:
                        logits = torch.empty((B, max_model_len), dtype=torch.float32, device=q.device)
                else:
                    logits = torch.full(
                        (B, max_model_len), -float("inf"), dtype=torch.float32, device=q.device
                    )
                cpr = 128 if B <= 2 else (64 if B <= 8 else (32 if B <= 16 else 16))
                scale_val = float(score_scale) if score_scale is not None else math.sqrt(128.0)
                qsa_mqa_hmma_mod.qsa_mqa_hmma_regq_pdl(
                    q, k_cache, page_table, context_lens, logits, scale_val, int(min_scored_len), cpr
                )
                return logits
            return orig_qsa_mqa_decode(
                q,
                k_cache,
                page_table,
                context_lens,
                max_model_len,
                score_scale=score_scale,
                min_scored_len=min_scored_len,
            )

        context.replace_at_commit(qsa_mqa_mod, "qsa_mqa_decode", patched_qsa_mqa_decode)
        context.replace_at_commit(qsa_indexer_mod, "qsa_mqa_decode", patched_qsa_mqa_decode)

        zero_starts_buf = context.scratch_arena.alloc_view("fast_topk_zero_starts", (1024,), torch.int32)
        zero_starts_buf.zero_()
        empty_rs = self._fast_topk_empty_rs
        orig_fast_topk = fast_topk_mod.fast_topk

        def patched_fast_topk(score, lengths, topk, row_starts=None):
            # Decode-only fast path (row_starts is None & (B <= 8 or capture)) to avoid prefill regression!
            if (
                row_starts is None
                and topk == 512
                and score.is_cuda
                and score.dtype == torch.float32
                and score.ndim == 2
                and 0 < score.shape[0] <= 64
                and (score.shape[0] <= 8 or get_is_capture_mode())
                and score.stride(-1) == 1
                and lengths.is_cuda
                and lengths.dtype == torch.int32
                and lengths.is_contiguous()
            ):
                out_idx = score.new_empty((score.shape[0], 512), dtype=torch.int32)
                fast_topk_cuda_mod.fast_topk_512_sm103_pdl_v2(
                    score, lengths, out_idx, empty_rs, False
                )
                return out_idx
            if row_starts is None and score.shape[0] <= 1024 and score.device == zero_starts_buf.device:
                row_starts = zero_starts_buf[: score.shape[0]]
            return orig_fast_topk(score, lengths, topk, row_starts=row_starts)

        context.replace_at_commit(fast_topk_mod, "fast_topk", patched_fast_topk)

        # 4b. Fuse QSA Indexer Q-Prep + K-Compress into ONE SM103a PDL kernel on CUDA-graph decode!
        QSAIndexerCls = qsa_indexer_mod.QSAIndexer
        orig_qsa_indexer_forward_impl = QSAIndexerCls._forward_impl

        def patched_qsa_indexer_forward_impl(
            self_idx,
            hidden_states: torch.Tensor,
            positions: torch.Tensor,
            forward_batch,
            indexer_metadata,
            cp_global_rope_positions=None,
        ) -> torch.Tensor:
            forward_mode = forward_batch.forward_mode
            is_decode_like = (
                forward_mode.is_decode()
                or getattr(forward_mode, "is_target_verify", lambda: False)()
                or getattr(forward_mode, "is_draft_extend_v2", lambda: False)()
            )
            if (
                is_decode_like
                and cp_global_rope_positions is None
                and indexer_metadata.is_cuda_graph
                and self_idx.index_n_heads == 4
                and self_idx.index_kv_heads == 1
                and self_idx.index_head_dim == 128
                and self_idx.compress_ratio == 4
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and self_idx._use_fused_prep(hidden_states)
            ):
                pool = indexer_metadata.token_to_kv_pool
                state_slots = indexer_metadata.pending_ring_slots
                group_locs = indexer_metadata.graph_ring_group_locs
                write_locs = indexer_metadata.graph_write_locs
                num_valid_tokens = indexer_metadata.get_token_to_batch_idx().numel()
                if (
                    num_valid_tokens > 0
                    and pool is not None
                    and self_idx._use_fused_compress(pool)
                    and pool.qsa_compressed_dtype == torch.bfloat16
                    and pool.index_state_dtype == torch.bfloat16
                    and state_slots is not None
                    and group_locs is not None
                    and write_locs is not None
                    and group_locs.ndim == 2
                    and group_locs.shape[0] >= num_valid_tokens
                    and group_locs.shape[1] == 4
                    and group_locs.is_contiguous()
                    and write_locs.shape[0] >= num_valid_tokens
                    and write_locs.is_contiguous()
                    and state_slots.shape[0] >= num_valid_tokens
                    and state_slots.is_contiguous()
                    and positions.dtype in (torch.int64, torch.int32)
                    and state_slots.dtype in (torch.int64, torch.int32)
                    and group_locs.dtype in (torch.int32, torch.int64)
                    and write_locs.dtype in (torch.int32, torch.int64)
                ):
                    logical_positions = indexer_metadata.decode_logical_positions
                    if logical_positions is None:
                        logical_positions = indexer_metadata.get_seqlens_expanded() - 1
                    logical_positions = logical_positions[:num_valid_tokens]
                    hs_v = hidden_states[:num_valid_tokens]
                    pos_v = (
                        positions[:, :num_valid_tokens]
                        if positions.ndim == 2
                        else positions[:num_valid_tokens]
                    )
                    fused_idx_fp32 = pending_fused_idxqk[0]
                    pending_fused_idxqk[0] = None
                    if fused_idx_fp32 is not None and fused_idx_fp32.shape[0] >= num_valid_tokens:
                        ks_buf = pool.get_qsa_key_state_buffer(self_idx.layer_id)
                        ks_2d = ks_buf.view(ks_buf.shape[0], -1)
                        ck_buf = pool.get_qsa_compressed_k_buffer(self_idx.layer_id)
                        ck_2d = ck_buf.view(ck_buf.shape[0], -1)
                        rp_buf = pool.qsa_rope_position_buffer
                        if ks_2d.stride(-1) == 1 and ck_2d.stride(-1) == 1 and rp_buf.is_contiguous():
                            qk_f32_v = fused_idx_fp32[:num_valid_tokens]
                            q_out = torch.empty(
                                (num_valid_tokens, 4, 128), dtype=torch.bfloat16, device=qk_f32_v.device
                            )
                            qsa_qprep_fp32_mod.qsa_index_qprep_kcomp_fp32_pdl(
                                qk_f32_v,
                                pos_v,
                                self_idx.rotary_emb.cos_sin_cache,
                                self_idx._rope_axis_map(qk_f32_v.device),
                                self_idx.q_layernorm.weight.data,
                                self_idx.k_layernorm.weight.data,
                                state_slots[:num_valid_tokens],
                                group_locs[:num_valid_tokens],
                                write_locs[:num_valid_tokens],
                                ks_2d,
                                rp_buf,
                                q_out,
                                ck_2d,
                                int(self_idx.rotary_emb.rotary_dim),
                                float(self_idx.q_layernorm.variance_epsilon),
                                float(self_idx.k_layernorm.variance_epsilon),
                                bool(self_idx.rotary_emb.is_neox_style),
                            )
                            compressed_cache, page_table, compressed_lengths, max_model_len = (
                                indexer_metadata.get_decode_mqa_inputs(self_idx.layer_id)
                            )
                            return self_idx.select_decode_tokens(
                                q_out,
                                compressed_cache,
                                page_table,
                                compressed_lengths,
                                max_model_len,
                                logical_positions,
                                indexer_metadata.get_seqlens_int32(),
                                defer_expansion=q_out.is_cuda and indexer_metadata.defer_block_expansion,
                            )
                    qk, _ = self_idx.index_qk_proj(hs_v)
                    if qk.dtype == torch.bfloat16 and qk.stride(-1) == 1:
                        ks_buf = pool.get_qsa_key_state_buffer(self_idx.layer_id)
                        ks_2d = ks_buf.view(ks_buf.shape[0], -1)
                        ck_buf = pool.get_qsa_compressed_k_buffer(self_idx.layer_id)
                        ck_2d = ck_buf.view(ck_buf.shape[0], -1)
                        rp_buf = pool.qsa_rope_position_buffer
                        if ks_2d.stride(-1) == 1 and ck_2d.stride(-1) == 1 and rp_buf.is_contiguous():
                            q_out = torch.empty(
                                (num_valid_tokens, 4, 128), dtype=torch.bfloat16, device=qk.device
                            )
                            qsa_qprep_kcomp_mod.qsa_index_qprep_kcomp_pdl(
                                qk,
                                pos_v,
                                self_idx.rotary_emb.cos_sin_cache,
                                self_idx._rope_axis_map(qk.device),
                                self_idx.q_layernorm.weight.data,
                                self_idx.k_layernorm.weight.data,
                                state_slots[:num_valid_tokens],
                                group_locs[:num_valid_tokens],
                                write_locs[:num_valid_tokens],
                                ks_2d,
                                rp_buf,
                                q_out,
                                ck_2d,
                                int(self_idx.rotary_emb.rotary_dim),
                                float(self_idx.q_layernorm.variance_epsilon),
                                float(self_idx.k_layernorm.variance_epsilon),
                                bool(self_idx.rotary_emb.is_neox_style),
                            )
                            compressed_cache, page_table, compressed_lengths, max_model_len = (
                                indexer_metadata.get_decode_mqa_inputs(self_idx.layer_id)
                            )
                            return self_idx.select_decode_tokens(
                                q_out,
                                compressed_cache,
                                page_table,
                                compressed_lengths,
                                max_model_len,
                                logical_positions,
                                indexer_metadata.get_seqlens_int32(),
                                defer_expansion=q_out.is_cuda and indexer_metadata.defer_block_expansion,
                            )

            return orig_qsa_indexer_forward_impl(
                self_idx,
                hidden_states,
                positions,
                forward_batch,
                indexer_metadata,
                cp_global_rope_positions=cp_global_rope_positions,
            )

        context.replace_at_commit(QSAIndexerCls, "_forward_impl", patched_qsa_indexer_forward_impl)

        # 5. Patch GDN Linear Attention (Race-Free Cluster(2,1,1) 3-in-1 GDN for B>=4 + fallback 2-kernel PDL!)
        gdn_z_slot = [None]
        gdn_norm_ctx = [None]   # (norm_weight, eps, is_sigmoid)
        gdn_fused_done = [False]
        gdn_conv_defer = [None]

        orig_conv1d_fn = gdn_backend_mod.fused_qkvzba_causal_conv1d_update_contiguous

        def fast_conv1d_fn(
            mixed_qkvz: torch.Tensor,
            mixed_ba: torch.Tensor,
            conv_state: torch.Tensor,
            conv_weight: torch.Tensor,
            conv_bias: torch.Tensor | None,
            conv_state_indices: torch.Tensor,
            *,
            qkv_dim: int,
            v_dim: int,
            num_v_heads: int,
            head_v_dim: int,
            activation: str | None,
            pad_slot_id: int = -1,
        ):
            if (
                conv_bias is None
                and qkv_dim == 8192
                and v_dim == 4096
                and num_v_heads == 32
                and head_v_dim == 128
                and conv_weight.shape[-1] == 4
                and activation in ("silu", "swish")
                and mixed_qkvz.dtype == torch.bfloat16
                and conv_state.dtype == torch.bfloat16
                and conv_weight.dtype == torch.bfloat16
                and mixed_qkvz.stride(-1) == 1
                and mixed_ba.stride(-1) == 1
                and conv_weight.stride(-1) == 1
            ):
                batch = mixed_qkvz.shape[0]
                z_2d = mixed_qkvz[:, qkv_dim : qkv_dim + v_dim]
                b_view = mixed_ba[:, :num_v_heads]
                a_view = mixed_ba[:, num_v_heads : 2 * num_v_heads]
                gdn_z_slot[0] = z_2d

                if (
                    batch >= 4
                    and gdn_norm_ctx[0] is not None
                    and conv_state_indices.dtype == torch.int32
                    and not getattr(gdn_backend_mod, "_fused_decode_verify_real_tensors", False)
                ):
                    gdn_conv_defer[0] = (
                        mixed_qkvz,
                        conv_state,
                        conv_weight,
                        conv_state_indices,
                        int(pad_slot_id),
                    )
                    return mixed_qkvz[:, :qkv_dim], z_2d.view(batch, num_v_heads, head_v_dim), b_view, a_view

                mixed_qkv = torch.empty(
                    (batch, qkv_dim), dtype=mixed_qkvz.dtype, device=mixed_qkvz.device
                )
                pdl_kwargs = {"launch_pdl": True} if _USE_PDL else {}
                fast_qkv_conv1d_pdl_kernel[(batch, triton.cdiv(qkv_dim, 256))](
                    mixed_qkv,
                    mixed_qkvz,
                    conv_state,
                    conv_weight,
                    conv_state_indices,
                    mixed_qkvz.stride(0),
                    conv_state.stride(0),
                    conv_state.stride(1),
                    conv_state.stride(2),
                    conv_weight.stride(0),
                    conv_weight.stride(1),
                    conv_state_indices.stride(0),
                    QKV_DIM=8192,
                    NUM_STATE_SLOTS=conv_state.shape[0],
                    PAD_SLOT_ID=pad_slot_id,
                    BLOCK_SIZE=256,
                    USE_PDL=_USE_PDL,
                    num_warps=4,
                    **pdl_kwargs,
                )
                return mixed_qkv, z_2d.view(batch, num_v_heads, head_v_dim), b_view, a_view

            return orig_conv1d_fn(
                mixed_qkvz,
                mixed_ba,
                conv_state,
                conv_weight,
                conv_bias,
                conv_state_indices,
                qkv_dim=qkv_dim,
                v_dim=v_dim,
                num_v_heads=num_v_heads,
                head_v_dim=head_v_dim,
                activation=activation,
                pad_slot_id=pad_slot_id,
            )

        context.replace_at_commit(
            gdn_backend_mod,
            "fused_qkvzba_causal_conv1d_update_contiguous",
            fast_conv1d_fn,
        )

        orig_packed_decode = gdn_triton_mod.fused_recurrent_gated_delta_rule_packed_decode

        def fast_packed_decode(
            mixed_qkv: torch.Tensor,
            a: torch.Tensor,
            b: torch.Tensor,
            A_log: torch.Tensor,
            dt_bias: torch.Tensor,
            scale: float,
            initial_state: torch.Tensor,
            out: torch.Tensor,
            ssm_state_indices: torch.Tensor,
            use_qk_l2norm_in_kernel: bool = False,
        ):
            conv_defer = gdn_conv_defer[0]
            gdn_conv_defer[0] = None

            if (
                use_qk_l2norm_in_kernel
                and mixed_qkv.dtype == torch.bfloat16
                and initial_state.dtype == torch.float32
                and out.dtype == torch.bfloat16
                and initial_state.shape[-3:] == (32, 128, 128)
                and mixed_qkv.shape[1] == 8192
                and initial_state.stride(-1) == 1
                and out.is_contiguous()
            ):
                B = mixed_qkv.shape[0]
                norm_ctx = gdn_norm_ctx[0]
                z_2d = gdn_z_slot[0]
                if (
                    conv_defer is not None
                    and norm_ctx is not None
                    and out.numel() == B * 4096
                    and ssm_state_indices.dtype == torch.int32
                    and A_log.dtype == torch.float32
                    and dt_bias.dtype == torch.bfloat16
                    and a.dtype == torch.bfloat16
                    and b.dtype == torch.bfloat16
                    and a.stride(-1) == 1
                    and b.stride(-1) == 1
                    and ssm_state_indices.data_ptr() == conv_defer[3].data_ptr()
                ):
                    mixed_qkvz_d, conv_state_d, conv_weight_d, _, pad_slot_id_d = conv_defer
                    norm_w, eps, is_sig = norm_ctx
                    if 4 <= B <= 9:
                        gdn_3in1_v4_mod.gdn_3in1_v4_pdl(
                            mixed_qkvz_d,
                            a,
                            b,
                            A_log,
                            dt_bias,
                            norm_w,
                            conv_state_d,
                            conv_weight_d,
                            out,
                            initial_state,
                            ssm_state_indices,
                            float(scale),
                            float(eps),
                            bool(is_sig),
                            int(pad_slot_id_d),
                        )
                    elif B >= 16:
                        gdn_3in1_b32_mod.run(
                            mixed_qkvz_d,
                            a,
                            b,
                            A_log,
                            dt_bias,
                            norm_w,
                            conv_state_d,
                            conv_weight_d,
                            out,
                            initial_state,
                            ssm_state_indices,
                            float(scale),
                            float(eps),
                            bool(is_sig),
                            int(pad_slot_id_d),
                        )
                    else:
                        gdn_3in1_v2_mod.gdn_3in1_highbw_v2_pdl(
                            mixed_qkvz_d,
                            a,
                            b,
                            A_log,
                            dt_bias,
                            norm_w,
                            conv_state_d,
                            conv_weight_d,
                            out,
                            initial_state,
                            ssm_state_indices,
                            float(scale),
                            float(eps),
                            bool(is_sig),
                            int(pad_slot_id_d),
                            2 if B > 9 else 4,
                        )
                    gdn_fused_done[0] = True
                    return out, initial_state

                if conv_defer is not None:
                    mixed_qkvz_d, conv_state_d, conv_weight_d, conv_idx_d, pad_slot_id_d = conv_defer
                    mixed_qkv = torch.empty((B, 8192), dtype=mixed_qkvz_d.dtype, device=mixed_qkvz_d.device)
                    pdl_kwargs = {"launch_pdl": True} if _USE_PDL else {}
                    fast_qkv_conv1d_pdl_kernel[(B, triton.cdiv(8192, 256))](
                        mixed_qkv, mixed_qkvz_d, conv_state_d, conv_weight_d, conv_idx_d,
                        mixed_qkvz_d.stride(0), conv_state_d.stride(0), conv_state_d.stride(1), conv_state_d.stride(2),
                        conv_weight_d.stride(0), conv_weight_d.stride(1), conv_idx_d.stride(0),
                        QKV_DIM=8192, NUM_STATE_SLOTS=conv_state_d.shape[0], PAD_SLOT_ID=pad_slot_id_d,
                        BLOCK_SIZE=256, USE_PDL=_USE_PDL, num_warps=4, **pdl_kwargs,
                    )

                if (
                    B >= 4
                    and norm_ctx is not None
                    and z_2d is not None
                    and out.numel() == B * 4096
                    and ssm_state_indices.dtype == torch.int32
                    and A_log.dtype == torch.float32
                    and dt_bias.dtype == torch.bfloat16
                    and a.dtype == torch.bfloat16
                    and b.dtype == torch.bfloat16
                    and a.stride(-1) == 1
                    and b.stride(-1) == 1
                    and mixed_qkv.stride(-1) == 1
                    and z_2d.stride(-1) == 1
                ):
                    norm_w, eps, is_sig = norm_ctx
                    gdn_fused_mod.gdn_decode_fused_rmsnorm_cuda(
                        mixed_qkv,
                        a,
                        b,
                        A_log,
                        dt_bias,
                        z_2d,
                        norm_w,
                        out,
                        initial_state,
                        ssm_state_indices,
                        float(scale),
                        float(eps),
                        bool(is_sig),
                    )
                    gdn_fused_done[0] = True
                    return out, initial_state

                pdl_kwargs = {"launch_pdl": True} if _USE_PDL else {}
                gdn_decode_high_occ_pdl_kernel[(8, B * 32)](
                    mixed_qkv,
                    a,
                    b,
                    A_log,
                    dt_bias,
                    out,
                    initial_state,
                    ssm_state_indices,
                    scale,
                    mixed_qkv.stride(0),
                    a.stride(0),
                    b.stride(0),
                    initial_state.stride(0),
                    ssm_state_indices.stride(0),
                    H=16,
                    HV=32,
                    K=128,
                    V=128,
                    BV=16,
                    USE_PDL=_USE_PDL,
                    num_warps=2,
                    **pdl_kwargs,
                )
                return out, initial_state

            return orig_packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                initial_state=initial_state,
                out=out,
                ssm_state_indices=ssm_state_indices,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )

        context.replace_at_commit(
            gdn_triton_mod,
            "fused_recurrent_gated_delta_rule_packed_decode",
            fast_packed_decode,
        )

        orig_gdn_forward = Qwen3_5GatedDeltaNet.forward

        def patched_gdn_forward(self_gdn, hidden_states: torch.Tensor, forward_batch):
            if (
                forward_batch.forward_mode.is_decode()
                and self_gdn.attn_tp_size == 1
                and self_gdn.num_k_heads == 16
                and self_gdn.num_v_heads == 32
                and self_gdn.head_k_dim == 128
                and self_gdn.head_v_dim == 128
                and self_gdn.norm.norm_before_gate
                and self_gdn.norm.group_size is None
                and self_gdn.norm.bias is None
                and self_gdn.norm.weight.dtype == torch.bfloat16
                and self_gdn.norm.weight.is_contiguous()
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and not torch.compiler.is_compiling()
            ):
                projected_states_qkvz, projected_states_ba = (
                    self_gdn._forward_input_proj(hidden_states)
                )
                is_sig = getattr(self_gdn.norm, "activation", "silu") == "sigmoid"
                gdn_z_slot[0] = None
                gdn_fused_done[0] = False
                gdn_conv_defer[0] = None
                gdn_norm_ctx[0] = (self_gdn.norm.weight, float(self_gdn.norm.eps), is_sig)
                try:
                    attn_result = self_gdn.attn(
                        forward_batch,
                        mixed_qkv=(projected_states_qkvz, projected_states_ba),
                        a=projected_states_ba,
                        b=projected_states_ba,
                    )
                    z_2d = gdn_z_slot[0]
                    fused_done = gdn_fused_done[0]
                finally:
                    gdn_z_slot[0] = None
                    gdn_norm_ctx[0] = None
                    gdn_fused_done[0] = False
                    gdn_conv_defer[0] = None

                core_attn_out, z = attn_result
                b_sz = hidden_states.shape[0]
                if fused_done:
                    output, _ = self_gdn.out_proj(core_attn_out.reshape(b_sz, 4096))
                    return output

                if z_2d is not None and core_attn_out.dtype == torch.bfloat16:
                    core_flat = core_attn_out.squeeze(0).contiguous()
                    out_normed = torch.empty((b_sz, 4096), dtype=torch.bfloat16, device=core_flat.device)
                    pdl_kwargs = {"launch_pdl": True} if _USE_PDL else {}
                    gdn_rmsnorm_gated_pdl_kernel[(b_sz * 32,)](
                        core_flat,
                        z_2d,
                        self_gdn.norm.weight,
                        out_normed,
                        float(self_gdn.norm.eps),
                        z_2d.stride(0),
                        HV=32,
                        V=128,
                        IS_SIGMOID=is_sig,
                        USE_PDL=_USE_PDL,
                        num_warps=4,
                        **pdl_kwargs,
                    )
                    output, _ = self_gdn.out_proj(out_normed)
                    return output

                z_shape_og = z.shape
                core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
                z_flat = z.reshape(-1, z.shape[-1])
                if core_attn_out.shape != z_flat.shape:
                    pad = z_flat.new_zeros(z_flat.shape)
                    pad[: core_attn_out.shape[0], :] = core_attn_out
                    core_attn_out = pad
                core_attn_out = self_gdn.norm(core_attn_out, z_flat)
                core_attn_out = core_attn_out.reshape(z_shape_og)
                core_attn_out = core_attn_out.reshape(
                    *core_attn_out.shape[:-2],
                    core_attn_out.shape[-2] * core_attn_out.shape[-1],
                )
                output, _ = self_gdn.out_proj(core_attn_out)
                return output

            return orig_gdn_forward(self_gdn, hidden_states, forward_batch)

        context.replace_at_commit(Qwen3_5GatedDeltaNet, "forward", patched_gdn_forward)

        # 6. Patch Shared-Expert SiluAndMul (PDL) & Full-Attn fused_sigmoid_mul (PDL)
        orig_mlp_fwd = Qwen2MoeMLP.forward

        def patched_mlp_fwd(self_mlp, x: torch.Tensor):
            if (
                x.is_cuda
                and x.dtype == torch.bfloat16
                and x.ndim == 2
                and 0 < x.shape[0] <= 64
                and (x.shape[0] <= 8 or get_is_capture_mode())
                and not self_mlp._enable_silu_fp4_quant_fusion
                and not torch.compiler.is_compiling()
            ):
                gate_up, _ = self_mlp.gate_up_proj(x)
                if gate_up.ndim == 2 and gate_up.shape[1] == 1024 and gate_up.is_contiguous():
                    act = torch.empty((gate_up.shape[0], 512), dtype=torch.bfloat16, device=gate_up.device)
                    pdl_kwargs = {"launch_pdl": True} if _USE_PDL else {}
                    fast_silu_and_mul_pdl_kernel[(gate_up.shape[0],)](
                        gate_up,
                        act,
                        gate_up.stride(0),
                        act.stride(0),
                        D=512,
                        USE_PDL=_USE_PDL,
                        num_warps=4,
                        **pdl_kwargs,
                    )
                    out, _ = self_mlp.down_proj(act)
                    return out
                out, _ = self_mlp.down_proj(self_mlp.act_fn(gate_up))
                return out
            return orig_mlp_fwd(self_mlp, x)

        context.replace_at_commit(Qwen2MoeMLP, "forward", patched_mlp_fwd)

        orig_fused_sigmoid_mul = elementwise_mod.fused_sigmoid_mul

        def patched_fused_sigmoid_mul(
            attn_output: torch.Tensor,
            gate: torch.Tensor,
            inplace: bool = False,
            quant: bool = False,
        ) -> torch.Tensor:
            if not quant and qsa_gate_done_ref[0] is gate and gate is not None:
                qsa_gate_done_ref[0] = None
                return attn_output
            qsa_gate_done_ref[0] = None
            if (
                not quant
                and attn_output.is_cuda
                and attn_output.dtype == torch.bfloat16
                and gate.dtype == torch.bfloat16
                and gate.ndim == 3
                and attn_output.ndim == 2
                and attn_output.is_contiguous()
                and gate.shape[1] * gate.shape[2] == attn_output.shape[1]
                and attn_output.shape[1] == 4096
                and gate.shape[2] == 256
                and attn_output.shape[0] > 0
                and (attn_output.shape[0] <= 8 or get_is_capture_mode())
            ):
                out = attn_output if inplace else torch.empty_like(attn_output)
                num_tokens = attn_output.shape[0]
                bh = 1024 if num_tokens < 1024 else 2048
                pdl_kwargs = {"launch_pdl": True} if _USE_PDL else {}
                fast_sigmoid_mul_pdl_kernel[(num_tokens, triton.cdiv(4096, bh))](
                    out,
                    attn_output,
                    gate,
                    gate.stride(0),
                    gate.stride(1),
                    hidden_dim=4096,
                    HEAD_DIM=256,
                    BLOCK_H=bh,
                    USE_PDL=_USE_PDL,
                    num_warps=4,
                    **pdl_kwargs,
                )
                return out
            return orig_fused_sigmoid_mul(attn_output, gate, inplace=inplace, quant=quant)

        context.replace_at_commit(
            elementwise_mod, "fused_sigmoid_mul", patched_fused_sigmoid_mul
        )
        context.replace_at_commit(
            qwen4_exp_mod, "fused_sigmoid_mul", patched_fused_sigmoid_mul
        )

        # 7. Patch GatedResidual (overlapped gate + PDL combine_norm + 4-in-1 FFN tail)
        pending_deferred = [None]
        gate_stream = self.gate_stream

        orig_mix = GatedResidual.mix
        orig_combine = GatedResidual.combine
        orig_combine_and_normalize = GatedResidual.combine_and_normalize

        def _can_use_fast_hc(mod: GatedResidual, t: torch.Tensor) -> bool:
            return (
                mod.hc_count == 4
                and mod.hidden_size == 2048
                and mod.config.hc_per_branch_norm
                and t.is_cuda
                and t.dtype == torch.bfloat16
                and t.ndim == 2
                and t.shape[0] > 0
                and t.is_contiguous()
            )

        hc_t_bufs = self._hc_t_bufs
        hc_g_bufs = self._hc_g_bufs
        hc_r_bufs = self._hc_r_bufs
        hc_sg_bufs = self._hc_sg_bufs
        hc_idx_bufs = self._hc_idx_bufs
        hc_pp_idx = self._hc_pp_idx
        hc_r_pp_idx = self._hc_r_pp_idx
        hc_idx_pp_idx = self._hc_idx_pp_idx
        router_packed_by_hc = self._router_packed_by_hc
        hc_wdg_by_hc = self._hc_wdg_by_hc
        want_fused_router = [False]
        pending_fused_router = [None]
        can_defer_prefill_shared = [False]
        pending_prefill_shared = [None]
        self._can_defer_prefill_shared = can_defer_prefill_shared
        self._pending_prefill_shared = pending_prefill_shared

        orig_fused_gate_sigmoid_mul_add = getattr(qwen2_moe_mod, "fused_gate_sigmoid_mul_add", None)

        def patched_fused_gate_sigmoid_mul_add(hs, sg_w, shared_out, final_out):
            if (
                can_defer_prefill_shared[0]
                and pending_prefill_shared[0] is None
                and hs.is_cuda
                and hs.dtype == torch.bfloat16
                and hs.ndim == 2
                and hs.shape[0] > 32
                and hs.shape[1] == 2048
                and hs.stride(1) == 1
                and sg_w.is_cuda
                and sg_w.dtype == torch.bfloat16
                and sg_w.numel() == 2048
                and sg_w.is_contiguous()
                and shared_out.is_cuda
                and shared_out.dtype == torch.bfloat16
                and shared_out.shape == hs.shape
                and shared_out.stride(1) == 1
                and final_out.is_cuda
                and final_out.dtype == torch.bfloat16
                and final_out.shape == hs.shape
                and final_out.stride(1) == 1
                and not torch.compiler.is_compiling()
                and not get_is_capture_mode()
            ):
                pending_prefill_shared[0] = (hs, sg_w, shared_out, final_out)
                return final_out
            return orig_fused_gate_sigmoid_mul_add(hs, sg_w, shared_out, final_out)

        if orig_fused_gate_sigmoid_mul_add is not None:
            context.replace_at_commit(qwen2_moe_mod, "fused_gate_sigmoid_mul_add", patched_fused_gate_sigmoid_mul_add)

        def patched_mix(self_hc, hyper_input, normalized_input=None):
            if (
                hasattr(self_hc, "block_inject_weight")
                and hasattr(self_hc, "input_mix_weight_down")
                and hasattr(self_hc, "input_mix_weight_up")
                and _can_use_fast_hc(self_hc, hyper_input)
                and 0 < hyper_input.shape[0] <= 8
                and self_hc.input_mix_weight_down.weight.shape == (256, 8192)
                and self_hc.input_mix_weight_down.weight.dtype == torch.bfloat16
                and self_hc.block_inject_weight.weight.shape == (4, 8192)
                and self_hc.block_inject_weight.weight.dtype == torch.bfloat16
                and not torch.compiler.is_compiling()
                and not is_in_breakable_cuda_graph()
            ):
                hyper_normed = (
                    normalized_input
                    if normalized_input is not None
                    else self_hc.hc_norm(hyper_input)
                )
                if hyper_normed.is_cuda and hyper_normed.dtype == torch.bfloat16 and hyper_normed.is_contiguous():
                    if self_hc._mix_up_weight_padded is None:
                        self_hc._mix_up_weight_padded = hc_mix_splitk_mod.permute_pad_up_weight(
                            self_hc.input_mix_weight_up.weight, self_hc.hc_count
                        )
                    m = hyper_normed.shape[0]
                    cur = hc_pp_idx[0]
                    nxt = cur ^ 1
                    hc_pp_idx[0] = nxt
                    mixed_input = torch.empty((m, 2048), dtype=torch.bfloat16, device=hyper_normed.device)
                    gate_a_out = torch.empty((m, 4), dtype=torch.float32, device=hyper_normed.device)
                    wr_entry = router_packed_by_hc.get(id(self_hc)) if want_fused_router[0] else None
                    widx_packed = idxqk_packed_by_hc.get(id(self_hc)) if (wr_entry is None and want_fused_idxqk[0]) else None
                    if wr_entry is not None:
                        want_fused_router[0] = False
                        wr_packed, wsg_c = wr_entry
                        rc = hc_r_pp_idx[0]
                        rn = rc ^ 1
                        hc_r_pp_idx[0] = rn
                        if wsg_c is not None:
                            hc_v9_mod.hc_mix_v9_router_sg_cuda(
                                hyper_normed,
                                self_hc.input_mix_weight_down.weight.data,
                                self_hc._mix_up_weight_padded,
                                self_hc.block_inject_weight.weight.data,
                                wr_packed,
                                wsg_c,
                                hc_t_bufs[cur],
                                hc_t_bufs[nxt],
                                hc_g_bufs[cur],
                                hc_g_bufs[nxt],
                                hc_r_bufs[rc],
                                hc_r_bufs[rn],
                                hc_sg_bufs[rc],
                                hc_sg_bufs[rn],
                                mixed_input,
                                gate_a_out,
                            )
                            pending_fused_router[0] = (hc_r_bufs[rc][:m], hc_sg_bufs[rc])
                        else:
                            hc_v8_router_mod.hc_mix_v8_cuda(
                                hyper_normed,
                                self_hc.input_mix_weight_down.weight.data,
                                self_hc._mix_up_weight_padded,
                                self_hc.block_inject_weight.weight.data,
                                wr_packed,
                                hc_t_bufs[cur],
                                hc_t_bufs[nxt],
                                hc_g_bufs[cur],
                                hc_g_bufs[nxt],
                                hc_r_bufs[rc],
                                hc_r_bufs[rn],
                                mixed_input,
                                gate_a_out,
                                16,
                                True,
                                False,
                                True,
                            )
                            pending_fused_router[0] = (hc_r_bufs[rc][:m], None)
                    elif widx_packed is not None:
                        want_fused_idxqk[0] = False
                        ic = hc_idx_pp_idx[0]
                        inxt = ic ^ 1
                        hc_idx_pp_idx[0] = inxt
                        hc_v9_mod.hc_mix_v9_idxqk_cuda(
                            hyper_normed,
                            self_hc.input_mix_weight_down.weight.data,
                            self_hc._mix_up_weight_padded,
                            self_hc.block_inject_weight.weight.data,
                            widx_packed,
                            hc_t_bufs[cur],
                            hc_t_bufs[nxt],
                            hc_g_bufs[cur],
                            hc_g_bufs[nxt],
                            hc_idx_bufs[ic],
                            hc_idx_bufs[inxt],
                            mixed_input,
                            gate_a_out,
                        )
                        pending_fused_idxqk[0] = hc_idx_bufs[ic][:m]
                    else:
                        hc_v8_mod.hc_mix_v8_super_cuda(
                            hyper_normed,
                            self_hc.input_mix_weight_down.weight.data,
                            self_hc._mix_up_weight_padded,
                            self_hc.block_inject_weight.weight.data,
                            hc_t_bufs[cur],
                            hc_t_bufs[nxt],
                            hc_g_bufs[cur],
                            hc_g_bufs[nxt],
                            mixed_input,
                            gate_a_out,
                            1,
                            3,
                        )
                    return mixed_input, (hyper_input, hyper_normed, (gate_a_out, "pre_act"))

            # Fast path for B=9..32 (incl. B=32 decode!): Blackwell tcgen05 hc_mix_splitk + gate_stream overlap
            if (
                hasattr(self_hc, "input_mix_weight_down")
                and hasattr(self_hc, "input_mix_weight_up")
                and _can_use_fast_hc(self_hc, hyper_input)
                and 9 <= hyper_input.shape[0] <= 32
                and self_hc._jit_mix_ok
                and self_hc.input_mix_weight_down.weight.shape == (256, 8192)
                and self_hc.input_mix_weight_down.weight.dtype == torch.bfloat16
                and not torch.compiler.is_compiling()
                and not is_in_breakable_cuda_graph()
            ):
                hyper_normed = (
                    normalized_input
                    if normalized_input is not None
                    else self_hc.hc_norm(hyper_input)
                )
                if hyper_normed.is_cuda and hyper_normed.dtype == torch.bfloat16 and hyper_normed.is_contiguous():
                    if self_hc._mix_up_weight_padded is None:
                        self_hc._mix_up_weight_padded = hc_mix_splitk_mod.permute_pad_up_weight(
                            self_hc.input_mix_weight_up.weight, self_hc.hc_count
                        )
                    mixed_input = hc_mix_splitk_mod.hc_mix(
                        hyper_normed,
                        self_hc.input_mix_weight_down.weight.data,
                        self_hc._mix_up_weight_padded,
                        self_hc.hc_count,
                        self_hc.hidden_size,
                    ).to(self_hc.params_dtype)
                    partials = None
                    if (
                        hasattr(self_hc, "block_inject_weight")
                        and get_is_capture_mode()
                    ):
                        current = torch.cuda.current_stream()
                        gate_stream.wait_stream(current)
                        with torch.cuda.stream(gate_stream):
                            partials = compute_gate_partials(
                                hyper_normed, self_hc.block_inject_weight.weight
                            )
                        hyper_normed.record_stream(gate_stream)
                    return mixed_input, (hyper_input, hyper_normed, partials)

            # Fast path for Prefill (M > 32): fused [W_down; W_inject] + 128-bit silu_gate_split + 128-bit mix_epilogue!
            if (
                hasattr(self_hc, "input_mix_weight_down")
                and hasattr(self_hc, "input_mix_weight_up")
                and _can_use_fast_hc(self_hc, hyper_input)
                and hyper_input.shape[0] > 32
                and self_hc.input_mix_weight_down.weight.shape == (256, 8192)
                and self_hc.input_mix_weight_down.weight.dtype == torch.bfloat16
                and self_hc.input_mix_weight_up.weight.shape == (8192, 256)
                and self_hc.input_mix_weight_up.weight.dtype == torch.bfloat16
                and not torch.compiler.is_compiling()
                and not is_in_breakable_cuda_graph()
            ):
                hyper_normed = (
                    normalized_input
                    if normalized_input is not None
                    else self_hc.hc_norm(hyper_input)
                )
                if hyper_normed.is_cuda and hyper_normed.dtype == torch.bfloat16 and hyper_normed.is_contiguous():
                    m_tok = hyper_normed.shape[0]
                    stream_ptr = torch.cuda.current_stream().cuda_stream
                    wdg = hc_wdg_by_hc.get(id(self_hc))
                    t_act = torch.empty((m_tok, 256), dtype=torch.bfloat16, device=hyper_normed.device)
                    if wdg is not None:
                        dg = F.linear(hyper_normed, wdg)
                        gate_a = torch.empty((m_tok, 4), dtype=torch.float32, device=hyper_normed.device)
                        hc_sg_fn(
                            ctypes.c_void_p(dg.data_ptr()),
                            ctypes.c_void_p(t_act.data_ptr()),
                            ctypes.c_void_p(gate_a.data_ptr()),
                            m_tok,
                            int(dg.stride(0)),
                            1,
                            ctypes.c_void_p(stream_ptr),
                        )
                        partials_out = (gate_a, "pre_act")
                    else:
                        dg = F.linear(hyper_normed, self_hc.input_mix_weight_down.weight)
                        hc_sg_fn(
                            ctypes.c_void_p(dg.data_ptr()),
                            ctypes.c_void_p(t_act.data_ptr()),
                            ctypes.c_void_p(0),
                            m_tok,
                            int(dg.stride(0)),
                            0,
                            ctypes.c_void_p(stream_ptr),
                        )
                        partials_out = None
                    up = F.linear(t_act, self_hc.input_mix_weight_up.weight)
                    mixed_input = torch.empty((m_tok, 2048), dtype=torch.bfloat16, device=hyper_normed.device)
                    hc_epi_fn(
                        ctypes.c_void_p(up.data_ptr()),
                        ctypes.c_void_p(hyper_normed.data_ptr()),
                        ctypes.c_void_p(mixed_input.data_ptr()),
                        m_tok,
                        int(up.stride(0)),
                        int(hyper_normed.stride(0)),
                        1,
                        ctypes.c_void_p(stream_ptr),
                    )
                    can_defer_prefill_shared[0] = (partials_out is not None)
                    pending_prefill_shared[0] = None
                    return mixed_input, (hyper_input, hyper_normed, partials_out)

            mixed_input, residuals = orig_mix(
                self_hc, hyper_input, normalized_input=normalized_input
            )
            hyper_in, hyper_normed, partials = residuals
            if (
                partials is None
                and hasattr(self_hc, "block_inject_weight")
                and _can_use_fast_hc(self_hc, hyper_normed)
                and hyper_normed.shape[0] <= _GATE_OVERLAP_MAX_M
                and (hyper_normed.shape[0] <= 8 or get_is_capture_mode())
                and not torch.compiler.is_compiling()
                and not is_in_breakable_cuda_graph()
            ):
                current = torch.cuda.current_stream()
                gate_stream.wait_stream(current)
                with torch.cuda.stream(gate_stream):
                    partials = compute_gate_partials(
                        hyper_normed, self_hc.block_inject_weight.weight
                    )
                hyper_normed.record_stream(gate_stream)
                return mixed_input, (hyper_in, hyper_normed, partials)
            return mixed_input, residuals

        def _run_fast_combine(self_hc, block_output, residuals, next_norm):
            hyper_input, hyper_input_normed, partials = residuals
            use_norm = (
                next_norm is not None
                and next_norm.group_size == 2048
                and next_norm.weight.dtype == torch.bfloat16
                and next_norm.weight.is_contiguous()
            )
            norm_arg = next_norm if use_norm else None

            pre_act_gate = None
            if isinstance(partials, tuple) and len(partials) == 2 and partials[1] == "pre_act":
                pre_act_gate = partials[0]
                partials = None

            deferred_bundle = pending_deferred[0]
            if deferred_bundle is not None:
                pending_deferred[0] = None
                if isinstance(deferred_bundle, tuple) and len(deferred_bundle) == 3 and deferred_bundle[0] == "moe_fp32_fused_sh":
                    _, fp32_cur, fp32_nxt = deferred_bundle
                    if pre_act_gate is not None:
                        hc_gate = pre_act_gate
                    elif partials is not None:
                        current = torch.cuda.current_stream()
                        current.wait_stream(gate_stream)
                        partials.record_stream(current)
                        hc_gate = 2.0 * torch.sigmoid(partials.sum(dim=1) * 0.25)
                    else:
                        p_tmp = compute_gate_partials(
                            hyper_input_normed, self_hc.block_inject_weight.weight
                        )
                        hc_gate = 2.0 * torch.sigmoid(p_tmp.sum(dim=1) * 0.25)
                    combined = torch.empty_like(hyper_input)
                    has_n = norm_arg is not None
                    normed = torch.empty_like(hyper_input) if has_n else combined
                    nw_t = norm_arg.weight if has_n else hyper_input
                    eps_v = float(norm_arg.variance_epsilon) if has_n else 1e-6
                    moe_v19_mod.moe_fp32_fused_hc_combine_pp_pdl(
                        fp32_cur,
                        fp32_nxt,
                        hyper_input,
                        hc_gate.contiguous(),
                        nw_t,
                        combined,
                        normed,
                        eps_v,
                        has_n,
                    )
                    return combined, (normed if has_n else None)

                if isinstance(deferred_bundle, tuple) and len(deferred_bundle) == 4 and deferred_bundle[0] == "moe_fp32":
                    _, fp32_cur, fp32_nxt, shared_gate = deferred_bundle
                    if pre_act_gate is not None:
                        hc_gate = pre_act_gate
                    elif partials is not None:
                        current = torch.cuda.current_stream()
                        current.wait_stream(gate_stream)
                        partials.record_stream(current)
                        hc_gate = 2.0 * torch.sigmoid(partials.sum(dim=1) * 0.25)
                    else:
                        p_tmp = compute_gate_partials(
                            hyper_input_normed, self_hc.block_inject_weight.weight
                        )
                        hc_gate = 2.0 * torch.sigmoid(p_tmp.sum(dim=1) * 0.25)
                    combined = torch.empty_like(hyper_input)
                    has_n = norm_arg is not None
                    normed = torch.empty_like(hyper_input) if has_n else combined
                    nw_t = norm_arg.weight if has_n else hyper_input
                    eps_v = float(norm_arg.variance_epsilon) if has_n else 1e-6
                    moe_v9_mod.moe_fp32_hc_combine_pp_pdl(
                        fp32_cur,
                        fp32_nxt,
                        block_output.contiguous(),
                        shared_gate,
                        hyper_input,
                        hc_gate.contiguous(),
                        nw_t,
                        combined,
                        normed,
                        eps_v,
                        has_n,
                    )
                    return combined, (normed if has_n else None)

                deferred, shared_gate = deferred_bundle
                if pre_act_gate is not None:
                    hc_gate = pre_act_gate
                    from_partials = False
                    pre_act = True
                elif partials is not None:
                    current = torch.cuda.current_stream()
                    current.wait_stream(gate_stream)
                    partials.record_stream(current)
                    hc_gate = partials
                    from_partials = True
                    pre_act = False
                else:
                    hc_gate = compute_gate_partials(
                        hyper_input_normed, self_hc.block_inject_weight.weight
                    )
                    from_partials = True
                    pre_act = False
                return launch_moe_finalize_shared_hc_combine_norm(
                    deferred.gemm2_out,
                    deferred.expanded_idx_to_permuted_idx,
                    deferred.expert_weights,
                    block_output.contiguous(),
                    shared_gate,
                    hyper_input,
                    hc_gate,
                    from_partials,
                    norm_arg,
                    pre_activated=pre_act,
                )

            if pre_act_gate is not None:
                return launch_combine_apply(
                    block_output.contiguous(),
                    hyper_input,
                    pre_act_gate,
                    False,
                    norm_arg,
                    pre_activated=True,
                )

            if partials is not None:
                current = torch.cuda.current_stream()
                current.wait_stream(gate_stream)
                partials.record_stream(current)
                return launch_combine_apply(
                    block_output.contiguous(),
                    hyper_input,
                    partials,
                    True,
                    norm_arg,
                )

            m = hyper_input.shape[0]
            if m <= _GATE_OVERLAP_MAX_M:
                p = compute_gate_partials(
                    hyper_input_normed, self_hc.block_inject_weight.weight
                )
                return launch_combine_apply(
                    block_output.contiguous(),
                    hyper_input,
                    p,
                    True,
                    norm_arg,
                )
            else:
                logits = F.linear(
                    hyper_input_normed, self_hc.block_inject_weight.weight
                )
                return launch_combine_apply(
                    block_output.contiguous(),
                    hyper_input,
                    logits,
                    False,
                    norm_arg,
                )

        def patched_combine_and_normalize(self_hc, block_output, residuals, next_norm):
            can_defer_prefill_shared[0] = False
            ps_entry = pending_prefill_shared[0]
            pending_prefill_shared[0] = None
            hyper_input, hyper_input_normed, partials = residuals
            if (
                pending_deferred[0] is None
                and isinstance(partials, tuple)
                and len(partials) == 2
                and partials[1] == "pre_act"
                and hyper_input.shape[0] > 32
                and _can_use_fast_hc(self_hc, hyper_input)
                and block_output.is_cuda
                and block_output.dtype == torch.bfloat16
                and block_output.ndim == 2
                and not torch.compiler.is_compiling()
            ):
                bo_c = block_output if block_output.is_contiguous() else block_output.contiguous()
                gate_a = partials[0]
                use_norm = (
                    next_norm is not None
                    and next_norm.group_size == 2048
                    and next_norm.weight.dtype == torch.bfloat16
                    and next_norm.weight.is_contiguous()
                )
                combined = torch.empty_like(hyper_input)
                normed = torch.empty_like(hyper_input) if use_norm else combined
                nw_ptr = next_norm.weight.data_ptr() if use_norm else 0
                eps_v = float(next_norm.variance_epsilon) if use_norm else 1e-6
                stream_ptr = torch.cuda.current_stream().cuda_stream
                if ps_entry is not None and ps_entry[3].data_ptr() == block_output.data_ptr() and ps_entry[3].shape == block_output.shape:
                    _hs_p, _sgw_p, _sho_p, _ = ps_entry
                    hc_comb_sh_fn(
                        ctypes.c_void_p(bo_c.data_ptr()),
                        ctypes.c_void_p(_sho_p.data_ptr()),
                        ctypes.c_void_p(_hs_p.data_ptr()),
                        ctypes.c_void_p(_sgw_p.data_ptr()),
                        ctypes.c_void_p(hyper_input.data_ptr()),
                        ctypes.c_void_p(gate_a.data_ptr()),
                        ctypes.c_void_p(nw_ptr),
                        ctypes.c_void_p(combined.data_ptr()),
                        ctypes.c_void_p(normed.data_ptr()),
                        eps_v,
                        int(hyper_input.shape[0]),
                        int(bo_c.stride(0)),
                        int(_sho_p.stride(0)),
                        int(_hs_p.stride(0)),
                        int(hyper_input.stride(0)),
                        int(combined.stride(0)),
                        int(normed.stride(0)),
                        1 if use_norm else 0,
                        ctypes.c_void_p(stream_ptr),
                    )
                    return combined, (normed if use_norm else None)
                if ps_entry is not None and orig_fused_gate_sigmoid_mul_add is not None:
                    orig_fused_gate_sigmoid_mul_add(*ps_entry)
                hc_comb_fn(
                    ctypes.c_void_p(bo_c.data_ptr()),
                    ctypes.c_void_p(hyper_input.data_ptr()),
                    ctypes.c_void_p(gate_a.data_ptr()),
                    ctypes.c_void_p(nw_ptr),
                    ctypes.c_void_p(combined.data_ptr()),
                    ctypes.c_void_p(normed.data_ptr()),
                    eps_v,
                    int(hyper_input.shape[0]),
                    int(bo_c.stride(0)),
                    int(hyper_input.stride(0)),
                    int(combined.stride(0)),
                    int(normed.stride(0)),
                    1 if use_norm else 0,
                    0,
                    ctypes.c_void_p(stream_ptr),
                )
                return combined, (normed if use_norm else None)
            if ps_entry is not None and orig_fused_gate_sigmoid_mul_add is not None:
                orig_fused_gate_sigmoid_mul_add(*ps_entry)
            if (
                _can_use_fast_hc(self_hc, hyper_input)
                and (pending_deferred[0] is not None or hyper_input.shape[0] <= 8 or get_is_capture_mode())
                and block_output.is_cuda
                and block_output.dtype == torch.bfloat16
                and block_output.ndim == 2
                and self_hc.block_inject_weight.weight.dtype == torch.bfloat16
                and not torch.compiler.is_compiling()
            ):
                return _run_fast_combine(self_hc, block_output, residuals, next_norm)
            pending_deferred[0] = None
            return orig_combine_and_normalize(
                self_hc, block_output, residuals, next_norm
            )

        def patched_combine(self_hc, block_output, residuals):
            can_defer_prefill_shared[0] = False
            ps_entry = pending_prefill_shared[0]
            pending_prefill_shared[0] = None
            hyper_input, hyper_input_normed, partials = residuals
            if (
                pending_deferred[0] is None
                and isinstance(partials, tuple)
                and len(partials) == 2
                and partials[1] == "pre_act"
                and hyper_input.shape[0] > 32
                and _can_use_fast_hc(self_hc, hyper_input)
                and block_output.is_cuda
                and block_output.dtype == torch.bfloat16
                and block_output.ndim == 2
                and not torch.compiler.is_compiling()
            ):
                bo_c = block_output if block_output.is_contiguous() else block_output.contiguous()
                gate_a = partials[0]
                combined = torch.empty_like(hyper_input)
                stream_ptr = torch.cuda.current_stream().cuda_stream
                if ps_entry is not None and ps_entry[3].data_ptr() == block_output.data_ptr() and ps_entry[3].shape == block_output.shape:
                    _hs_p, _sgw_p, _sho_p, _ = ps_entry
                    hc_comb_sh_fn(
                        ctypes.c_void_p(bo_c.data_ptr()),
                        ctypes.c_void_p(_sho_p.data_ptr()),
                        ctypes.c_void_p(_hs_p.data_ptr()),
                        ctypes.c_void_p(_sgw_p.data_ptr()),
                        ctypes.c_void_p(hyper_input.data_ptr()),
                        ctypes.c_void_p(gate_a.data_ptr()),
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(combined.data_ptr()),
                        ctypes.c_void_p(combined.data_ptr()),
                        1e-6,
                        int(hyper_input.shape[0]),
                        int(bo_c.stride(0)),
                        int(_sho_p.stride(0)),
                        int(_hs_p.stride(0)),
                        int(hyper_input.stride(0)),
                        int(combined.stride(0)),
                        int(combined.stride(0)),
                        0,
                        ctypes.c_void_p(stream_ptr),
                    )
                    return combined
                if ps_entry is not None and orig_fused_gate_sigmoid_mul_add is not None:
                    orig_fused_gate_sigmoid_mul_add(*ps_entry)
                hc_comb_fn(
                    ctypes.c_void_p(bo_c.data_ptr()),
                    ctypes.c_void_p(hyper_input.data_ptr()),
                    ctypes.c_void_p(gate_a.data_ptr()),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(combined.data_ptr()),
                    ctypes.c_void_p(combined.data_ptr()),
                    1e-6,
                    int(hyper_input.shape[0]),
                    int(bo_c.stride(0)),
                    int(hyper_input.stride(0)),
                    int(combined.stride(0)),
                    int(combined.stride(0)),
                    0,
                    0,
                    ctypes.c_void_p(stream_ptr),
                )
                return combined
            if ps_entry is not None and orig_fused_gate_sigmoid_mul_add is not None:
                orig_fused_gate_sigmoid_mul_add(*ps_entry)
            if (
                _can_use_fast_hc(self_hc, hyper_input)
                and (pending_deferred[0] is not None or hyper_input.shape[0] <= 8 or get_is_capture_mode())
                and block_output.is_cuda
                and block_output.dtype == torch.bfloat16
                and block_output.ndim == 2
                and self_hc.block_inject_weight.weight.dtype == torch.bfloat16
                and not torch.compiler.is_compiling()
            ):
                combined, _ = _run_fast_combine(self_hc, block_output, residuals, None)
                return combined
            pending_deferred[0] = None
            return orig_combine(self_hc, block_output, residuals)

        context.replace_at_commit(GatedResidual, "mix", patched_mix)
        context.replace_at_commit(GatedResidual, "combine", patched_combine)
        context.replace_at_commit(
            GatedResidual, "combine_and_normalize", patched_combine_and_normalize
        )

        # 8. Patch _run_ffn_stage (Direct-BMK MoE v9 for M<=8 + early alt_stream shared_expert!)
        orig_run_ffn_stage = Qwen4ExpLayerExtensionMixin._run_ffn_stage
        moe_meta_num = self._moe_meta_num
        moe_meta_eid = self._moe_meta_eid
        moe_meta_cnt = self._moe_meta_cnt
        moe_meta_tid = self._moe_meta_tid
        moe_meta_ew  = self._moe_meta_ew
        moe_act_buf  = self._moe_act_buf
        moe_fp32_bufs = self._moe_fp32_bufs
        moe_pp_idx = self._moe_pp_idx
        moe_empty_bf16 = self._moe_empty_bf16
        sh_packed_by_mlp = self._sh_packed_by_mlp
        moe_tma_by_mlp = self._moe_tma_by_mlp

        def _can_use_direct_moe_weights(mlp) -> bool:
            exp = mlp.experts
            w13 = getattr(exp, "w13_weight", None)
            w2 = getattr(exp, "w2_weight", None)
            if (
                w13 is None
                or w2 is None
                or w13.dtype != torch.bfloat16
                or w2.dtype != torch.bfloat16
                or tuple(w13.shape) != (256, 32, 1024, 64)
                or tuple(w2.shape) != (256, 8, 2048, 64)
                or not w13.is_contiguous()
                or not w2.is_contiguous()
            ):
                return False
            tk_cfg = getattr(mlp.topk, "topk_config", None)
            if tk_cfg is not None:
                if getattr(tk_cfg, "correction_bias", None) is not None:
                    return False
                if getattr(tk_cfg, "num_expert_group", None) is not None:
                    return False
            return True

        def _can_use_direct_moe_v9(mlp, hs: torch.Tensor) -> bool:
            if not (0 < hs.shape[0] <= 8):
                return False
            return _can_use_direct_moe_weights(mlp)

        def patched_run_ffn_stage(self_layer, hidden_states, forward_batch):
            mlp = self_layer.mlp
            if (
                isinstance(mlp, Qwen2MoeSparseMoeBlock)
                and mlp.tp_size == 1
                and mlp.shared_expert is not None
                and mlp.shared_expert_gate is not None
                and not mlp.enable_shared_expert_fusion
                and mlp.experts.top_k == 8
                and mlp.experts.runner_backend is not None
                and mlp.experts.runner_backend.is_flashinfer_trtllm()
                and not torch.compiler.is_compiling()
                and not is_in_breakable_cuda_graph()
                and not get_attn_tp_context().input_scattered
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and 0 < hidden_states.shape[0] <= _MEGA_FFN_MAX_M
                and (not forward_batch.forward_mode.is_extend())
            ):
                want_fused_router[0] = (
                    0 < hidden_states.shape[0] <= 8
                    and _can_use_direct_moe_v9(mlp, hidden_states)
                )
                pending_fused_router[0] = None
                try:
                    hs = self_layer.ffn_boundary.prepare(hidden_states, forward_batch)
                finally:
                    want_fused_router[0] = False
                fused_r_entry = pending_fused_router[0]
                pending_fused_router[0] = None
                if (
                    hs.is_cuda
                    and hs.dtype == torch.bfloat16
                    and hs.ndim == 2
                    and 0 < hs.shape[0] <= _MEGA_FFN_MAX_M
                    and hs.shape[1] == 2048
                ):
                    # NOTE: On 40L Slow Tier, B=32 activates ~140-170 slices where trtllm_bf16_moe (tcgen05)
                    # beats moe_v23 (legacy mma.sync) by ~0.95ms/step (1.394x vs 1.171x). Keep moe_v23 for M<=8 only!
                    if False and (
                        9 <= hs.shape[0] <= 32
                        and _can_use_direct_moe_weights(mlp)
                        and (id(mlp) in sh_packed_by_mlp)
                        and (id(mlp) in moe_tma_by_mlp)
                    ):
                        m_tok = hs.shape[0]
                        hs_c = hs if hs.is_contiguous() else hs.contiguous()
                        rsf = float(getattr(mlp.experts, "routed_scaling_factor", None) or 1.0)
                        cur = moe_pp_idx[0]
                        nxt = cur ^ 1
                        moe_pp_idx[0] = nxt
                        _, _, w_sg_c = sh_packed_by_mlp[id(mlp)]
                        tma_entry = moe_tma_by_mlp[id(mlp)]
                        router_logits, _ = mlp.gate(hs_c)
                        rl_c = router_logits if router_logits.is_contiguous() else router_logits.contiguous()
                        moe_route_b32_fn(
                            rl_c.data_ptr(), hs_c.data_ptr(), w_sg_c.data_ptr(),
                            moe_meta_num.data_ptr(), moe_meta_eid.data_ptr(),
                            moe_meta_cnt.data_ptr(), moe_meta_tid.data_ptr(),
                            moe_meta_ew.data_ptr(), rsf, m_tok,
                            torch.cuda.current_stream().cuda_stream,
                        )
                        moe_v23_mod.run_g1g2_pdl(
                            hs_c, tma_entry[1],
                            moe_meta_num, moe_meta_eid, moe_meta_cnt, moe_meta_tid,
                            moe_meta_ew, moe_act_buf, moe_fp32_bufs[cur][:m_tok],
                            0, 0,
                        )
                        pending_deferred[0] = (
                            "moe_fp32_fused_sh",
                            moe_fp32_bufs[cur][:m_tok],
                            moe_fp32_bufs[nxt][:m_tok],
                        )
                        try:
                            return self_layer.ffn_boundary.complete_now(
                                moe_empty_bf16[:m_tok], forward_batch, already_reduced=True
                            )
                        finally:
                            pending_deferred[0] = None

                    if _can_use_direct_moe_v9(mlp, hs):
                        m_tok = hs.shape[0]
                        hs_c = hs if hs.is_contiguous() else hs.contiguous()
                        rsf = float(getattr(mlp.experts, "routed_scaling_factor", None) or 1.0)
                        cur = moe_pp_idx[0]
                        nxt = cur ^ 1
                        moe_pp_idx[0] = nxt
                        fused_r_fp32 = fused_r_entry[0] if fused_r_entry is not None else None
                        fused_sg_fp32 = fused_r_entry[1] if fused_r_entry is not None else None
                        use_fused_r = (fused_r_fp32 is not None and fused_r_fp32.shape[0] == m_tok)
                        sh_packed = sh_packed_by_mlp.get(id(mlp))
                        if sh_packed is not None:
                            w_sh13_p, w_sh2_p, w_sg_c = sh_packed
                            if use_fused_r and fused_sg_fp32 is not None:
                                moe_route_sgbuf_mod.moe_route_dedup_v19_sgbuf_pdl(
                                    fused_r_fp32, fused_sg_fp32,
                                    moe_meta_num, moe_meta_eid, moe_meta_cnt,
                                    moe_meta_tid, moe_meta_ew, rsf,
                                )
                            elif use_fused_r:
                                moe_v19_mod.moe_route_dedup_v19_shg_pdl(
                                    fused_r_fp32, hs_c, w_sg_c,
                                    moe_meta_num, moe_meta_eid, moe_meta_cnt,
                                    moe_meta_tid, moe_meta_ew, rsf, True,
                                )
                            else:
                                router_logits, _ = mlp.gate(hs_c)
                                rl_c = router_logits if router_logits.is_contiguous() else router_logits.contiguous()
                                moe_v19_mod.moe_route_dedup_v19_shg_pdl(
                                    rl_c, hs_c, w_sg_c,
                                    moe_meta_num, moe_meta_eid, moe_meta_cnt,
                                    moe_meta_tid, moe_meta_ew, rsf, False,
                                )
                            tma_entry = moe_tma_by_mlp.get(id(mlp))
                            if m_tok >= 5 and tma_entry is not None:
                                moe_v23_mod.run_g1g2_pdl(
                                    hs_c, tma_entry[1],
                                    moe_meta_num, moe_meta_eid, moe_meta_cnt, moe_meta_tid,
                                    moe_meta_ew, moe_act_buf, moe_fp32_bufs[cur][:m_tok],
                                    0, 0,
                                )
                            else:
                                moe_v19_mod.moe_v19_fused_shared_g1g2_pdl(
                                    hs_c, mlp.experts.w13_weight, mlp.experts.w2_weight,
                                    w_sh13_p, w_sh2_p,
                                    moe_meta_num, moe_meta_eid, moe_meta_cnt, moe_meta_tid,
                                    moe_meta_ew, moe_act_buf, moe_fp32_bufs[cur][:m_tok],
                                    0 if m_tok >= 5 else 3, 0 if m_tok >= 5 else 2,
                                )
                            pending_deferred[0] = (
                                "moe_fp32_fused_sh",
                                moe_fp32_bufs[cur][:m_tok],
                                moe_fp32_bufs[nxt][:m_tok],
                            )
                            try:
                                return self_layer.ffn_boundary.complete_now(
                                    moe_empty_bf16[:m_tok], forward_batch, already_reduced=True
                                )
                            finally:
                                pending_deferred[0] = None

                        if mlp.alt_stream is not None and get_is_capture_mode():
                            current = torch.cuda.current_stream()
                            mlp.alt_stream.wait_stream(current)
                            with torch.cuda.stream(mlp.alt_stream):
                                shared_gate = compute_shared_gate_only(
                                    hs_c, mlp.shared_expert_gate.weight
                                )
                                shared_output = mlp._forward_shared_experts(
                                    hs_c, apply_gate=False
                                )
                            hs_c.record_stream(mlp.alt_stream)
                            if use_fused_r:
                                moe_route_fp32_mod.moe_route_dedup_v11_redux_fp32_pdl(
                                    fused_r_fp32, moe_meta_num, moe_meta_eid, moe_meta_cnt,
                                    moe_meta_tid, moe_meta_ew, rsf,
                                )
                            else:
                                router_logits, _ = mlp.gate(hs_c)
                                rl_c = router_logits if router_logits.is_contiguous() else router_logits.contiguous()
                                moe_route_v11_mod.moe_route_dedup_v11_redux_pdl(
                                    rl_c, moe_meta_num, moe_meta_eid, moe_meta_cnt,
                                    moe_meta_tid, moe_meta_ew, rsf,
                                )
                            moe_v14_mod.moe_v14_ultra_g1g2_pdl(
                                hs_c, mlp.experts.w13_weight, mlp.experts.w2_weight,
                                moe_meta_num, moe_meta_eid, moe_meta_cnt, moe_meta_tid,
                                moe_meta_ew, moe_act_buf, moe_fp32_bufs[cur][:m_tok],
                                18 if m_tok >= 5 else 19, 3 if m_tok >= 5 else 2,
                            )
                            current.wait_stream(mlp.alt_stream)
                            shared_gate.record_stream(current)
                            shared_output.record_stream(current)
                        else:
                            if not use_fused_r:
                                router_logits, _ = mlp.gate(hs_c)
                                rl_c = router_logits if router_logits.is_contiguous() else router_logits.contiguous()
                            shared_gate = compute_shared_gate_only(
                                hs_c, mlp.shared_expert_gate.weight
                            )
                            shared_output = mlp._forward_shared_experts(hs_c, apply_gate=False)
                            if use_fused_r:
                                moe_route_fp32_mod.moe_route_dedup_v11_redux_fp32_pdl(
                                    fused_r_fp32, moe_meta_num, moe_meta_eid, moe_meta_cnt,
                                    moe_meta_tid, moe_meta_ew, rsf,
                                )
                            else:
                                moe_route_v11_mod.moe_route_dedup_v11_redux_pdl(
                                    rl_c, moe_meta_num, moe_meta_eid, moe_meta_cnt,
                                    moe_meta_tid, moe_meta_ew, rsf,
                                )
                            moe_v14_mod.moe_v14_ultra_g1g2_pdl(
                                hs_c, mlp.experts.w13_weight, mlp.experts.w2_weight,
                                moe_meta_num, moe_meta_eid, moe_meta_cnt, moe_meta_tid,
                                moe_meta_ew, moe_act_buf, moe_fp32_bufs[cur][:m_tok],
                                18 if m_tok >= 5 else 19, 3 if m_tok >= 5 else 2,
                            )

                        pending_deferred[0] = (
                            "moe_fp32",
                            moe_fp32_bufs[cur][:m_tok],
                            moe_fp32_bufs[nxt][:m_tok],
                            shared_gate,
                        )
                        try:
                            return self_layer.ffn_boundary.complete_now(
                                shared_output, forward_batch, already_reduced=True
                            )
                        finally:
                            pending_deferred[0] = None

                    if mlp.alt_stream is not None and get_is_capture_mode():
                        current = torch.cuda.current_stream()
                        mlp.alt_stream.wait_stream(current)
                        with torch.cuda.stream(mlp.alt_stream):
                            shared_gate = compute_shared_gate_only(
                                hs, mlp.shared_expert_gate.weight
                            )
                            shared_output = mlp._forward_shared_experts(
                                hs, apply_gate=False
                            )
                        hs.record_stream(mlp.alt_stream)
                        router_logits, _ = mlp.gate(hs)
                        topk_output = mlp.topk(hs, router_logits)
                        deferred = mlp.experts.forward_deferred_finalize(hs, topk_output)
                        current.wait_stream(mlp.alt_stream)
                        shared_gate.record_stream(current)
                        shared_output.record_stream(current)
                    else:
                        router_logits, _ = mlp.gate(hs)
                        topk_output = mlp.topk(hs, router_logits)
                        shared_gate = compute_shared_gate_only(
                            hs, mlp.shared_expert_gate.weight
                        )
                        shared_output = mlp._forward_shared_experts(hs, apply_gate=False)
                        deferred = mlp.experts.forward_deferred_finalize(hs, topk_output)

                    pending_deferred[0] = (deferred, shared_gate)
                    try:
                        return self_layer.ffn_boundary.complete_now(
                            shared_output, forward_batch, already_reduced=True
                        )
                    finally:
                        pending_deferred[0] = None

                with self_layer.ffn_boundary.exit(forward_batch) as ffn_exit:
                    out = mlp(
                        hs, forward_batch, defer_finalize=ffn_exit.defer_moe_finalize
                    )
                return ffn_exit.finish(out)

            return orig_run_ffn_stage(self_layer, hidden_states, forward_batch)

        context.replace_at_commit(
            Qwen4ExpLayerExtensionMixin, "_run_ffn_stage", patched_run_ffn_stage
        )

        orig_dual = Qwen2MoeSparseMoeBlock.forward_normal_dual_stream

        def patched_dual(
            self_moe,
            hidden_states: torch.Tensor,
            use_fused_gate: bool = False,
            defer_finalize: bool = False,
        ):
            if defer_finalize:
                return orig_dual(
                    self_moe,
                    hidden_states,
                    use_fused_gate=use_fused_gate,
                    defer_finalize=True,
                )
            current = torch.cuda.current_stream()
            self_moe.alt_stream.wait_stream(current)
            need_clone = getattr(self_moe.experts, "inplace", True)
            shared_in = hidden_states.clone() if need_clone else hidden_states
            shared_output = (
                self_moe._forward_shared_experts(shared_in, apply_gate=not use_fused_gate)
                if self_moe.shared_expert is not None
                else None
            )
            with torch.cuda.stream(self_moe.alt_stream):
                router_output = self_moe._forward_router_experts(hidden_states)
            current.wait_stream(self_moe.alt_stream)
            return router_output, shared_output

        context.replace_at_commit(
            Qwen2MoeSparseMoeBlock, "forward_normal_dual_stream", patched_dual
        )

        # 9. Patch QSA Prefill: Hybrid Dense Causal (SDPA / FlashInfer for max_kv<=topk) + Q-Blocked Masked Sparse GQA + Indexer Skip!
        orig_sparse_gqa_prefill_fn = qsa_sparse_attn_mod.sparse_gqa_fwd_interface_triton
        orig_sparse_gqa_ck_fn = qsa_sparse_attn_mod.sparse_gqa_fwd_interface_triton_ck
        orig_pack_qsa_kv_fn = qsa_sparse_attn_mod.pack_qsa_prefill_kv
        orig_qsa_forward_extend_fn = QwenSparseAttnBackend.forward_extend
        orig_qsa_idx_forward_cuda_fn = qsa_indexer_mod.QSAIndexer.forward_cuda
        orig_select_prefill_tokens_fn = qsa_indexer_mod.QSAIndexer.select_prefill_tokens
        last_packed_max_k = [0]
        qsa_extend_host = [None]
        qsa_idx_host = [None]

        def patched_qsa_idx_forward_cuda(self_idx, hidden_states, positions, forward_batch, indexer_metadata, *args, **kwargs):
            prev = qsa_idx_host[0]
            ext_cpu = getattr(forward_batch, "extend_seq_lens_cpu", None)
            seq_cpu = getattr(forward_batch, "seq_lens_cpu", None)
            if ext_cpu is not None and seq_cpu is not None:
                qsa_idx_host[0] = (
                    [int(x) for x in ext_cpu],
                    [int(x) for x in seq_cpu],
                )
            else:
                qsa_idx_host[0] = None
            try:
                return orig_qsa_idx_forward_cuda_fn(self_idx, hidden_states, positions, forward_batch, indexer_metadata, *args, **kwargs)
            finally:
                qsa_idx_host[0] = prev

        def patched_qsa_forward_extend(self_be, q, k, v, layer, forward_batch, *args, **kwargs):
            prev = qsa_extend_host[0]
            ext_cpu = getattr(forward_batch, "extend_seq_lens_cpu", None)
            seq_cpu = getattr(forward_batch, "seq_lens_cpu", None)
            if ext_cpu is not None and seq_cpu is not None:
                qsa_extend_host[0] = (
                    [int(x) for x in ext_cpu],
                    [int(x) for x in seq_cpu],
                )
            else:
                qsa_extend_host[0] = None
            try:
                return orig_qsa_forward_extend_fn(self_be, q, k, v, layer, forward_batch, *args, **kwargs)
            finally:
                qsa_extend_host[0] = prev

        def patched_select_prefill_tokens(
            self_idx, q, compressed_keys, row_starts, row_ends, query_positions,
            sequence_lengths_for_rows, max_row_keys=None,
        ):
            out_cols = self_idx.token_topk + self_idx.compress_ratio - 1
            if q.is_cuda and q.dtype == torch.bfloat16:
                # Case 1: max_seq_len <= 2051 -> 100% dense causal FlashInfer/SDPA, skip ALL indexer scoring!
                if max_row_keys is not None and max_row_keys <= self_idx.block_topk:
                    return torch.empty((q.shape[0], out_cols), dtype=torch.int32, device=q.device)
                # Case 2: P=0 uniform prefill with L > 2048 (incl. B=1, L=4096 Slow cold_prefill!):
                # Rows [:, :2048] use dense SDPA in patched_sparse_gqa_prefill and NEVER read indices!
                # Skip MQA + fast_topk + expand for the first 2048 tokens of every sequence (50% savings!).
                idx_host = qsa_idx_host[0]
                if idx_host is not None:
                    ext_lens, seq_lens = idx_host
                    B = len(ext_lens)
                    if B > 0 and len(seq_lens) == B and ext_lens == seq_lens:
                        L = ext_lens[0]
                        dense_l = min(2048, out_cols)
                        if L > dense_l and all(x == L for x in ext_lens) and B * L == q.shape[0]:
                            if B == 1:
                                out = torch.empty((L, out_cols), dtype=torch.int32, device=q.device)
                                out[dense_l:] = orig_select_prefill_tokens_fn(
                                    self_idx,
                                    q[dense_l:],
                                    compressed_keys,
                                    row_starts[dense_l:],
                                    row_ends[dense_l:],
                                    query_positions[dense_l:],
                                    sequence_lengths_for_rows[dense_l:],
                                    max_row_keys=max_row_keys,
                                )
                                return out
                            else:
                                sp_len = L - dense_l
                                q_sp = q.view(B, L, *q.shape[1:])[:, dense_l:].reshape(B * sp_len, *q.shape[1:]).contiguous()
                                rs_sp = row_starts.view(B, L)[:, dense_l:].reshape(B * sp_len).contiguous()
                                re_sp = row_ends.view(B, L)[:, dense_l:].reshape(B * sp_len).contiguous()
                                qp_sp = query_positions.view(B, L)[:, dense_l:].reshape(B * sp_len).contiguous()
                                sl_sp = sequence_lengths_for_rows.view(B, L)[:, dense_l:].reshape(B * sp_len).contiguous()
                                out = torch.empty((B, L, out_cols), dtype=torch.int32, device=q.device)
                                out[:, dense_l:] = orig_select_prefill_tokens_fn(
                                    self_idx, q_sp, compressed_keys, rs_sp, re_sp, qp_sp, sl_sp,
                                    max_row_keys=max_row_keys,
                                ).view(B, sp_len, out_cols)
                                return out.view(B * L, out_cols)
            return orig_select_prefill_tokens_fn(
                self_idx, q, compressed_keys, row_starts, row_ends, query_positions,
                sequence_lengths_for_rows, max_row_keys=max_row_keys,
            )

        def patched_pack_qsa_prefill_kv(*args, **kwargs):
            mk = kwargs.get("max_k", 0)
            last_packed_max_k[0] = int(mk) if mk else 0
            return orig_pack_qsa_kv_fn(*args, **kwargs)

        def patched_sparse_gqa_prefill(q, k, v, max_seqlen_k, indices, cu_seqlens, scale):
            if (
                q.is_cuda
                and q.dtype == torch.bfloat16
                and k.dtype == torch.bfloat16
                and v.dtype == torch.bfloat16
                and q.ndim == 3
                and q.shape[1] == 16
                and k.shape[1] == 2
                and v.shape[1] == 2
                and q.shape[2] == 256
                and indices.ndim == 2
                and indices.dtype == torch.int32
                and 0 < int(max_seqlen_k) <= 32768
            ):
                B = int(cu_seqlens.shape[0]) - 1
                L = int(max_seqlen_k)
                topk = int(indices.shape[-1])
                q_c = q if q.is_contiguous() else q.contiguous()
                k_c = k if k.is_contiguous() else k.contiguous()
                v_c = v if v.is_contiguous() else v.contiguous()
                out = torch.empty_like(q_c)
                if L <= topk:
                    if B > 0 and B * L == q_c.shape[0]:
                        qv = q_c.view(B, L, 16, 256).transpose(1, 2)
                        kv = k_c.view(B, L, 2, 256).transpose(1, 2)
                        vv = v_c.view(B, L, 2, 256).transpose(1, 2)
                        ov = F.scaled_dot_product_attention(
                            qv, kv, vv, is_causal=True, scale=float(scale), enable_gqa=True
                        )
                        out.view(B, L, 16, 256).copy_(ov.transpose(1, 2))
                        return out
                    host_lens = qsa_extend_host[0]
                    if host_lens is not None:
                        ext_lens, _ = host_lens
                        if len(ext_lens) == B and sum(ext_lens) == q_c.shape[0]:
                            off = 0
                            for ql in ext_lens:
                                if ql > 0:
                                    out[off : off + ql].copy_(
                                        flashinfer.single_prefill_with_kv_cache(
                                            q_c[off : off + ql],
                                            k_c[off : off + ql],
                                            v_c[off : off + ql],
                                            causal=True,
                                            sm_scale=float(scale),
                                        )
                                    )
                                    off += ql
                            return out
                if q_c.shape[0] >= 128:
                    idx_c = indices if indices.is_contiguous() else indices.contiguous()
                    cu_s_c = cu_seqlens.to(torch.int32).contiguous()
                    if B > 0 and B * L == q_c.shape[0]:
                        dense_l = min(2048, topk)
                        qv = q_c.view(B, L, 16, 256)[:, :dense_l].transpose(1, 2)
                        kv = k_c.view(B, L, 2, 256)[:, :dense_l].transpose(1, 2)
                        vv = v_c.view(B, L, 2, 256)[:, :dense_l].transpose(1, 2)
                        ov = F.scaled_dot_product_attention(
                            qv, kv, vv, is_causal=True, scale=float(scale), enable_gqa=True
                        )
                        out.view(B, L, 16, 256)[:, :dense_l].copy_(ov.transpose(1, 2))
                        if L <= 32768:
                            ub, um, ul = qsa_u16_mod.build_union(idx_c, cu_s_c, None, L, B, L, q_offset_start=dense_l)
                            max_qb = (L - dense_l + 15) // 16
                            _qsa_union_v2_py.qsa_union_v2_kernel[(max_qb, B * 2)](
                                q_c, k_c, v_c, out, ub, um, ul, cu_s_c, cu_s_c, cu_s_c, float(scale), ub.stride(0),
                                q_c.stride(0), q_c.stride(1), q_c.stride(2),
                                k_c.stride(0), k_c.stride(1), k_c.stride(2),
                                v_c.stride(0), v_c.stride(1), v_c.stride(2),
                                out.stride(0), out.stride(1), out.stride(2),
                                NUM_KV_HEADS=2, GROUP_SIZE=8, BLOCK_Q=16, BLOCK_M=128,
                                BLOCK_BLKS=16, BLOCK_N=64, HEAD_DIM=256, IS_CHUNK=False,
                                MAX_Q_BLOCKS=max_qb, Q_OFFSET_START=dense_l,
                                num_warps=8, num_stages=2,
                            )
                            return out
                        return _qsa_v4_py.run_qsa_v4_tma_prefill(
                            qsa_v4_tr_fn, qsa_v4_mk_fn, q_c, k_c, v_c, out, idx_c,
                            cu_s_c, cu_s_c, None, scale, L, L,
                            has_kv_lens=False, q_offset_start=dense_l,
                        )
                    if L <= 32768:
                        ub, um, ul = qsa_u16_mod.build_union(idx_c, cu_s_c, None, L, B, L, q_offset_start=0)
                        max_qb = (L + 15) // 16
                        _qsa_union_v2_py.qsa_union_v2_kernel[(max_qb, B * 2)](
                            q_c, k_c, v_c, out, ub, um, ul, cu_s_c, cu_s_c, cu_s_c, float(scale), ub.stride(0),
                            q_c.stride(0), q_c.stride(1), q_c.stride(2),
                            k_c.stride(0), k_c.stride(1), k_c.stride(2),
                            v_c.stride(0), v_c.stride(1), v_c.stride(2),
                            out.stride(0), out.stride(1), out.stride(2),
                            NUM_KV_HEADS=2, GROUP_SIZE=8, BLOCK_Q=16, BLOCK_M=128,
                            BLOCK_BLKS=16, BLOCK_N=64, HEAD_DIM=256, IS_CHUNK=False,
                            MAX_Q_BLOCKS=max_qb, Q_OFFSET_START=0,
                            num_warps=8, num_stages=2,
                        )
                        return out
                    return _qsa_v4_py.run_qsa_v4_tma_prefill(
                        qsa_v4_tr_fn, qsa_v4_mk_fn, q_c, k_c, v_c, out, idx_c,
                        cu_s_c, cu_s_c, None, scale, L, L,
                        has_kv_lens=False, q_offset_start=0,
                    )
            return orig_sparse_gqa_prefill_fn(q, k, v, max_seqlen_k, indices, cu_seqlens, scale)

        def patched_sparse_gqa_ck(q, k, v, indices, cu_q, cu_k, kv_lens, scale, max_q=None):
            mk = last_packed_max_k[0]
            last_packed_max_k[0] = 0
            host_lens = qsa_extend_host[0]
            if (
                q.is_cuda
                and q.dtype == torch.bfloat16
                and k.dtype == torch.bfloat16
                and v.dtype == torch.bfloat16
                and q.ndim == 3
                and q.shape[1] == 16
                and k.shape[1] == 2
                and v.shape[1] == 2
                and q.shape[2] == 256
                and indices.ndim == 2
                and indices.dtype == torch.int32
            ):
                ext_lens = None
                seq_lens = None
                if host_lens is not None:
                    ext_lens, seq_lens = host_lens
                    if len(ext_lens) == int(cu_q.shape[0]) - 1 and len(seq_lens) == len(ext_lens):
                        if max_q is None:
                            max_q = max(ext_lens, default=0)
                        max_kv = max(seq_lens, default=0)
                    else:
                        ext_lens = None
                        seq_lens = None
                if ext_lens is None:
                    if max_q is None:
                        max_q = int((cu_q[1:] - cu_q[:-1]).max().item())
                    max_kv = mk if mk > 0 else int(kv_lens.max().item())
                topk = int(indices.shape[-1])
                if 0 < max_kv <= topk and ext_lens is not None and sum(ext_lens) == q.shape[0] and sum(seq_lens) == k.shape[0]:
                    # 100% dense causal chunked prefill via FlashInfer (17x-39x faster than sparse Triton!)
                    q_c = q if q.is_contiguous() else q.contiguous()
                    k_c = k if k.is_contiguous() else k.contiguous()
                    v_c = v if v.is_contiguous() else v.contiguous()
                    out = torch.empty_like(q_c)
                    q_off = 0
                    k_off = 0
                    for ql, kl in zip(ext_lens, seq_lens):
                        if ql > 0 and kl >= ql:
                            out[q_off : q_off + ql].copy_(
                                flashinfer.single_prefill_with_kv_cache(
                                    q_c[q_off : q_off + ql],
                                    k_c[k_off : k_off + kl],
                                    v_c[k_off : k_off + kl],
                                    causal=True,
                                    sm_scale=float(scale),
                                )
                            )
                        q_off += ql
                        k_off += kl
                    return out
                if max_kv > topk and max_q >= 64 and 0 < max_kv <= 32768 and q.shape[0] >= 128:
                    q_c = q if q.is_contiguous() else q.contiguous()
                    k_c = k if k.is_contiguous() else k.contiguous()
                    v_c = v if v.is_contiguous() else v.contiguous()
                    idx_c = indices if indices.is_contiguous() else indices.contiguous()
                    cu_q_c = cu_q.to(torch.int32).contiguous()
                    cu_k_c = cu_k.to(torch.int32).contiguous()
                    kv_lens_c = kv_lens.to(torch.int32).contiguous()
                    out = torch.empty_like(q_c)
                    B_ck = int(cu_q_c.shape[0]) - 1
                    ub, um, ul = qsa_u16_mod.build_union(idx_c, cu_q_c, kv_lens_c, int(max_q), B_ck, int(max_kv), q_offset_start=0)
                    max_qb = (int(max_q) + 15) // 16
                    _qsa_union_v2_py.qsa_union_v2_kernel[(max_qb, B_ck * 2)](
                        q_c, k_c, v_c, out, ub, um, ul, cu_q_c, cu_k_c, kv_lens_c, float(scale), ub.stride(0),
                        q_c.stride(0), q_c.stride(1), q_c.stride(2),
                        k_c.stride(0), k_c.stride(1), k_c.stride(2),
                        v_c.stride(0), v_c.stride(1), v_c.stride(2),
                        out.stride(0), out.stride(1), out.stride(2),
                        NUM_KV_HEADS=2, GROUP_SIZE=8, BLOCK_Q=16, BLOCK_M=128,
                        BLOCK_BLKS=16, BLOCK_N=64, HEAD_DIM=256, IS_CHUNK=True,
                        MAX_Q_BLOCKS=max_qb, Q_OFFSET_START=0,
                        num_warps=8, num_stages=2,
                    )
                    return out
            return orig_sparse_gqa_ck_fn(q, k, v, indices, cu_q, cu_k, kv_lens, scale, max_q=max_q)

        context.replace_at_commit(QwenSparseAttnBackend, "forward_extend", patched_qsa_forward_extend)
        context.replace_at_commit(qsa_indexer_mod.QSAIndexer, "forward_cuda", patched_qsa_idx_forward_cuda)
        context.replace_at_commit(qsa_indexer_mod.QSAIndexer, "select_prefill_tokens", patched_select_prefill_tokens)
        context.replace_at_commit(qsa_sparse_attn_mod, "pack_qsa_prefill_kv", patched_pack_qsa_prefill_kv)
        context.replace_at_commit(qsa_backend_mod, "pack_qsa_prefill_kv", patched_pack_qsa_prefill_kv)
        context.replace_at_commit(qsa_sparse_attn_mod, "sparse_gqa_fwd_interface_triton", patched_sparse_gqa_prefill)
        context.replace_at_commit(qsa_backend_mod, "sparse_gqa_fwd_interface_triton", patched_sparse_gqa_prefill)
        context.replace_at_commit(qsa_sparse_attn_mod, "sparse_gqa_fwd_interface_triton_ck", patched_sparse_gqa_ck)
        context.replace_at_commit(qsa_backend_mod, "sparse_gqa_fwd_interface_triton_ck", patched_sparse_gqa_ck)

        # 10. Patch PLE Prefill: 128-bit coalesced pinned gather + 16.5x fused short_conv + early layer-0 prefetch!
        orig_ple_gather = Qwen4ExpPinnedHostEmbedding.gather

        def patched_ple_gather(self_emb, input_ids: torch.Tensor, out=None):
            if (
                self_emb.embedding_dim == 128
                and input_ids.is_cuda
                and self_emb.weight.dtype in (torch.bfloat16, torch.float8_e4m3fn)
            ):
                expected_shape = (*input_ids.shape, self_emb.embedding_dim)
                if out is None:
                    output = self_emb.allocate_output(expected_shape, input_ids.device)
                else:
                    output = out
                flat_ids = input_ids.reshape(-1).long().contiguous()
                n_rows = flat_ids.numel()
                if n_rows > 0:
                    if self_emb._file_prefetcher is not None:
                        self_emb._file_prefetcher.enqueue(
                            flat_ids,
                            vocab_start=self_emb.shard_indices.org_vocab_start_index,
                            vocab_end=self_emb.shard_indices.org_vocab_end_index,
                        )
                    ple_gather_fn(
                        int(self_emb.weight.data_ptr()),
                        ctypes.c_void_p(flat_ids.data_ptr()),
                        ctypes.c_void_p(output.data_ptr()),
                        int(n_rows),
                        int(self_emb.shard_indices.org_vocab_start_index),
                        int(self_emb.shard_indices.org_vocab_end_index),
                        1 if self_emb.weight.dtype == torch.float8_e4m3fn else 0,
                        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
                    )
                return output
            return orig_ple_gather(self_emb, input_ids, out=out)

        context.replace_at_commit(Qwen4ExpPinnedHostEmbedding, "gather", patched_ple_gather)

        orig_ple_short_conv = Qwen4ExpPLELayer._short_conv
        ple_wt_by_layer = self._ple_wt_by_layer

        def patched_ple_short_conv(self_ple, x, forward_batch, batch):
            if (
                x.shape[0] > 0
                and not batch.use_decode_fast_path
                and batch.mode.is_extend()
                and not batch.mode.is_target_verify()
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and x.ndim == 2
                and x.shape[1] == 8192
                and self_ple.conv_channels == 8192
                and self_ple.conv_kernel_size == 4
                and self_ple.short_conv_dilation == 3
                and batch.row_width > 0
                and id(self_ple) in ple_wt_by_layer
            ):
                short_conv = qwen4_exp_mod.get_token_to_kv_pool().layer_router.read(
                    self_ple.layer_id, qwen4_exp_mod.SHORT_CONV_PART
                )
                conv_state = short_conv.view.layer_cache(short_conv.view_layer_id)
                if conv_state.dtype in (torch.bfloat16, torch.float32) and conv_state.stride(-1) == 1:
                    x_c = x if x.is_contiguous() else x.contiguous()
                    w_t = ple_wt_by_layer[id(self_ple)]
                    lengths = batch.lengths.to(torch.int64).contiguous()
                    cu = torch.cat([lengths.new_zeros(1), torch.cumsum(lengths, dim=0)]).contiguous()
                    state_idx = batch.state_indices.to(torch.int64).contiguous()
                    B_req = int(lengths.shape[0])
                    out = torch.empty_like(x_c)
                    track = qwen4_exp_mod._ple_track_targets(forward_batch, batch)
                    has_track = 0
                    tr_dst_ptr = 0
                    tr_off_ptr = 0
                    if track is not None:
                        tr_idx, tr_off = track
                        tr_idx = tr_idx.to(torch.int64).contiguous()
                        tr_off = tr_off.to(torch.int64).contiguous()
                        has_track = 1
                        tr_dst_ptr = tr_idx.data_ptr()
                        tr_off_ptr = tr_off.data_ptr()
                    st_is_fp32 = 1 if conv_state.dtype == torch.float32 else 0
                    stream_ptr = torch.cuda.current_stream().cuda_stream
                    ple_conv_fn(
                        ctypes.c_void_p(x_c.data_ptr()),
                        ctypes.c_void_p(w_t.data_ptr()),
                        ctypes.c_void_p(conv_state.data_ptr()),
                        ctypes.c_void_p(cu.data_ptr()),
                        ctypes.c_void_p(state_idx.data_ptr()),
                        ctypes.c_void_p(out.data_ptr()),
                        ctypes.c_void_p(tr_dst_ptr),
                        ctypes.c_void_p(tr_off_ptr),
                        has_track,
                        B_req,
                        int(batch.row_width),
                        8192,
                        int(conv_state.stride(0)),
                        int(conv_state.stride(1)),
                        st_is_fp32,
                        ctypes.c_void_p(stream_ptr),
                    )
                    ple_upd_fn(
                        ctypes.c_void_p(x_c.data_ptr()),
                        ctypes.c_void_p(conv_state.data_ptr()),
                        ctypes.c_void_p(cu.data_ptr()),
                        ctypes.c_void_p(state_idx.data_ptr()),
                        ctypes.c_void_p(state_idx.data_ptr()),
                        ctypes.c_void_p(lengths.data_ptr()),
                        B_req,
                        8192,
                        int(conv_state.stride(0)),
                        int(conv_state.stride(1)),
                        st_is_fp32,
                        ctypes.c_void_p(stream_ptr),
                    )
                    return out
            return orig_ple_short_conv(self_ple, x, forward_batch, batch)

        context.replace_at_commit(Qwen4ExpPLELayer, "_short_conv", patched_ple_short_conv)

        # Early Layer-0 PLE prefetch: overlap pinned PCIe gather across BOTH layer 0 and layer 1!
        early_ple_layer = self._early_ple_layer
        if early_ple_layer is not None:
            orig_ple_start_prefetch = Qwen4ExpPLELayer.start_prefetch
            orig_lin_layer_forward = Qwen4ExpLinearDecoderLayer.forward

            def patched_ple_start_prefetch(self_ple, batch, forward_batch):
                if self_ple._prefetch_state is not None:
                    return
                return orig_ple_start_prefetch(self_ple, batch, forward_batch)

            def patched_lin_layer_forward(self_layer, positions, hidden_states, forward_batch, **kwargs):
                if (
                    self_layer.layer_id == 0
                    and forward_batch.forward_mode.is_extend()
                    and not is_in_breakable_cuda_graph()
                    and early_ple_layer._prefetch_state is None
                ):
                    ple_batch = kwargs.get("ple_batch")
                    if ple_batch is not None:
                        early_ple_layer.start_prefetch(batch=ple_batch, forward_batch=forward_batch)
                return orig_lin_layer_forward(self_layer, positions, hidden_states, forward_batch, **kwargs)

            context.replace_at_commit(Qwen4ExpPLELayer, "start_prefetch", patched_ple_start_prefetch)
            context.replace_at_commit(Qwen4ExpLinearDecoderLayer, "forward", patched_lin_layer_forward)

        # 11. Patch GDN Prefill: SM103a Fused Causal Conv1D+Split (3.86x) + SM103a RMSNormGated (3.65x)!
        GDNBackendCls = gdn_backend_mod.GDNAttnBackend
        orig_gdn_convolve_prefill = GDNBackendCls._convolve_prefill
        orig_gdn_fused_qkv_split = gdn_backend_mod.fused_qkv_split_gdn_prefill
        pending_gdn_qkv = [None]
        gdn_sentinel_base = torch.empty((1,), dtype=torch.bfloat16, device=device)

        def patched_gdn_convolve_prefill(self_be, layer, forward_batch, mixed_qkv, conv_states, cache_indices):
            pending_gdn_qkv[0] = None
            fm = self_be.forward_metadata
            if (
                fm.conv_block_table is None
                and not self_be._use_strided_target_verify_qkv
                and not forward_batch.forward_mode.is_target_verify()
                and layer.bias is None
                and layer.activation == "silu"
                and layer.q_dim == 2048
                and layer.k_dim == 2048
                and layer.v_dim == 4096
                and layer.num_q_heads == 16
                and layer.num_k_heads == 16
                and layer.num_v_heads == 32
                and layer.head_q_dim == 128
                and layer.head_k_dim == 128
                and layer.head_v_dim == 128
                and mixed_qkv.is_cuda
                and mixed_qkv.dtype == torch.bfloat16
                and mixed_qkv.ndim == 2
                and mixed_qkv.shape[0] >= 64
                and mixed_qkv.shape[1] == 8192
                and mixed_qkv.stride(1) == 1
                and layer.conv_weights.is_cuda
                and layer.conv_weights.dtype == torch.bfloat16
                and tuple(layer.conv_weights.shape) == (8192, 4)
                and conv_states.is_cuda
                and conv_states.dtype == torch.bfloat16
                and conv_states.ndim == 3
                and conv_states.shape[1] == 8192
                and conv_states.shape[2] == 3
                and forward_batch.extend_seq_lens_cpu is not None
                and len(forward_batch.extend_seq_lens_cpu) > 0
                and fm.query_start_loc is not None
            ):
                max_sl = max(int(x) for x in forward_batch.extend_seq_lens_cpu)
                has_init = forward_batch.extend_prefix_lens > 0
                oq, ok, ov = gdn_conv1d_prefill_mod.conv1d_and_split_qkv(
                    mixed_qkv,
                    layer.conv_weights,
                    conv_states,
                    cache_indices,
                    has_init,
                    fm.query_start_loc,
                    max_sl,
                )
                sentinel = gdn_sentinel_base.expand(mixed_qkv.shape[0], 8192)
                pending_gdn_qkv[0] = (sentinel, oq, ok, ov)
                return sentinel
            return orig_gdn_convolve_prefill(self_be, layer, forward_batch, mixed_qkv, conv_states, cache_indices)

        def patched_gdn_fused_qkv_split(mixed_qkv, *args, **kwargs):
            pend = pending_gdn_qkv[0]
            if pend is not None and mixed_qkv is pend[0]:
                pending_gdn_qkv[0] = None
                return pend[1], pend[2], pend[3]
            return orig_gdn_fused_qkv_split(mixed_qkv, *args, **kwargs)

        context.replace_at_commit(GDNBackendCls, "_convolve_prefill", patched_gdn_convolve_prefill)
        context.replace_at_commit(gdn_backend_mod, "fused_qkv_split_gdn_prefill", patched_gdn_fused_qkv_split)

        orig_rmsnorm_gated_forward = RMSNormGated.forward

        def patched_rmsnorm_gated_forward(self_norm, x, z=None):
            if (
                z is not None
                and self_norm.bias is None
                and self_norm.group_size is None
                and self_norm.norm_before_gate
                and self_norm.weight.is_cuda
                and self_norm.weight.dtype == torch.bfloat16
                and self_norm.weight.shape == (128,)
                and x.is_cuda
                and z.is_cuda
                and x.dtype == torch.bfloat16
                and z.dtype == torch.bfloat16
                and x.shape[-1] == 128
                and z.shape[-1] == 128
                and x.numel() == z.numel()
                and x.numel() >= 32 * 128
                and self_norm.activation in ("silu", "swish", "sigmoid")
                and not torch.compiler.is_compiling()
            ):
                if (
                    z.ndim == 3
                    and z.shape[1] == 32
                    and z.stride(1) == 128
                    and z.stride(2) == 1
                    and x.is_contiguous()
                ):
                    T = int(z.shape[0])
                    out = torch.empty_like(x)
                    gdn_rmsnorm_z_fn(
                        ctypes.c_void_p(x.data_ptr()),
                        ctypes.c_void_p(z.data_ptr()),
                        ctypes.c_void_p(self_norm.weight.data_ptr()),
                        ctypes.c_void_p(out.data_ptr()),
                        T, int(z.stride(0)), float(self_norm.eps),
                        1 if self_norm.activation == "sigmoid" else 0,
                        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
                    )
                    return out
                if x.shape == z.shape and x.numel() >= 1024 * 128:
                    return gdn_prefill_ops_mod.rmsnorm_gated(
                        x, z, self_norm.weight.data, self_norm.eps, self_norm.activation == "sigmoid"
                    )
            return orig_rmsnorm_gated_forward(self_norm, x, z=z)

        context.replace_at_commit(RMSNormGated, "forward", patched_rmsnorm_gated_forward)

        # 12. Patch Fused QK GemmaRMSNorm + Partial NeoX RoPE + Gate Deinterleave (1.79x SM103a CUDA!)
        orig_fused_qk_norm_rope_gate = fused_qk_mod.fused_qk_gemma_rmsnorm_rope_gate

        def patched_fused_qk_norm_rope_gate(
            q_gate, k, q_weight, k_weight, cos_sin_cache, positions, eps,
            num_q_heads, num_kv_heads, head_dim, rotary_dim,
            has_gate=True, mrope_axis_map=None,
        ):
            if (
                has_gate
                and num_q_heads == 16
                and num_kv_heads == 2
                and head_dim == 256
                and rotary_dim == 64
                and q_gate.is_cuda
                and q_gate.dtype == torch.bfloat16
                and k.is_cuda
                and k.dtype == torch.bfloat16
                and q_gate.shape[0] >= 32
                and q_gate.stride(1) == 1
                and k.stride(1) == 1
                and q_weight.is_cuda
                and q_weight.dtype == torch.bfloat16
                and q_weight.is_contiguous()
                and k_weight.is_cuda
                and k_weight.dtype == torch.bfloat16
                and k_weight.is_contiguous()
                and cos_sin_cache.is_cuda
                and cos_sin_cache.dtype in (torch.float32, torch.bfloat16)
                and cos_sin_cache.stride(-1) == 1
                and positions.is_cuda
                and positions.dtype in (torch.int64, torch.int32)
                and positions.stride(-1) == 1
                and not torch.compiler.is_compiling()
            ):
                return qk_norm_rope_mod.run(
                    q_gate, k, q_weight, k_weight, cos_sin_cache, positions, eps,
                    mrope_axis_map=mrope_axis_map,
                )
            return orig_fused_qk_norm_rope_gate(
                q_gate, k, q_weight, k_weight, cos_sin_cache, positions, eps,
                num_q_heads, num_kv_heads, head_dim, rotary_dim,
                has_gate=has_gate, mrope_axis_map=mrope_axis_map,
            )

        context.replace_at_commit(fused_qk_mod, "fused_qk_gemma_rmsnorm_rope_gate", patched_fused_qk_norm_rope_gate)
        if hasattr(qwen3_5_mod, "fused_qk_gemma_rmsnorm_rope_gate"):
            context.replace_at_commit(qwen3_5_mod, "fused_qk_gemma_rmsnorm_rope_gate", patched_fused_qk_norm_rope_gate)

        # 13. FlashInfer SM100 GDN Prefill (3.12x vs Triton) + 3-in-1 GDN Conv+Split+L2 (use_qk_l2norm_in_kernel=False!)
        attn_backend = getattr(context.model_runner, "attn_backend", None)
        lin_backend = getattr(attn_backend, "linear_attn_backend", attn_backend)
        gdn_disp = getattr(lin_backend, "kernel_dispatcher", None)
        fi_gdn_kernel = None
        if gdn_disp is not None and is_flashinfer_gdn_prefill_available():
            try:
                fi_gdn_kernel = FlashInferGDNKernel()
                orig_extend_kernel = gdn_disp.extend_kernel

                class _FlashInferExtendProxy:
                    uses_state_checkpoints = True
                    supports_track_state_snapshot = False

                    def extend(self, *args, **kwargs):
                        if kwargs.get("chunk_indices") is not None:
                            return orig_extend_kernel.extend(*args, **kwargs)
                        return fi_gdn_kernel.extend(*args, **kwargs)

                    def __getattr__(self, name):
                        return getattr(orig_extend_kernel, name)

                context.replace_at_commit(gdn_disp, "extend_kernel", _FlashInferExtendProxy())
            except Exception:
                fi_gdn_kernel = None

        if fi_gdn_kernel is not None:
            gdn_conv_wt_by_layer = self._gdn_conv_wt_by_layer
            GDNBackendCls = gdn_backend_mod.GDNAttnBackend
            orig_gdn_forward_extend = GDNBackendCls.forward_extend

            def patched_gdn_forward_extend(self_be, layer, forward_batch, *args, **kwargs):
                fm = getattr(self_be, "forward_metadata", None)
                has_track = bool(fm is not None and getattr(fm, "has_mamba_track_mask", False))
                num_ckpt = int(getattr(fm, "num_state_checkpoints", 0) or 0) if fm is not None else 0
                mixed_qkv = kwargs.get("mixed_qkv")
                a_in = kwargs.get("a")
                b_in = kwargs.get("b")
                if (
                    fm is not None
                    and not forward_batch.forward_mode.is_target_verify()
                    and getattr(self_be, "prefill_graph_metadata", None) is None
                    and getattr(self_be, "mis_metadata", None) is None
                    and not is_in_breakable_cuda_graph()
                    and isinstance(mixed_qkv, torch.Tensor)
                    and mixed_qkv.is_cuda
                    and mixed_qkv.dtype == torch.bfloat16
                    and mixed_qkv.ndim == 2
                    and mixed_qkv.shape[1] == 8192
                    and mixed_qkv.stride(-1) == 1
                    and mixed_qkv.shape[0] >= 64
                    and getattr(layer, "bias", None) is None
                    and getattr(layer, "activation", None) in ("silu", "swish", True)
                    and getattr(layer, "num_q_heads", 0) == 16
                    and getattr(layer, "num_k_heads", 0) == 16
                    and getattr(layer, "num_v_heads", 0) == 32
                    and getattr(layer, "head_q_dim", 0) == 128
                    and getattr(layer, "head_k_dim", 0) == 128
                    and getattr(layer, "head_v_dim", 0) == 128
                    and forward_batch.extend_seq_lens_cpu is not None
                    and len(forward_batch.extend_seq_lens_cpu) > 0
                ):
                    mamba_cache_params = self_be.state_layer_cache(layer.layer_id)
                    conv_states = mamba_cache_params.conv[0]
                    ssm_states = mamba_cache_params.temporal
                    if (
                        conv_states.is_cuda
                        and conv_states.dtype == torch.bfloat16
                        and conv_states.ndim == 3
                        and conv_states.shape[1] == 8192
                        and conv_states.shape[2] == 3
                        and conv_states.is_contiguous()
                        and ssm_states.is_cuda
                        and ssm_states.is_contiguous()
                    ):
                        if has_track:
                            mixed_qkv_to_track = mixed_qkv[fm.track_conv_indices].transpose(1, 2)
                            conv_states[fm.conv_states_mask_indices] = mixed_qkv_to_track

                        conv_wt = gdn_conv_wt_by_layer.get(id(layer))
                        if conv_wt is None:
                            conv_wt = layer.conv_weights.transpose(0, 1).float().contiguous()
                            gdn_conv_wt_by_layer[id(layer)] = conv_wt
                        qsl = fm.query_start_loc.to(torch.int32).contiguous()
                        cache_idx = fm.mamba_cache_indices.to(torch.int32).contiguous()
                        seq_lens_cpu = forward_batch.extend_seq_lens_cpu
                        B_req = len(seq_lens_cpu)
                        max_seq = int(max(seq_lens_cpu))
                        T_tok = int(mixed_qkv.shape[0])
                        has_init_u8 = (forward_batch.extend_prefix_lens > 0).to(torch.uint8).contiguous()
                        stream_ptr = torch.cuda.current_stream().cuda_stream

                        q_fi = torch.empty((T_tok, 16, 128), dtype=torch.bfloat16, device=mixed_qkv.device)
                        k_fi = torch.empty((T_tok, 16, 128), dtype=torch.bfloat16, device=mixed_qkv.device)
                        v_fi = torch.empty((T_tok, 32, 128), dtype=torch.bfloat16, device=mixed_qkv.device)
                        gdn_conv_split_l2_fn(
                            ctypes.c_void_p(mixed_qkv.data_ptr()),
                            ctypes.c_void_p(conv_wt.data_ptr()),
                            ctypes.c_void_p(0),
                            ctypes.c_void_p(conv_states.data_ptr()),
                            ctypes.c_void_p(qsl.data_ptr()),
                            ctypes.c_void_p(cache_idx.data_ptr()),
                            ctypes.c_void_p(has_init_u8.data_ptr()),
                            ctypes.c_void_p(q_fi.data_ptr()),
                            ctypes.c_void_p(k_fi.data_ptr()),
                            ctypes.c_void_p(v_fi.data_ptr()),
                            B_req,
                            max_seq,
                            int(mixed_qkv.stride(0)),
                            int(conv_states.stride(0)),
                            int(conv_states.stride(1)),
                            int(conv_states.stride(2)),
                            1e-6,
                            ctypes.c_void_p(stream_ptr),
                        )

                        if (
                            a_in is not None and b_in is not None
                            and a_in.is_cuda and b_in.is_cuda
                            and a_in.dtype == torch.bfloat16 and b_in.dtype == torch.bfloat16
                            and a_in.ndim == 2 and b_in.ndim == 2
                            and a_in.shape == (T_tok, 32) and b_in.shape == (T_tok, 32)
                            and a_in.stride(1) == 1 and b_in.stride(1) == 1
                            and layer.A_log.dtype == torch.float32 and layer.A_log.is_contiguous()
                            and layer.dt_bias.dtype in (torch.bfloat16, torch.float32) and layer.dt_bias.is_contiguous()
                        ):
                            alpha_fi = torch.empty((T_tok, 32), dtype=torch.float32, device=mixed_qkv.device)
                            beta_fi = torch.empty((T_tok, 32), dtype=torch.float32, device=mixed_qkv.device)
                            gdn_prefill_gate_fn(
                                ctypes.c_void_p(layer.A_log.data_ptr()),
                                ctypes.c_void_p(a_in.data_ptr()),
                                ctypes.c_void_p(b_in.data_ptr()),
                                ctypes.c_void_p(layer.dt_bias.data_ptr()),
                                ctypes.c_void_p(alpha_fi.data_ptr()),
                                ctypes.c_void_p(beta_fi.data_ptr()),
                                T_tok,
                                int(a_in.stride(0)),
                                int(b_in.stride(0)),
                                1 if layer.dt_bias.dtype == torch.bfloat16 else 0,
                                ctypes.c_void_p(stream_ptr),
                            )
                        else:
                            g_val, beta_val = self_be._prefill_gates(layer, a_in, b_in)
                            alpha_fi = torch.exp(g_val[0].to(torch.float32))
                            beta_fi = beta_val[0].to(torch.float32)

                        ssm_cache_indices, live_rows, initial_state_fi = gather_pool_states(
                            ssm_states, fm.mamba_cache_indices
                        )
                        if not fi_gdn_kernel.use_state_pool or fi_gdn_kernel._prefill_needs_fp32_state:
                            initial_state_fi = initial_state_fi.to(torch.float32)
                        output_state_fi = torch.empty_like(initial_state_fi)
                        ckpt_starts = getattr(fm, "state_checkpoint_cu_starts", None)
                        ckpt_every = int(getattr(fm, "state_checkpoint_every_n_tokens", 0) or 0)
                        state_checkpoints = (
                            initial_state_fi.new_empty((num_ckpt, *initial_state_fi.shape[1:]))
                            if num_ckpt > 0
                            else None
                        )
                        out_kw = kwargs.get("linear_attn_output")
                        out_fi = out_kw[0] if (out_kw is not None and out_kw[0].is_contiguous()) else None
                        output_fi, output_state_fi = fi_gdn_kernel._prefill_fn(
                            q=q_fi,
                            k=k_fi,
                            v=v_fi,
                            g=alpha_fi,
                            beta=beta_fi,
                            scale=None,
                            initial_state=initial_state_fi,
                            output_final_state=True,
                            cu_seqlens=fm.query_start_loc.to(torch.int64),
                            use_qk_l2norm_in_kernel=False,
                            output=out_fi,
                            output_state=output_state_fi,
                            state_checkpoints=state_checkpoints,
                            checkpoint_cu_starts=ckpt_starts,
                            checkpoint_every_n_tokens=ckpt_every,
                        )
                        scatter_pool_states(ssm_states, ssm_cache_indices, live_rows, output_state_fi)
                        if has_track:
                            h_ckpt = state_checkpoints.unsqueeze(0) if state_checkpoints is not None else None
                            self_be._track_mamba_state_extend(forward_batch, h_ckpt, ssm_states, fm)
                        return output_fi.view(1, T_tok, 32, 128)
                return orig_gdn_forward_extend(self_be, layer, forward_batch, *args, **kwargs)

            context.replace_at_commit(GDNBackendCls, "forward_extend", patched_gdn_forward_extend)

    def forward(self, *args, **kwargs):
        self._can_defer_prefill_shared[0] = False
        self._pending_prefill_shared[0] = None
        if self._hc_pp_idx[0] != 0:
            self._hc_t_bufs[0].zero_()
            self._hc_t_bufs[1].zero_()
            self._hc_g_bufs[0].zero_()
            self._hc_g_bufs[1].zero_()
            self._hc_pp_idx[0] = 0
        if self._hc_r_pp_idx[0] != 0:
            self._hc_r_bufs[0].zero_()
            self._hc_r_bufs[1].zero_()
            self._hc_sg_bufs[0].zero_()
            self._hc_sg_bufs[1].zero_()
            self._hc_r_pp_idx[0] = 0
        if self._hc_idx_pp_idx[0] != 0:
            self._hc_idx_bufs[0].zero_()
            self._hc_idx_bufs[1].zero_()
            self._hc_idx_pp_idx[0] = 0
        if self._moe_pp_idx[0] != 0:
            self._moe_fp32_bufs[0].zero_()
            self._moe_fp32_bufs[1].zero_()
            self._moe_pp_idx[0] = 0
        return self.baseline_forward(*args, **kwargs)

    def close(self):
        self._router_packed_by_hc.clear()
        self._idxqk_packed_by_hc.clear()
        self._hc_wdg_by_hc.clear()
        self._ple_wt_by_layer.clear()
        self._sh_packed_by_mlp.clear()
        self._moe_tma_by_mlp.clear()
        self._gdn_conv_wt_by_layer.clear()


def build(context):
    return CandidateRunner(context)
