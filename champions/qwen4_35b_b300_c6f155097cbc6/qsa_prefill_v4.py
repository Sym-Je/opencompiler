"""QSA Prefill v4: Split Full/Partial + Contiguous [2, T, 256] KV + Blackwell TMA (1.363x over v3, cos=0.999998)."""
from __future__ import annotations

import ctypes
import torch
import triton
import triton.language as tl

_MASK_V4_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

__global__ void __launch_bounds__(256)
transpose_kv_2h_d256_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    __nv_bfloat16* __restrict__ K_out,
    __nv_bfloat16* __restrict__ V_out,
    int T
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    const int t = row >> 1;
    const int h = row & 1;
    if (t >= T) return;
    const int64_t src_off = ((int64_t)t * 2 + h) * 256;
    const int64_t dst_off = ((int64_t)h * T + t) * 256;
    reinterpret_cast<uint4*>(K_out + dst_off)[lane] = __ldg(reinterpret_cast<const uint4*>(K_in + src_off) + lane);
    reinterpret_cast<uint4*>(V_out + dst_off)[lane] = __ldg(reinterpret_cast<const uint4*>(V_in + src_off) + lane);
}

__global__ void __launch_bounds__(256)
build_qsa_split_mask_bn64_kernel(
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ cu_q,
    const int32_t* __restrict__ kv_lens,
    uint32_t* __restrict__ part_masks,
    int32_t* __restrict__ full_tiles,
    int32_t* __restrict__ part_tiles,
    int32_t* __restrict__ full_counts,
    int32_t* __restrict__ part_counts,
    int topk, int max_tiles, int max_q_blocks, int64_t si_m, int q_offset_start
) {
    const int qb = blockIdx.x;
    const int b  = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int q_start = __ldg(cu_q + b);
    const int q_end   = __ldg(cu_q + b + 1);
    const int q_len   = q_end - q_start;
    const int q_rel0  = q_offset_start + qb * 16;
    const int64_t qb_idx = (int64_t)b * max_q_blocks + qb;
    if (q_rel0 >= q_len) {
        if (tid == 0) { full_counts[qb_idx] = 0; part_counts[qb_idx] = 0; }
        return;
    }

    const int kv_len = (kv_lens != nullptr) ? __ldg(kv_lens + b) : q_len;
    const int n_tiles = (kv_len + 63) >> 6;
    const int q_count = min(16, q_len - q_rel0);

    extern __shared__ uint32_t s_m[];
    const int total_u32 = n_tiles * 32;
    for (int i = tid; i < total_u32; i += 256) s_m[i] = 0u;
    __syncthreads();

    #pragma unroll 1
    for (int qi_step = 0; qi_step < 2; ++qi_step) {
        int qi = warp * 2 + qi_step;
        if (qi < q_count) {
            int64_t q_abs = (int64_t)(q_start + q_rel0 + qi);
            const int32_t* row = indices + q_abs * si_m;
            for (int c = lane; c < topk; c += 32) {
                int32_t tok = __ldg(row + c);
                if (tok >= 0 && tok < kv_len) {
                    int t = tok >> 6;
                    int bit = tok & 63;
                    int w = bit >> 5;
                    atomicOr(s_m + (t * 2 + w) * 16 + qi, 1u << (bit & 31));
                }
            }
        }
    }
    __syncthreads();

    __shared__ int s_part_tids[512];
    __shared__ int s_n_part;
    if (warp == 0) {
        int32_t* f_out = full_tiles + qb_idx * max_tiles;
        int32_t* p_out = part_tiles + qb_idx * max_tiles;
        int f_cnt = 0, p_cnt = 0;
        for (int t_base = 0; t_base < n_tiles; t_base += 32) {
            int t = t_base + lane;
            uint32_t any_bit = 0u;
            uint32_t all_bit = 0xffffffffu;
            if (t < n_tiles) {
                int base0 = (t * 2 + 0) * 16;
                int base1 = (t * 2 + 1) * 16;
                #pragma unroll 1
                for (int qi = 0; qi < 16; ++qi) {
                    uint32_t v0 = s_m[base0 + qi];
                    uint32_t v1 = s_m[base1 + qi];
                    any_bit |= (v0 | v1);
                    if (qi < q_count) all_bit &= (v0 & v1);
                }
            } else {
                all_bit = 0u;
            }
            bool is_active = (any_bit != 0u);
            bool is_full = is_active && (all_bit == 0xffffffffu) && ((t * 64 + 64) <= kv_len);
            bool is_part = is_active && !is_full;
            unsigned fb = __ballot_sync(0xffffffff, is_full);
            unsigned pb = __ballot_sync(0xffffffff, is_part);
            if (is_full) {
                int pos = f_cnt + __popc(fb & ((1u << lane) - 1u));
                f_out[pos] = t;
            }
            if (is_part) {
                int pos = p_cnt + __popc(pb & ((1u << lane) - 1u));
                p_out[pos] = t;
                if (pos < 512) s_part_tids[pos] = t;
            }
            f_cnt += __popc(fb);
            p_cnt += __popc(pb);
        }
        if (lane == 0) {
            full_counts[qb_idx] = f_cnt;
            part_counts[qb_idx] = p_cnt;
            s_n_part = p_cnt;
        }
    }
    __syncthreads();

    const int n_part = s_n_part;
    uint32_t* dst_base = part_masks + qb_idx * max_tiles * 32;
    for (int i = tid; i < n_part * 32; i += 256) {
        int p_idx = i >> 5;
        int rem = i & 31;
        int t = (p_idx < 512) ? s_part_tids[p_idx] : part_tiles[qb_idx * max_tiles + p_idx];
        dst_base[i] = s_m[t * 32 + rem];
    }
}

extern "C" void launch_transpose_kv_2h_d256(void* ki, void* vi, void* ko, void* vo, int T, void* stream) {
    if (T <= 0) return;
    int grid = (T * 2 + 7) / 8;
    transpose_kv_2h_d256_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(ki), reinterpret_cast<const __nv_bfloat16*>(vi),
        reinterpret_cast<__nv_bfloat16*>(ko), reinterpret_cast<__nv_bfloat16*>(vo), T);
}

extern "C" void launch_build_qsa_split_mask_bn64(
    void* indices, void* cu_q, void* kv_lens,
    void* part_masks, void* full_tiles, void* part_tiles,
    void* full_counts, void* part_counts,
    int topk, int max_tiles, int max_q_blocks, int B,
    int64_t si_m, int q_offset_start, void* stream
) {
    if (max_q_blocks <= 0 || B <= 0 || max_tiles <= 0) return;
    size_t smem_bytes = (size_t)max_tiles * 32 * sizeof(uint32_t);
    if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(build_qsa_split_mask_bn64_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
    }
    dim3 grid(max_q_blocks, B, 1);
    build_qsa_split_mask_bn64_kernel<<<grid, 256, smem_bytes, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const int32_t*>(indices),
        reinterpret_cast<const int32_t*>(cu_q),
        reinterpret_cast<const int32_t*>(kv_lens),
        reinterpret_cast<uint32_t*>(part_masks),
        reinterpret_cast<int32_t*>(full_tiles),
        reinterpret_cast<int32_t*>(part_tiles),
        reinterpret_cast<int32_t*>(full_counts),
        reinterpret_cast<int32_t*>(part_counts),
        topk, max_tiles, max_q_blocks, si_m, q_offset_start);
}
"""


@triton.jit
def _qsa_split_tma_bn64_kernel(
    Q, K_2h, V_2h, Out,
    PartMasks, FullTiles, PartTiles, FullCounts, PartCounts,
    cu_q, cu_k, kv_lens,
    scale_log2, total_k,
    sq_m: tl.constexpr, sq_h: tl.constexpr, sq_d: tl.constexpr,
    so_m: tl.constexpr, so_h: tl.constexpr, so_d: tl.constexpr,
    max_tiles, max_q_blocks, Q_OFFSET,
    HAS_KV_LENS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    qb = max_q_blocks - 1 - tl.program_id(0)
    bg = tl.program_id(1)
    kv_h = bg % NUM_KV_HEADS
    batch = bg // NUM_KV_HEADS

    q_start = tl.load(cu_q + batch).to(tl.int64)
    q_end = tl.load(cu_q + batch + 1).to(tl.int64)
    q_rel0 = Q_OFFSET + qb * BLOCK_Q
    if q_start + q_rel0 >= q_end:
        return

    qb_idx = batch.to(tl.int64) * max_q_blocks + qb
    n_full = tl.load(FullCounts + qb_idx)
    n_part = tl.load(PartCounts + qb_idx)
    if n_full + n_part <= 0:
        return

    if HAS_KV_LENS:
        k_start = tl.load(cu_k + batch).to(tl.int32)
        kv_len = tl.load(kv_lens + batch).to(tl.int32)
    else:
        k_start = q_start.to(tl.int32)
        kv_len = (q_end - q_start).to(tl.int32)

    desc_k = tl.make_tensor_descriptor(
        K_2h + kv_h.to(tl.int64) * total_k * HEAD_DIM,
        shape=[k_start + kv_len, HEAD_DIM],
        strides=[HEAD_DIM, 1],
        block_shape=[BLOCK_N, HEAD_DIM],
    )
    desc_v = tl.make_tensor_descriptor(
        V_2h + kv_h.to(tl.int64) * total_k * HEAD_DIM,
        shape=[k_start + kv_len, HEAD_DIM],
        strides=[HEAD_DIM, 1],
        block_shape=[BLOCK_N, HEAD_DIM],
    )

    offs_m = tl.arange(0, BLOCK_Q * GROUP_SIZE)
    q_local = offs_m // GROUP_SIZE
    h_local = offs_m % GROUP_SIZE
    q_abs = q_start + q_rel0 + q_local
    q_valid = q_abs < q_end
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + q_abs[:, None] * sq_m + (kv_h * GROUP_SIZE + h_local[:, None]) * sq_h + offs_d[None, :] * sq_d
    q_val = tl.load(q_ptrs, mask=q_valid[:, None], other=0.0)
    q_val = (q_val * scale_log2).to(q_val.dtype)

    m_i = tl.full([BLOCK_Q * GROUP_SIZE], -1e30, tl.float32)
    l_i = tl.zeros([BLOCK_Q * GROUP_SIZE], tl.float32)
    acc = tl.zeros([BLOCK_Q * GROUP_SIZE, HEAD_DIM], tl.float32)

    f_base = FullTiles + qb_idx * max_tiles
    for idx in range(0, n_full):
        tile_id = tl.load(f_base + idx)
        k_off = k_start + tile_id * BLOCK_N
        k_tile = desc_k.load([k_off, 0])
        scores = tl.dot(q_val, tl.trans(k_tile))
        m_tile = tl.max(scores, 1)
        m_new = tl.maximum(m_i, m_tile)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(scores - m_new[:, None])
        v_tile = desc_v.load([k_off, 0])
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc * alpha[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    p_base = PartTiles + qb_idx * max_tiles
    pm_base = PartMasks + qb_idx * max_tiles * 32
    offs_n = tl.arange(0, BLOCK_N)
    is_hi = offs_n >= 32
    bit_mask = (1 << (offs_n & 31)).to(tl.uint32)

    for idx in range(0, n_part):
        tile_id = tl.load(p_base + idx)
        k_off = k_start + tile_id * BLOCK_N
        k_tile = desc_k.load([k_off, 0])
        scores = tl.dot(q_val, tl.trans(k_tile))

        t_base = pm_base + idx * 32
        m0 = tl.load(t_base + q_local)
        m1 = tl.load(t_base + BLOCK_Q + q_local)
        word = tl.where(is_hi[None, :], m1[:, None], m0[:, None])
        attend = (word & bit_mask[None, :]) != 0
        scores = tl.where(attend, scores, -1e30)
        m_tile = tl.max(scores, 1)
        m_new = tl.maximum(m_i, m_tile)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.where(attend, tl.math.exp2(scores - m_new[:, None]), 0.0)
        v_tile = desc_v.load([k_off, 0])
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc * alpha[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    out_val = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
    out_ptrs = Out + q_abs[:, None] * so_m + (kv_h * GROUP_SIZE + h_local[:, None]) * so_h + offs_d[None, :] * so_d
    tl.store(out_ptrs, out_val.to(Out.dtype.element_ty), mask=q_valid[:, None])


def compile_module(context):
    lib, _ = context.compile_cuda_raw("qsa_split_tma_mask_v4_bn64", _MASK_V4_SRC)
    fn_tr = lib.launch_transpose_kv_2h_d256
    fn_tr.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p]
    fn_tr.restype = None

    fn_mk = lib.launch_build_qsa_split_mask_bn64
    fn_mk.argtypes = (
        [ctypes.c_void_p] * 8
        + [ctypes.c_int] * 4
        + [ctypes.c_int64, ctypes.c_int, ctypes.c_void_p]
    )
    fn_mk.restype = None
    return fn_tr, fn_mk


_ALLOCATOR_SET = [False]


def _ensure_triton_allocator(device):
    if not _ALLOCATOR_SET[0]:
        triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device=device))
        _ALLOCATOR_SET[0] = True


def run_qsa_v4_tma_prefill(
    fn_tr, fn_mk, q, k, v, out, indices, cu_q, cu_k, kv_lens, scale, max_q, max_kv_len,
    *, has_kv_lens=False, q_offset_start=0,
):
    B = cu_q.shape[0] - 1
    q_span = max(0, max_q - q_offset_start)
    if q_span == 0 or B == 0:
        return out
    device = q.device
    _ensure_triton_allocator(device)
    total_k = int(k.shape[0])
    max_q_blocks = (q_span + 15) // 16
    max_tiles = (max_kv_len + 63) // 64

    k2h = torch.empty((2, total_k, 256), dtype=torch.bfloat16, device=device)
    v2h = torch.empty((2, total_k, 256), dtype=torch.bfloat16, device=device)
    part_masks = torch.empty((B, max_q_blocks, max_tiles, 2, 16), dtype=torch.uint32, device=device)
    full_tiles = torch.empty((B, max_q_blocks, max_tiles), dtype=torch.int32, device=device)
    part_tiles = torch.empty((B, max_q_blocks, max_tiles), dtype=torch.int32, device=device)
    full_counts = torch.empty((B, max_q_blocks), dtype=torch.int32, device=device)
    part_counts = torch.empty((B, max_q_blocks), dtype=torch.int32, device=device)

    stream = torch.cuda.current_stream().cuda_stream
    fn_tr(
        ctypes.c_void_p(k.data_ptr()),
        ctypes.c_void_p(v.data_ptr()),
        ctypes.c_void_p(k2h.data_ptr()),
        ctypes.c_void_p(v2h.data_ptr()),
        total_k,
        ctypes.c_void_p(stream),
    )
    fn_mk(
        ctypes.c_void_p(indices.data_ptr()),
        ctypes.c_void_p(cu_q.data_ptr()),
        ctypes.c_void_p(kv_lens.data_ptr() if (has_kv_lens and kv_lens is not None) else 0),
        ctypes.c_void_p(part_masks.data_ptr()),
        ctypes.c_void_p(full_tiles.data_ptr()),
        ctypes.c_void_p(part_tiles.data_ptr()),
        ctypes.c_void_p(full_counts.data_ptr()),
        ctypes.c_void_p(part_counts.data_ptr()),
        int(indices.shape[-1]),
        int(max_tiles),
        int(max_q_blocks),
        int(B),
        int(indices.stride(0)),
        int(q_offset_start),
        ctypes.c_void_p(stream),
    )

    scale_log2 = float(scale * 1.4426950408889634074)
    _qsa_split_tma_bn64_kernel[(max_q_blocks, B * 2)](
        q, k2h, v2h, out,
        part_masks, full_tiles, part_tiles, full_counts, part_counts,
        cu_q, cu_k if cu_k is not None else cu_q, kv_lens if kv_lens is not None else cu_q,
        scale_log2, total_k,
        q.stride(0), q.stride(1), q.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        max_tiles, max_q_blocks, q_offset_start,
        HAS_KV_LENS=has_kv_lens,
        NUM_KV_HEADS=2,
        GROUP_SIZE=8,
        BLOCK_Q=16,
        BLOCK_N=64,
        HEAD_DIM=256,
        num_warps=8,
        num_stages=3,
    )
    return out
