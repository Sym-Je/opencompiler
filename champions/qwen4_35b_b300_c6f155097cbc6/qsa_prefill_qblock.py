"""Q-Blocked Masked Sparse GQA Prefill v2 for QSA (GROUP_SIZE=8, HEAD_DIM=256).

Groups BLOCK_Q=16 consecutive queries (16 * 8 = 128 Q rows!) into one CTA so all
16 queries share K/V loads (16x less L2/HBM traffic) and saturate SM103 128x64
Tensor Cores with ZERO M-dimension padding, while preserving 100% exact per-query
sparse attention masks. Uses contiguous [B, max_q_blocks, max_tiles, 16] masks!
"""
from __future__ import annotations

import ctypes
import torch
import triton
import triton.language as tl


_BITMASK_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>

// Build contiguous per-tile masks [B, max_q_blocks, max_tiles, 16] (lo & hi uint32)
// AND per-Q-block active tile list [B, max_q_blocks, max_tiles].
// Grid: dim3(max_q_blocks, B, 1), Block: 256 threads (8 warps, 2 queries/warp -> 16 queries/CTA).
__global__ void __launch_bounds__(256)
build_qsa_tile_mask_v2_kernel(
    const int32_t* __restrict__ indices,   // [total_q, topk]
    const int32_t* __restrict__ cu_q,      // [B + 1]
    const int32_t* __restrict__ kv_lens,   // [B] or nullptr
    uint32_t* __restrict__ mask_lo,        // [B, max_q_blocks, max_tiles, 16]
    uint32_t* __restrict__ mask_hi,        // [B, max_q_blocks, max_tiles, 16]
    int32_t* __restrict__ active_tiles,    // [B, max_q_blocks, max_tiles]
    int32_t* __restrict__ active_counts,   // [B, max_q_blocks]
    int topk,
    int max_tiles,
    int max_q_blocks,
    int64_t si_m,
    int q_offset_start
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
    if (q_rel0 >= q_len) {
        if (tid == 0) active_counts[b * max_q_blocks + qb] = 0;
        return;
    }

    const int kv_len = (kv_lens != nullptr) ? __ldg(kv_lens + b) : q_len;
    const int n_tiles = (kv_len + 63) >> 6;
    const int q_count = min(16, q_len - q_rel0);

    // SMEM layout: s_lo[t * 16 + qi], s_hi[t * 16 + qi] -> ALREADY transposed for coalesced writes!
    extern __shared__ uint32_t smem[];
    uint32_t* s_lo = smem;                     // [n_tiles * 16]
    uint32_t* s_hi = smem + n_tiles * 16;      // [n_tiles * 16]

    const int total_u32 = 32 * n_tiles;
    for (int i = tid; i < total_u32; i += 256) {
        smem[i] = 0u;
    }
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
                    if (bit < 32) atomicOr(s_lo + t * 16 + qi, 1u << bit);
                    else          atomicOr(s_hi + t * 16 + qi, 1u << (bit - 32));
                }
            }
        }
    }
    __syncthreads();

    // Compact active tiles + write masks in coalesced order!
    const int64_t qb_idx = (int64_t)b * max_q_blocks + qb;
    if (warp == 0) {
        int32_t* act_out = active_tiles + qb_idx * max_tiles;
        int cnt = 0;
        for (int t_base = 0; t_base < n_tiles; t_base += 32) {
            int t = t_base + lane;
            uint32_t any_bit = 0u;
            uint32_t all_bit = 0xffffffffu;
            if (t < n_tiles) {
                int base16 = t * 16;
                #pragma unroll 1
                for (int qi = 0; qi < 16; ++qi) {
                    uint32_t lo = s_lo[base16 + qi];
                    uint32_t hi = s_hi[base16 + qi];
                    any_bit |= (lo | hi);
                    if (qi < q_count) all_bit &= (lo & hi);
                }
            } else {
                all_bit = 0u;
            }
            unsigned ballot = __ballot_sync(0xffffffff, any_bit != 0u);
            if (any_bit != 0u) {
                int pos = cnt + __popc(ballot & ((1u << lane) - 1u));
                int is_full = (all_bit == 0xffffffffu && (t * 64 + 64) <= kv_len) ? (1 << 30) : 0;
                act_out[pos] = t | is_full;
            }
            cnt += __popc(ballot);
        }
        if (lane == 0) {
            active_counts[qb_idx] = cnt;
        }
    }

    // Coalesced write of s_lo and s_hi -> mask_lo[qb_idx, 0..n_tiles-1, 0..15]
    uint32_t* dst_lo = mask_lo + qb_idx * max_tiles * 16;
    uint32_t* dst_hi = mask_hi + qb_idx * max_tiles * 16;
    const int n_elems = n_tiles * 16;
    for (int i = tid; i < n_elems; i += 256) {
        dst_lo[i] = s_lo[i];
        dst_hi[i] = s_hi[i];
    }
}

extern "C" void launch_build_qsa_tile_mask_v2(
    void* indices, void* cu_q, void* kv_lens,
    void* mask_lo, void* mask_hi,
    void* active_tiles, void* active_counts,
    int topk, int max_tiles, int max_q_blocks, int B,
    int64_t si_m, int q_offset_start, void* stream_ptr
) {
    if (max_q_blocks <= 0 || B <= 0 || max_tiles <= 0) return;
    size_t smem_bytes = (size_t)32 * max_tiles * sizeof(uint32_t);
    if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(build_qsa_tile_mask_v2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
    }
    dim3 grid(max_q_blocks, B, 1);
    build_qsa_tile_mask_v2_kernel<<<grid, 256, smem_bytes, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<const int32_t*>(indices),
        reinterpret_cast<const int32_t*>(cu_q),
        reinterpret_cast<const int32_t*>(kv_lens),
        reinterpret_cast<uint32_t*>(mask_lo),
        reinterpret_cast<uint32_t*>(mask_hi),
        reinterpret_cast<int32_t*>(active_tiles),
        reinterpret_cast<int32_t*>(active_counts),
        topk, max_tiles, max_q_blocks, si_m, q_offset_start
    );
}
"""


def compile_mask_builder(context):
    lib, _ = context.compile_cuda_raw("qsa_tile_mask_builder_v3_dfp", _BITMASK_CUDA_SRC)
    fn = lib.launch_build_qsa_tile_mask_v2
    fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
    ]
    fn.restype = None
    return fn


@triton.jit
def _qsa_qblock_prefill_v2_kernel(
    Q, K, V, Out,
    MaskLo, MaskHi, ActiveTiles, ActiveCounts,
    cu_q, cu_k, kv_lens,
    scale_log2,
    sq_m: tl.constexpr, sq_h: tl.constexpr, sq_d: tl.constexpr,
    sk_n: tl.constexpr, sk_h: tl.constexpr, sk_d: tl.constexpr,
    sv_n: tl.constexpr, sv_h: tl.constexpr, sv_d: tl.constexpr,
    so_m: tl.constexpr, so_h: tl.constexpr, so_d: tl.constexpr,
    max_tiles, max_q_blocks,
    Q_OFFSET,
    HAS_KV_LENS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,     # 8
    BLOCK_Q: tl.constexpr,        # 16 (BLOCK_M = 128)
    BLOCK_N: tl.constexpr,        # 64
    HEAD_DIM: tl.constexpr,       # 256
):
    qb = tl.program_id(0)
    bg = tl.program_id(1)
    kv_h = bg % NUM_KV_HEADS
    batch = bg // NUM_KV_HEADS

    q_start = tl.load(cu_q + batch).to(tl.int64)
    q_end = tl.load(cu_q + batch + 1).to(tl.int64)
    q_rel0 = Q_OFFSET + qb * BLOCK_Q
    if q_start + q_rel0 >= q_end:
        return

    qb_idx = batch.to(tl.int64) * max_q_blocks + qb
    n_active = tl.load(ActiveCounts + qb_idx)
    if n_active <= 0:
        return

    if HAS_KV_LENS:
        k_start = tl.load(cu_k + batch).to(tl.int64)
        kv_len = tl.load(kv_lens + batch).to(tl.int64)
    else:
        k_start = q_start
        kv_len = q_end - q_start

    offs_m = tl.arange(0, BLOCK_Q * GROUP_SIZE)
    q_local = offs_m // GROUP_SIZE
    h_local = offs_m % GROUP_SIZE
    q_abs = q_start + q_rel0 + q_local
    q_valid = q_abs < q_end
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + q_abs[:, None] * sq_m + (kv_h * GROUP_SIZE + h_local[:, None]) * sq_h + offs_d[None, :] * sq_d
    q_val = tl.load(q_ptrs, mask=q_valid[:, None], other=0.0)
    q_val = (q_val * scale_log2).to(q_val.dtype)

    k_base = K + k_start * sk_n + kv_h * sk_h
    v_base = V + k_start * sv_n + kv_h * sv_h
    act_base = ActiveTiles + qb_idx * max_tiles
    mlo_base = MaskLo + qb_idx * max_tiles * BLOCK_Q
    mhi_base = MaskHi + qb_idx * max_tiles * BLOCK_Q

    offs_n = tl.arange(0, BLOCK_N)
    is_hi = offs_n >= 32
    bit_mask = (1 << (offs_n & 31)).to(tl.uint32)

    m_i = tl.full([BLOCK_Q * GROUP_SIZE], -1e30, tl.float32)
    l_i = tl.zeros([BLOCK_Q * GROUP_SIZE], tl.float32)
    acc = tl.zeros([BLOCK_Q * GROUP_SIZE, HEAD_DIM], tl.float32)

    for idx in range(0, n_active):
        raw_tid = tl.load(act_base + idx)
        is_full = (raw_tid & (1 << 30)) != 0
        tile_id = (raw_tid & 0x3fffffff).to(tl.int64)
        k_pos = tile_id * BLOCK_N + offs_n
        k_valid = k_pos < kv_len

        k_tile = tl.load(
            k_base + k_pos[:, None] * sk_n + offs_d[None, :] * sk_d,
            mask=k_valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q_val, tl.trans(k_tile))

        if is_full:
            m_tile = tl.max(scores, 1)
            m_new = tl.maximum(m_i, m_tile)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(scores - m_new[:, None])
        else:
            # Contiguous 64B load of 16 uint32s!
            t_off = tile_id * BLOCK_Q + q_local
            m_lo = tl.load(mlo_base + t_off)
            m_hi = tl.load(mhi_base + t_off)
            word = tl.where(is_hi[None, :], m_hi[:, None], m_lo[:, None])
            attend = (word & bit_mask[None, :]) != 0

            scores = tl.where(attend, scores, -1e30)
            m_tile = tl.max(scores, 1)
            m_new = tl.maximum(m_i, m_tile)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.where(attend, tl.math.exp2(scores - m_new[:, None]), 0.0)

        v_tile = tl.load(
            v_base + k_pos[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=k_valid[:, None],
            other=0.0,
        )
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc * alpha[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    out_val = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
    out_ptrs = Out + q_abs[:, None] * so_m + (kv_h * GROUP_SIZE + h_local[:, None]) * so_h + offs_d[None, :] * so_d
    tl.store(out_ptrs, out_val.to(Out.dtype.element_ty), mask=q_valid[:, None])


def run_qsa_qblock_prefill(
    mask_fn, q, k, v, out, indices, cu_q, cu_k, kv_lens, scale, max_q, max_kv_len,
    *, has_kv_lens=False, q_offset_start=0, num_warps=8, num_stages=2,
):
    B = cu_q.shape[0] - 1
    q_span = max(0, max_q - q_offset_start)
    if q_span == 0 or B == 0:
        return out
    max_q_blocks = (q_span + 15) // 16
    max_tiles = (max_kv_len + 63) // 64
    device = q.device

    mask_lo = torch.empty((B, max_q_blocks, max_tiles, 16), dtype=torch.uint32, device=device)
    mask_hi = torch.empty((B, max_q_blocks, max_tiles, 16), dtype=torch.uint32, device=device)
    active_tiles = torch.empty((B, max_q_blocks, max_tiles), dtype=torch.int32, device=device)
    active_counts = torch.empty((B, max_q_blocks), dtype=torch.int32, device=device)

    stream = torch.cuda.current_stream().cuda_stream
    mask_fn(
        ctypes.c_void_p(indices.data_ptr()),
        ctypes.c_void_p(cu_q.data_ptr()),
        ctypes.c_void_p(kv_lens.data_ptr() if (has_kv_lens and kv_lens is not None) else 0),
        ctypes.c_void_p(mask_lo.data_ptr()),
        ctypes.c_void_p(mask_hi.data_ptr()),
        ctypes.c_void_p(active_tiles.data_ptr()),
        ctypes.c_void_p(active_counts.data_ptr()),
        int(indices.shape[-1]),
        int(max_tiles),
        int(max_q_blocks),
        int(B),
        int(indices.stride(0)),
        int(q_offset_start),
        ctypes.c_void_p(stream),
    )

    scale_log2 = float(scale * 1.4426950408889634074)
    _qsa_qblock_prefill_v2_kernel[(max_q_blocks, B * 2)](
        q, k, v, out,
        mask_lo, mask_hi, active_tiles, active_counts,
        cu_q, cu_k if cu_k is not None else cu_q, kv_lens if kv_lens is not None else cu_q,
        scale_log2,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        max_tiles, max_q_blocks,
        q_offset_start,
        HAS_KV_LENS=has_kv_lens,
        NUM_KV_HEADS=2,
        GROUP_SIZE=8,
        BLOCK_Q=16,
        BLOCK_N=64,
        HEAD_DIM=256,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
