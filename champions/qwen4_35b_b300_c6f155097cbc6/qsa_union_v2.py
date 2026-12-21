"""SM103a QSA Block-4 Compacted Union v2:
1. BQ=8 (BLOCK_M=64) optimized: -inf single-where + load-V-after-QK + tunable BLOCK_BLKS/warps/stages
2. BQ=16 (BLOCK_M=128) uint16 bitmask union: 2x Blackwell TC MMA efficiency (128x64 vs 64x64) + 2x fewer KV loads!
"""
from __future__ import annotations

import ctypes
import torch
import triton
import triton.language as tl

_CUDA_BQ16_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

// Compact union of BQ=16 consecutive queries' block-4 indices in SMEM using uint16 bitmasks!
// SMEM usage: max_blocks * 2 bytes (max_kv=32768 -> max_blocks=8192 -> 16 KB SMEM; max_kv=65536 -> 32 KB SMEM).
__global__ __launch_bounds__(256)
void build_qsa_block_union_bq16_kernel(
    const int32_t* __restrict__ IDX,
    const int32_t* __restrict__ cu_q,
    const int32_t* __restrict__ kv_lens,
    int32_t* __restrict__ union_blks,
    uint16_t* __restrict__ union_masks,
    int32_t* __restrict__ union_lens,
    int max_qb, int batch_size, int topk,
    int max_blocks, int max_union,
    int64_t si_m, int has_kv_lens, int q_offset_start
) {
    extern __shared__ uint32_t s_words[]; // ceil(max_blocks / 2) uint32s = max_blocks uint16s
    __shared__ uint32_t s_count;
    __shared__ uint32_t s_warp_cnt[8];
    __shared__ uint32_t s_warp_off[8];

    const int q_blk = blockIdx.x;
    const int batch = blockIdx.y;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    const int group_id = batch * max_qb + q_blk;
    const int q_start = __ldg(cu_q + batch);
    const int q_end   = __ldg(cu_q + batch + 1);
    const int q_len   = q_end - q_start;
    const int q_rel_base = q_offset_start + q_blk * 16;

    if (q_rel_base >= q_len) {
        if (tid == 0) union_lens[group_id] = 0;
        return;
    }

    const int n_q = min(16, q_len - q_rel_base);
    const int num_words = (max_blocks + 1) >> 1;

    for (int w = tid; w < num_words; w += 256) {
        s_words[w] = 0u;
    }
    if (tid == 0) s_count = 0u;
    __syncthreads();

    // 16 half-warps (16 threads per query!) -> 256 threads = 16 queries in parallel!
    const int hw = tid >> 4;
    const int lane16 = tid & 15;
    if (hw < n_q) {
        const int qi = hw;
        const int q_rel = q_rel_base + qi;
        const int32_t* idx_row = IDX + ((int64_t)q_start + q_rel) * si_m;
        const uint32_t bit = 1u << qi;
        int32_t prev_blk = -1;
        for (int base = lane16 * 4; base < topk; base += 64) {
            int32_t t0 = __ldg(idx_row + base);
            int32_t t1 = (base + 1 < topk) ? __ldg(idx_row + base + 1) : -1;
            int32_t t2 = (base + 2 < topk) ? __ldg(idx_row + base + 2) : -1;
            int32_t t3 = (base + 3 < topk) ? __ldg(idx_row + base + 3) : -1;
            int32_t toks[4] = {t0, t1, t2, t3};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int32_t tk = toks[k];
                if (tk >= 0) {
                    int32_t blk = tk >> 2;
                    if (blk != prev_blk && blk < max_blocks) {
                        prev_blk = blk;
                        uint32_t shift = (uint32_t)(blk & 1) * 16u;
                        atomicOr(&s_words[blk >> 1], bit << shift);
                    }
                }
            }
        }
    }
    __syncthreads();

    int32_t* dst_blks = union_blks + (int64_t)group_id * max_union;
    uint16_t* dst_masks = union_masks + (int64_t)group_id * max_union;
    const uint16_t* s_u16 = reinterpret_cast<const uint16_t*>(s_words);

    uint32_t base_out = 0u;
    for (int blk_base = 0; blk_base < max_blocks; blk_base += 256) {
        int b = blk_base + tid;
        uint16_t m = (b < max_blocks) ? s_u16[b] : 0;
        uint32_t ballot = __ballot_sync(0xffffffff, m != 0);
        if (lane == 0) s_warp_cnt[warp] = __popc(ballot);
        __syncthreads();
        if (warp == 0) {
            uint32_t c = (lane < 8) ? s_warp_cnt[lane] : 0u;
            uint32_t sum = c;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t prev = __shfl_up_sync(0xffffffff, sum, off);
                if (lane >= off && lane < 8) sum += prev;
            }
            if (lane < 8) s_warp_off[lane] = sum - c;
            if (lane == 7) s_count = sum;
        }
        __syncthreads();
        if (m != 0) {
            uint32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
            uint32_t pos = base_out + s_warp_off[warp] + lane_off;
            if ((int)pos < max_union) {
                dst_blks[pos] = b;
                dst_masks[pos] = m;
            }
        }
        base_out += s_count;
        __syncthreads();
    }

    if (tid == 0) {
        union_lens[group_id] = (int32_t)min((int)base_out, max_union);
    }
}

} // namespace

extern "C" void build_qsa_block_union_bq16_launch(
    const void* IDX, const void* cu_q, const void* kv_lens,
    void* union_blks, void* union_masks, void* union_lens,
    int max_qb, int batch_size, int topk,
    int max_blocks, int max_union,
    int64_t si_m, int has_kv_lens, int q_offset_start, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(max_qb, batch_size, 1);
    size_t smem = (size_t)(((max_blocks + 1) >> 1) * sizeof(uint32_t));
    build_qsa_block_union_bq16_kernel<<<grid, 256, smem, stream>>>(
        (const int32_t*)IDX, (const int32_t*)cu_q, (const int32_t*)kv_lens,
        (int32_t*)union_blks, (uint16_t*)union_masks, (int32_t*)union_lens,
        max_qb, batch_size, topk, max_blocks, max_union, si_m, has_kv_lens, q_offset_start);
}
"""


class QsaUnionBQ16Mod:
    def __init__(self, lib):
        self._lib = lib
        self._fn = lib.build_qsa_block_union_bq16_launch
        self._fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._fn.restype = None

    def build_union(
        self,
        indices: torch.Tensor,
        cu_q: torch.Tensor,
        kv_lens: torch.Tensor | None,
        max_q: int,
        batch_size: int,
        max_kv: int,
        q_offset_start: int = 0,
    ):
        q_span = max(0, max_q - q_offset_start)
        max_qb = (q_span + 15) // 16
        max_blocks = (max_kv + 3) // 4
        topk = indices.shape[-1]
        max_union = min(max_blocks, 16 * ((topk + 3) // 4 + 2))
        n_groups = batch_size * max_qb
        union_blks = torch.empty((n_groups, max_union), dtype=torch.int32, device=indices.device)
        union_masks = torch.empty((n_groups, max_union), dtype=torch.uint16, device=indices.device)
        union_lens = torch.empty((n_groups,), dtype=torch.int32, device=indices.device)
        has_kvl = 1 if kv_lens is not None else 0
        self._fn(
            indices.data_ptr(),
            cu_q.data_ptr(),
            kv_lens.data_ptr() if has_kvl else 0,
            union_blks.data_ptr(),
            union_masks.data_ptr(),
            union_lens.data_ptr(),
            int(max_qb),
            int(batch_size),
            int(topk),
            int(max_blocks),
            int(max_union),
            int(indices.stride(0)),
            has_kvl,
            int(q_offset_start),
            torch.cuda.current_stream().cuda_stream,
        )
        return union_blks, union_masks, union_lens


def compile_bq16_module(context) -> QsaUnionBQ16Mod:
    lib, _ = context.compile_cuda_raw("qsa_union_builder_bq16_v1", _CUDA_BQ16_SRC)
    return QsaUnionBQ16Mod(lib)


@triton.jit
def qsa_union_v2_kernel(
    q, k, v, out,
    union_blks, union_masks, union_lens,
    cu_q, cu_k, kv_lens,
    scale, u_stride,
    sq_m: tl.constexpr, sq_h: tl.constexpr, sq_d: tl.constexpr,
    sk_n: tl.constexpr, sk_h: tl.constexpr, sk_d: tl.constexpr,
    sv_n: tl.constexpr, sv_h: tl.constexpr, sv_d: tl.constexpr,
    so_m: tl.constexpr, so_h: tl.constexpr, so_d: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_Q: tl.constexpr,      # 8 or 16
    BLOCK_M: tl.constexpr,      # BLOCK_Q * 8 (64 or 128)
    BLOCK_BLKS: tl.constexpr,   # 16 (= 64 tokens)
    BLOCK_N: tl.constexpr,      # BLOCK_BLKS * 4
    HEAD_DIM: tl.constexpr,     # 256
    IS_CHUNK: tl.constexpr,
    MAX_Q_BLOCKS,
    Q_OFFSET_START,
):
    q_blk = (MAX_Q_BLOCKS - 1 - tl.program_id(0)).to(tl.int64)
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS

    q_start = tl.load(cu_q + batch).to(tl.int64)
    q_end = tl.load(cu_q + batch + 1).to(tl.int64)
    q_len = q_end - q_start
    q_rel_base = Q_OFFSET_START + q_blk * BLOCK_Q
    if q_rel_base >= q_len:
        return

    group_id = batch * MAX_Q_BLOCKS + q_blk
    u_len = tl.load(union_lens + group_id).to(tl.int32)

    if IS_CHUNK:
        k_start = tl.load(cu_k + batch).to(tl.int64)
        kv_len = tl.load(kv_lens + batch).to(tl.int64)
        base_vis = kv_len - q_len + 1
    else:
        k_start = q_start
        kv_len = q_len
        base_vis = 1

    offs_m = tl.arange(0, BLOCK_M)
    offs_q_in_blk = offs_m // GROUP_SIZE
    offs_h_in_grp = offs_m % GROUP_SIZE
    q_rel = q_rel_base + offs_q_in_blk
    valid_m = q_rel < q_len
    q_global = q_start + tl.where(valid_m, q_rel, 0)
    q_vis = q_rel + base_vis
    q_bit = (1 << offs_q_in_blk).to(tl.int32)

    offs_d = tl.arange(0, HEAD_DIM)
    head_start = group * GROUP_SIZE
    q_values = tl.load(
        q + q_global[:, None] * sq_m + (head_start + offs_h_in_grp[:, None]) * sq_h + offs_d[None, :] * sq_d,
        mask=valid_m[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408889634).to(q_values.dtype)

    k_base = k + k_start * sk_n + group * sk_h
    v_base = v + k_start * sv_n + group * sv_h
    ub_row = union_blks + group_id * u_stride
    um_row = union_masks + group_id * u_stride

    max_value = tl.full([BLOCK_M], -1e30, tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    offs_b = tl.arange(0, BLOCK_BLKS)
    offs_4 = tl.arange(0, 4)

    for b_start in range(0, u_len, BLOCK_BLKS):
        cur_b = b_start + offs_b
        valid_b = cur_b < u_len
        blks = tl.load(ub_row + cur_b, mask=valid_b, other=0)
        bmasks = tl.load(um_row + cur_b, mask=valid_b, other=0).to(tl.int32)

        tok_n = tl.reshape(blks[:, None] * 4 + offs_4[None, :], [BLOCK_N])
        valid_n = tl.reshape(tl.broadcast_to(valid_b[:, None], [BLOCK_BLKS, 4]), [BLOCK_N]) & (tok_n < kv_len)

        keys_nd = tl.load(
            k_base + tok_n[:, None].to(tl.int64) * sk_n + offs_d[None, :] * sk_d,
            mask=valid_n[:, None],
            other=0.0,
        ).to(q_values.dtype)

        scores = tl.dot(q_values, tl.trans(keys_nd))

        bm_n = tl.reshape(tl.broadcast_to(bmasks[:, None], [BLOCK_BLKS, 4]), [BLOCK_N])
        mask_mn = ((bm_n[None, :] & q_bit[:, None]) != 0) & (tok_n[None, :] < q_vis[:, None]) & valid_n[None, :]

        scores = tl.where(mask_mn, scores, -float("inf"))
        tile_max = tl.max(scores, 1)
        next_max = tl.maximum(max_value, tile_max)
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])

        values = tl.load(
            v_base + tok_n[:, None].to(tl.int64) * sv_n + offs_d[None, :] * sv_d,
            mask=valid_n[:, None],
            other=0.0,
        ).to(q_values.dtype)

        accumulator = tl.dot(probabilities.to(values.dtype), values, accumulator * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max

    inv_norm = tl.where(normalizer > 0.0, 1.0 / normalizer, 0.0)
    output = (accumulator * inv_norm[:, None]).to(out.dtype.element_ty)
    tl.store(
        out + q_global[:, None] * so_m + (head_start + offs_h_in_grp[:, None]) * so_h + offs_d[None, :] * so_d,
        output,
        mask=valid_m[:, None],
    )
