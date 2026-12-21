"""SM103a QSA Block-4 Compacted Union v3 (BQ=16, BLOCK_M=128, Full/Partial Split!).
Splits each 16-query block's union of block-4 KV indices into:
  1. full_blks: mask == full_mask AND 4*b+3 < min_q_vis (65-80% of blocks!) -> ZERO masking, ZERO predication,
     ZERO bmasks loads, pure branch-free FlashAttention loop!
  2. part_blks + part_masks: boundary/partially-attended blocks -> exact uint16 bitmask + causal mask.
"""
from __future__ import annotations

import ctypes
import torch
import triton
import triton.language as tl

_CUDA_V3_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__global__ __launch_bounds__(256)
void build_qsa_block_union_bq16_split_kernel(
    const int32_t* __restrict__ IDX,
    const int32_t* __restrict__ cu_q,
    const int32_t* __restrict__ kv_lens,
    int32_t* __restrict__ full_blks,
    int32_t* __restrict__ full_lens,
    int32_t* __restrict__ part_blks,
    uint16_t* __restrict__ part_masks,
    int32_t* __restrict__ part_lens,
    int max_qb, int batch_size, int topk,
    int max_blocks, int max_union,
    int64_t si_m, int has_kv_lens, int q_offset_start
) {
    extern __shared__ uint32_t s_words[]; // ceil(max_blocks / 2) uint32s = max_blocks uint16s
    __shared__ uint32_t s_fcnt[8], s_foff[8], s_ftot;
    __shared__ uint32_t s_pcnt[8], s_poff[8], s_ptot;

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
        if (tid == 0) {
            full_lens[group_id] = 0;
            part_lens[group_id] = 0;
        }
        return;
    }

    const int kv_len = has_kv_lens ? __ldg(kv_lens + batch) : q_len;
    const int base_vis = kv_len - q_len + 1;
    const int min_q_vis = q_rel_base + base_vis;
    const int n_q = min(16, q_len - q_rel_base);
    const uint16_t full_mask = (n_q == 16) ? (uint16_t)0xFFFFu : (uint16_t)((1u << n_q) - 1u);
    const int num_words = (max_blocks + 1) >> 1;

    for (int w = tid; w < num_words; w += 256) {
        s_words[w] = 0u;
    }
    __syncthreads();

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

    int32_t* dst_fblks  = full_blks  + (int64_t)group_id * max_union;
    int32_t* dst_pblks  = part_blks  + (int64_t)group_id * max_union;
    uint16_t* dst_pmask = part_masks + (int64_t)group_id * max_union;
    const uint16_t* s_u16 = reinterpret_cast<const uint16_t*>(s_words);

    const int max_full_tok_limit = min(min_q_vis, kv_len);
    uint32_t base_f = 0u;
    uint32_t base_p = 0u;

    for (int blk_base = 0; blk_base < max_blocks; blk_base += 256) {
        int b = blk_base + tid;
        uint16_t m = (b < max_blocks) ? s_u16[b] : 0;
        bool is_f = (m == full_mask) && ((b * 4 + 3) < max_full_tok_limit);
        bool is_p = (m != 0) && !is_f;

        uint32_t fb = __ballot_sync(0xffffffff, is_f);
        uint32_t pb = __ballot_sync(0xffffffff, is_p);
        if (lane == 0) {
            s_fcnt[warp] = __popc(fb);
            s_pcnt[warp] = __popc(pb);
        }
        __syncthreads();
        if (warp == 0) {
            uint32_t fc = (lane < 8) ? s_fcnt[lane] : 0u;
            uint32_t pc = (lane < 8) ? s_pcnt[lane] : 0u;
            uint32_t fs = fc, ps = pc;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t pf = __shfl_up_sync(0xffffffff, fs, off);
                uint32_t pp = __shfl_up_sync(0xffffffff, ps, off);
                if (lane >= off && lane < 8) { fs += pf; ps += pp; }
            }
            if (lane < 8) {
                s_foff[lane] = fs - fc;
                s_poff[lane] = ps - pc;
            }
            if (lane == 7) {
                s_ftot = fs;
                s_ptot = ps;
            }
        }
        __syncthreads();
        if (is_f) {
            uint32_t pos = base_f + s_foff[warp] + __popc(fb & ((1u << lane) - 1u));
            if ((int)pos < max_union) dst_fblks[pos] = b;
        } else if (is_p) {
            uint32_t pos = base_p + s_poff[warp] + __popc(pb & ((1u << lane) - 1u));
            if ((int)pos < max_union) {
                dst_pblks[pos] = b;
                dst_pmask[pos] = m;
            }
        }
        base_f += s_ftot;
        base_p += s_ptot;
        __syncthreads();
    }

    if (tid == 0) {
        full_lens[group_id] = (int32_t)min((int)base_f, max_union);
        part_lens[group_id] = (int32_t)min((int)base_p, max_union);
    }
}

} // namespace

extern "C" void build_qsa_block_union_bq16_split_launch(
    const void* IDX, const void* cu_q, const void* kv_lens,
    void* full_blks, void* full_lens,
    void* part_blks, void* part_masks, void* part_lens,
    int max_qb, int batch_size, int topk,
    int max_blocks, int max_union,
    int64_t si_m, int has_kv_lens, int q_offset_start, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(max_qb, batch_size, 1);
    size_t smem = (size_t)(((max_blocks + 1) >> 1) * sizeof(uint32_t));
    build_qsa_block_union_bq16_split_kernel<<<grid, 256, smem, stream>>>(
        (const int32_t*)IDX, (const int32_t*)cu_q, (const int32_t*)kv_lens,
        (int32_t*)full_blks, (int32_t*)full_lens,
        (int32_t*)part_blks, (uint16_t*)part_masks, (int32_t*)part_lens,
        max_qb, batch_size, topk, max_blocks, max_union, si_m, has_kv_lens, q_offset_start);
}
"""


class QsaUnionSplitBQ16Mod:
    def __init__(self, lib):
        self._lib = lib
        self._fn = lib.build_qsa_block_union_bq16_split_launch
        self._fn.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_int] * 5
            + [ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn.restype = None

    def build_union_split(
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
        full_blks = torch.empty((n_groups, max_union), dtype=torch.int32, device=indices.device)
        full_lens = torch.empty((n_groups,), dtype=torch.int32, device=indices.device)
        part_blks = torch.empty((n_groups, max_union), dtype=torch.int32, device=indices.device)
        part_masks = torch.empty((n_groups, max_union), dtype=torch.uint16, device=indices.device)
        part_lens = torch.empty((n_groups,), dtype=torch.int32, device=indices.device)
        has_kvl = 1 if kv_lens is not None else 0
        self._fn(
            indices.data_ptr(),
            cu_q.data_ptr(),
            kv_lens.data_ptr() if has_kvl else 0,
            full_blks.data_ptr(),
            full_lens.data_ptr(),
            part_blks.data_ptr(),
            part_masks.data_ptr(),
            part_lens.data_ptr(),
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
        return full_blks, full_lens, part_blks, part_masks, part_lens


def compile_split_bq16_module(context) -> QsaUnionSplitBQ16Mod:
    lib, _ = context.compile_cuda_raw("qsa_union_builder_bq16_split_v3", _CUDA_V3_SRC)
    return QsaUnionSplitBQ16Mod(lib)


@triton.jit
def qsa_union_v3_split_kernel(
    q, k, v, out,
    full_blks, full_lens,
    part_blks, part_masks, part_lens,
    cu_q, cu_k, kv_lens,
    scale, u_stride,
    sq_m: tl.constexpr, sq_h: tl.constexpr, sq_d: tl.constexpr,
    sk_n: tl.constexpr, sk_h: tl.constexpr, sk_d: tl.constexpr,
    sv_n: tl.constexpr, sv_h: tl.constexpr, sv_d: tl.constexpr,
    so_m: tl.constexpr, so_h: tl.constexpr, so_d: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_Q: tl.constexpr,      # 16
    BLOCK_M: tl.constexpr,      # 128
    BLOCK_BLKS: tl.constexpr,   # 16 (= 64 tokens) or 32 (= 128 tokens)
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
    n_full = tl.load(full_lens + group_id).to(tl.int32)
    n_part = tl.load(part_lens + group_id).to(tl.int32)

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
    fb_row = full_blks + group_id * u_stride
    pb_row = part_blks + group_id * u_stride
    pm_row = part_masks + group_id * u_stride

    max_value = tl.full([BLOCK_M], -1e30, tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    offs_b = tl.arange(0, BLOCK_BLKS)
    offs_4 = tl.arange(0, 4)

    # ---- Phase 1a: Branch-free, Mask-free FULL interior tiles! ----
    n_full_aligned = (n_full // BLOCK_BLKS) * BLOCK_BLKS
    for b_start in range(0, n_full_aligned, BLOCK_BLKS):
        blks = tl.load(fb_row + b_start + offs_b)
        tok_n = tl.reshape(blks[:, None] * 4 + offs_4[None, :], [BLOCK_N])
        keys_nd = tl.load(k_base + tok_n[:, None].to(tl.int64) * sk_n + offs_d[None, :] * sk_d).to(q_values.dtype)
        scores = tl.dot(q_values, tl.trans(keys_nd))
        tile_max = tl.max(scores, 1)
        next_max = tl.maximum(max_value, tile_max)
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        values = tl.load(v_base + tok_n[:, None].to(tl.int64) * sv_n + offs_d[None, :] * sv_d).to(q_values.dtype)
        accumulator = tl.dot(probabilities.to(values.dtype), values, accumulator * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max

    # ---- Phase 1b: Optional 1 remainder tile of FULL blocks ----
    if n_full_aligned < n_full:
        cur_b = n_full_aligned + offs_b
        valid_b = cur_b < n_full
        blks = tl.load(fb_row + cur_b, mask=valid_b, other=0)
        tok_n = tl.reshape(blks[:, None] * 4 + offs_4[None, :], [BLOCK_N])
        valid_n = tl.reshape(tl.broadcast_to(valid_b[:, None], [BLOCK_BLKS, 4]), [BLOCK_N])
        keys_nd = tl.load(
            k_base + tok_n[:, None].to(tl.int64) * sk_n + offs_d[None, :] * sk_d,
            mask=valid_n[:, None], other=0.0,
        ).to(q_values.dtype)
        scores = tl.dot(q_values, tl.trans(keys_nd))
        scores = tl.where(valid_n[None, :], scores, -float("inf"))
        tile_max = tl.max(scores, 1)
        next_max = tl.maximum(max_value, tile_max)
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        values = tl.load(
            v_base + tok_n[:, None].to(tl.int64) * sv_n + offs_d[None, :] * sv_d,
            mask=valid_n[:, None], other=0.0,
        ).to(q_values.dtype)
        accumulator = tl.dot(probabilities.to(values.dtype), values, accumulator * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max

    # ---- Phase 2: PARTIAL / causal-boundary blocks only ----
    if n_part > 0:
        q_vis = q_rel + base_vis
        q_bit = (1 << offs_q_in_blk).to(tl.int32)
        for b_start in range(0, n_part, BLOCK_BLKS):
            cur_b = b_start + offs_b
            valid_b = cur_b < n_part
            blks = tl.load(pb_row + cur_b, mask=valid_b, other=0)
            bmasks = tl.load(pm_row + cur_b, mask=valid_b, other=0).to(tl.int32)
            tok_n = tl.reshape(blks[:, None] * 4 + offs_4[None, :], [BLOCK_N])
            valid_n = tl.reshape(tl.broadcast_to(valid_b[:, None], [BLOCK_BLKS, 4]), [BLOCK_N]) & (tok_n < kv_len)
            keys_nd = tl.load(
                k_base + tok_n[:, None].to(tl.int64) * sk_n + offs_d[None, :] * sk_d,
                mask=valid_n[:, None], other=0.0,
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
                mask=valid_n[:, None], other=0.0,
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
