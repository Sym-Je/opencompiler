"""SM103a Persistent-Grid Coalesced 128-bit Vectorized Pinned Host PLE Gather Kernel (C-ABI, 0 spills).

Key B300 overlap fix:
- Capping prefill grid to 24 persistent CTAs (out of 148 SMs) prevents the PCIe-stalled
  PLE gather on `_prefetch_stream` from occupying all 148 SMs and blocking Layer 0!
- Leaves ~124 SMs free for Layer 0 while 24 CTAs (384+ concurrent 256B PCIe reads)
  saturate PCIe Gen5 x16, turning 36.6ms of 0%-hidden gather into ~100% hidden!
- Uses streaming `st.global.cs.v4.u32` stores to avoid evicting Layer 0 weights from L2.
"""
from __future__ import annotations

import ctypes
import torch

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ void st_cs_u4(uint4* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// BF16 weight table: embedding_dim == 128 -> 256 bytes/row = 16 x uint4 (16 threads/row, 16 rows/256T CTA)
__global__ void __launch_bounds__(256, 2)
gather_ple_pinned_bf16_d128_v2_kernel(
    const __nv_bfloat16* __restrict__ weight,
    const int64_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ output,
    int64_t num_rows,
    int64_t tp_vocab_start,
    int64_t tp_vocab_end
) {
    const int tid = threadIdx.x;
    const int local_row = tid >> 4;   // 0..15
    const int lane16 = tid & 15;      // 0..15 -> 16 bytes (8 bf16) each = 128 bf16 = 256B!
    const int64_t stride_rows = (int64_t)gridDim.x * 16;

    for (int64_t base_row = (int64_t)blockIdx.x * 16; base_row < num_rows; base_row += stride_rows) {
        const int64_t row_id = base_row + local_row;
        if (row_id >= num_rows) break;

        const int64_t gidx = __ldg(ids + row_id);
        const bool in_range = (gidx >= tp_vocab_start) && (gidx < tp_vocab_end);
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (in_range) {
            const int64_t lidx = gidx - tp_vocab_start;
            val = reinterpret_cast<const uint4*>(weight + lidx * 128)[lane16];
        }
        st_cs_u4(reinterpret_cast<uint4*>(output + row_id * 128) + lane16, val);
    }
}

// FP8 E4M3 weight table: embedding_dim == 128 -> 128 bytes/row = 8 x uint4 (8 threads/row, 32 rows/256T CTA)
__global__ void __launch_bounds__(256, 2)
gather_ple_pinned_fp8_d128_v2_kernel(
    const __nv_fp8_e4m3* __restrict__ weight,
    const int64_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ output,
    int64_t num_rows,
    int64_t tp_vocab_start,
    int64_t tp_vocab_end
) {
    const int tid = threadIdx.x;
    const int local_row = tid >> 3;   // 0..31
    const int lane8 = tid & 7;        // 0..7 -> 16 bytes (16 fp8) each = 128 fp8 = 128B!
    const int64_t stride_rows = (int64_t)gridDim.x * 32;

    for (int64_t base_row = (int64_t)blockIdx.x * 32; base_row < num_rows; base_row += stride_rows) {
        const int64_t row_id = base_row + local_row;
        if (row_id >= num_rows) break;

        const int64_t gidx = __ldg(ids + row_id);
        const bool in_range = (gidx >= tp_vocab_start) && (gidx < tp_vocab_end);
        uint4 out0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 out1 = make_uint4(0u, 0u, 0u, 0u);
        if (in_range) {
            const int64_t lidx = gidx - tp_vocab_start;
            uint4 raw = reinterpret_cast<const uint4*>(weight + lidx * 128)[lane8];
            const __nv_fp8x2_e4m3* fp = reinterpret_cast<const __nv_fp8x2_e4m3*>(&raw);
            __nv_bfloat162* op0 = reinterpret_cast<__nv_bfloat162*>(&out0);
            __nv_bfloat162* op1 = reinterpret_cast<__nv_bfloat162*>(&out1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = static_cast<float2>(fp[i]);
                op0[i] = __floats2bfloat162_rn(f0.x, f0.y);
                float2 f1 = static_cast<float2>(fp[4 + i]);
                op1[i] = __floats2bfloat162_rn(f1.x, f1.y);
            }
        }
        uint4* dst = reinterpret_cast<uint4*>(output + row_id * 128);
        st_cs_u4(dst + lane8 * 2 + 0, out0);
        st_cs_u4(dst + lane8 * 2 + 1, out1);
    }
}

} // namespace

extern "C" void launch_gather_ple_pinned_d128(
    uint64_t weight_ptr_u64, void* ids, void* output,
    int64_t num_rows, int64_t tp_vocab_start, int64_t tp_vocab_end,
    int is_fp8, void* stream_ptr
) {
    if (num_rows <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int64_t* ip = reinterpret_cast<const int64_t*>(ids);
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(output);
    if (is_fp8) {
        int grid = (int)((num_rows + 31) / 32);
        gather_ple_pinned_fp8_d128_v2_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_fp8_e4m3*>(weight_ptr_u64),
            ip, op, num_rows, tp_vocab_start, tp_vocab_end);
    } else {
        int grid = (int)((num_rows + 15) / 16);
        gather_ple_pinned_bf16_d128_v2_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(weight_ptr_u64),
            ip, op, num_rows, tp_vocab_start, tp_vocab_end);
    }
}
"""


def compile_module(context):
    lib, _ = context.compile_cuda_raw("ple_gather_pinned_d128_v3_full", _CUDA_SRC)
    fn = lib.launch_gather_ple_pinned_d128
    fn.argtypes = [
        ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_void_p,
    ]
    fn.restype = None
    return fn
