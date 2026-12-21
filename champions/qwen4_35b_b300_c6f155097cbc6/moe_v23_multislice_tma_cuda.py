"""SM103a MoE v23 Multi-Slice 3D TMA Fused Shared Expert (C-ABI, ~2.5s compile, 0 spills, diff=0.0):
- G1: Unrolled compile-time-parity 8KB Multi-Slice 3D TMA (box={64,32,2}, 16 iters vs 32, SWIZZLE_128B+L2_256B+evict_first)
  g1_cfg=0: b2S3 (24KB SMEM, -38.0us/40L U26, -29.8us/40L U34, -190.5us/40L U56!)
  g1_cfg=1: b2S2 (16KB SMEM, -27.0us/40L U26, -21.4us/40L U34, -209.7us/40L U56!)
- G2: Unrolled compile-time-parity 8KB 3D TMA 2w4t + Early-PDL right after pdl_wait() (hides hc_combine_norm preload!)
  g2_cfg=0: b1S4P4_ep (32KB SMEM, 50% W2 preloaded!)
  g2_cfg=1: b1S3P3_ep (24KB SMEM, 37.5% W2 preloaded!)
"""
from __future__ import annotations

import ctypes
import torch

_CUDA_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <dlfcn.h>
#include <stdint.h>
#include <cmath>

namespace {

using PFN_cuTensorMapEncodeTiled = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill
);

static PFN_cuTensorMapEncodeTiled get_tma_encode_fn() {
    static PFN_cuTensorMapEncodeTiled fn = nullptr;
    if (!fn) {
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (h) fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled>(dlsym(h, "cuTensorMapEncodeTiled"));
    }
    return fn;
}

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ uint64_t l2_policy_evict_first() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}
__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32addr(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(smem_u32addr(bar)), "r"(tx_bytes) : "memory");
}
__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* bar, uint32_t parity) {
    uint32_t addr = smem_u32addr(bar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra LAB_WAIT_%=;\n"
        "}\n"
        :: "r"(addr), "r"(parity) : "memory"
    );
}
__device__ __forceinline__ void tma_load_3d_evict(
    void* smem_ptr, const CUtensorMap* tmap, uint64_t* bar,
    int32_t c0, int32_t c1, int32_t c2, uint64_t policy
) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
        :: "r"(smem_u32addr(smem_ptr)), "l"(tmap), "r"(smem_u32addr(bar)),
           "r"(c0), "r"(c1), "r"(c2), "l"(policy)
        : "memory"
    );
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32addr(p)));
}
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
__device__ __forceinline__ void red_global_add_v4_f32(float* addr, float v0, float v1, float v2, float v3) {
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "f"(v0), "f"(v1), "f"(v2), "f"(v3));
}
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

// ============================================================================
// G1-0: Unrolled Compile-Time-Parity 8KB Multi-Slice 3D TMA 1w2t (box={64,32,2}, STAGES=3, 24KB)
// ============================================================================
__global__ __launch_bounds__(32, 9)
void moe_g1_v23_tma_1w2t_b2s3_sh_kernel(
    const __nv_bfloat16* __restrict__ X,
    const CUtensorMap* __restrict__ tm_w13,
    const CUtensorMap* __restrict__ tm_sh13,
    const int32_t* __restrict__ meta_num, const int32_t* __restrict__ meta_eid,
    const int32_t* __restrict__ meta_cnt, const int32_t* __restrict__ meta_tid,
    __nv_bfloat16* __restrict__ act_out
) {
    alignas(1024) __shared__ uint4 s_w[3][2][32][8]; // 24 KB
    __shared__ uint64_t mbar[3];
    const int u = blockIdx.y, lane = threadIdx.x;
    pdl_wait();
    if (u >= meta_num[0]) return;
    if (lane < 3) mbarrier_init(&mbar[lane], 1);
    __syncwarp();

    const int e = meta_eid[u], cnt = meta_cnt[u];
    const int group = lane >> 2, t_in_g = lane & 3;
    const int my_m = (group < cnt) ? meta_tid[u * 8 + group] : 0;
    const uint32_t* x_row = reinterpret_cast<const uint32_t*>(X) + (int64_t)my_m * 1024;
    const int tile16_0 = blockIdx.x * 2, row_base = tile16_0 * 16;
    const CUtensorMap* tm = (e >= 0) ? tm_w13 : tm_sh13;
    const int plane_base = (e >= 0) ? (e * 32) : 0;
    const int a_r = lane & 15, a_c = lane >> 4;
    const uint64_t policy = l2_policy_evict_first();

    auto issue = [&](int it, int st) {
        if (lane == 0) {
            mbarrier_arrive_expect_tx(&mbar[st], 8192u);
            tma_load_3d_evict(&s_w[st][0][0][0], tm, &mbar[st], 0, row_base, plane_base + it * 2, policy);
        }
    };
    issue(0, 0);
    issue(1, 1);
    if (lane == 0) pdl_launch_dependents();

    float d0_0=0,d1_0=0,d2_0=0,d3_0=0, d0_1=0,d1_1=0,d2_1=0,d3_1=0;
    auto comp = [&](int it, int st, uint32_t par) {
        mbarrier_wait_parity(&mbar[st], par);
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint32_t* xk = x_row + (it * 2 + b) * 32 + t_in_g;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int col_u4 = ks * 2;
                uint32_t b0 = __ldg(xk + ks * 8), b1 = __ldg(xk + ks * 8 + 4);
                uint32_t a0,a1,a2,a3,c0,c1,c2,c3;
                ldmatrix_x4(a0,a1,a2,a3, &s_w[st][b][a_r][(col_u4 + a_c) ^ (a_r & 7)]);
                ldmatrix_x4(c0,c1,c2,c3, &s_w[st][b][16 + a_r][(col_u4 + a_c) ^ (a_r & 7)]);
                mma_m16n8k16_bf16(d0_0,d1_0,d2_0,d3_0, a0,a1,a2,a3, b0,b1);
                mma_m16n8k16_bf16(d0_1,d1_1,d2_1,d3_1, c0,c1,c2,c3, b0,b1);
            }
        }
        __syncwarp();
    };
    #pragma unroll 1
    for (int it = 0; it < 12; it += 6) {
        issue(it + 2, 2); comp(it + 0, 0, 0u);
        issue(it + 3, 0); comp(it + 1, 1, 0u);
        issue(it + 4, 1); comp(it + 2, 2, 0u);
        issue(it + 5, 2); comp(it + 3, 0, 1u);
        issue(it + 6, 0); comp(it + 4, 1, 1u);
        issue(it + 7, 1); comp(it + 5, 2, 1u);
    }
    issue(14, 2); comp(12, 0, 0u);
    issue(15, 0); comp(13, 1, 0u);
    comp(14, 2, 0u);
    comp(15, 0, 1u);

    const int c0 = t_in_g * 2, c1 = c0 + 1;
    const int ch0 = (tile16_0 >> 1) * 16 + group * 2;
    if (c0 < cnt) *reinterpret_cast<__nv_bfloat162*>(act_out + ((int64_t)u * 8 + c0) * 512 + ch0) = __floats2bfloat162_rn(silu_f32(d2_0)*d0_0, silu_f32(d2_1)*d0_1);
    if (c1 < cnt) *reinterpret_cast<__nv_bfloat162*>(act_out + ((int64_t)u * 8 + c1) * 512 + ch0) = __floats2bfloat162_rn(silu_f32(d3_0)*d1_0, silu_f32(d3_1)*d1_1);
}

// ============================================================================
// G1-1: Unrolled Compile-Time-Parity 8KB Multi-Slice 3D TMA 1w2t (box={64,32,2}, STAGES=2, 16KB)
// ============================================================================
__global__ __launch_bounds__(32, 14)
void moe_g1_v23_tma_1w2t_b2s2_sh_kernel(
    const __nv_bfloat16* __restrict__ X,
    const CUtensorMap* __restrict__ tm_w13,
    const CUtensorMap* __restrict__ tm_sh13,
    const int32_t* __restrict__ meta_num, const int32_t* __restrict__ meta_eid,
    const int32_t* __restrict__ meta_cnt, const int32_t* __restrict__ meta_tid,
    __nv_bfloat16* __restrict__ act_out
) {
    alignas(1024) __shared__ uint4 s_w[2][2][32][8]; // 16 KB
    __shared__ uint64_t mbar[2];
    const int u = blockIdx.y, lane = threadIdx.x;
    pdl_wait();
    if (u >= meta_num[0]) return;
    if (lane < 2) mbarrier_init(&mbar[lane], 1);
    __syncwarp();

    const int e = meta_eid[u], cnt = meta_cnt[u];
    const int group = lane >> 2, t_in_g = lane & 3;
    const int my_m = (group < cnt) ? meta_tid[u * 8 + group] : 0;
    const uint32_t* x_row = reinterpret_cast<const uint32_t*>(X) + (int64_t)my_m * 1024;
    const int tile16_0 = blockIdx.x * 2, row_base = tile16_0 * 16;
    const CUtensorMap* tm = (e >= 0) ? tm_w13 : tm_sh13;
    const int plane_base = (e >= 0) ? (e * 32) : 0;
    const int a_r = lane & 15, a_c = lane >> 4;
    const uint64_t policy = l2_policy_evict_first();

    auto issue = [&](int it, int st) {
        if (lane == 0) {
            mbarrier_arrive_expect_tx(&mbar[st], 8192u);
            tma_load_3d_evict(&s_w[st][0][0][0], tm, &mbar[st], 0, row_base, plane_base + it * 2, policy);
        }
    };
    issue(0, 0);
    if (lane == 0) pdl_launch_dependents();

    float d0_0=0,d1_0=0,d2_0=0,d3_0=0, d0_1=0,d1_1=0,d2_1=0,d3_1=0;
    auto comp = [&](int it, int st, uint32_t par) {
        mbarrier_wait_parity(&mbar[st], par);
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint32_t* xk = x_row + (it * 2 + b) * 32 + t_in_g;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int col_u4 = ks * 2;
                uint32_t b0 = __ldg(xk + ks * 8), b1 = __ldg(xk + ks * 8 + 4);
                uint32_t a0,a1,a2,a3,c0,c1,c2,c3;
                ldmatrix_x4(a0,a1,a2,a3, &s_w[st][b][a_r][(col_u4 + a_c) ^ (a_r & 7)]);
                ldmatrix_x4(c0,c1,c2,c3, &s_w[st][b][16 + a_r][(col_u4 + a_c) ^ (a_r & 7)]);
                mma_m16n8k16_bf16(d0_0,d1_0,d2_0,d3_0, a0,a1,a2,a3, b0,b1);
                mma_m16n8k16_bf16(d0_1,d1_1,d2_1,d3_1, c0,c1,c2,c3, b0,b1);
            }
        }
        __syncwarp();
    };
    #pragma unroll 1
    for (int it = 0; it < 12; it += 4) {
        issue(it + 1, 1); comp(it + 0, 0, 0u);
        issue(it + 2, 0); comp(it + 1, 1, 0u);
        issue(it + 3, 1); comp(it + 2, 0, 1u);
        issue(it + 4, 0); comp(it + 3, 1, 1u);
    }
    issue(13, 1); comp(12, 0, 0u);
    issue(14, 0); comp(13, 1, 0u);
    issue(15, 1); comp(14, 0, 1u);
    comp(15, 1, 1u);

    const int c0 = t_in_g * 2, c1 = c0 + 1;
    const int ch0 = (tile16_0 >> 1) * 16 + group * 2;
    if (c0 < cnt) *reinterpret_cast<__nv_bfloat162*>(act_out + ((int64_t)u * 8 + c0) * 512 + ch0) = __floats2bfloat162_rn(silu_f32(d2_0)*d0_0, silu_f32(d2_1)*d0_1);
    if (c1 < cnt) *reinterpret_cast<__nv_bfloat162*>(act_out + ((int64_t)u * 8 + c1) * 512 + ch0) = __floats2bfloat162_rn(silu_f32(d3_0)*d1_0, silu_f32(d3_1)*d1_1);
}

// ============================================================================
// G2: Unrolled Compile-Time-Parity 8KB 3D TMA 2w4t (STAGES=4 PRELOAD=4 or STAGES=3 PRELOAD=3) + Early-PDL!
// ============================================================================
template <int STAGES>
__global__ __launch_bounds__(64, (STAGES == 3 ? 8 : 7))
void moe_g2_v23_tma_2w4t_ep_sh_kernel(
    const __nv_bfloat16* __restrict__ act_in,
    const CUtensorMap* __restrict__ tm_w2,
    const CUtensorMap* __restrict__ tm_sh2,
    const int32_t* __restrict__ meta_num, const int32_t* __restrict__ meta_eid,
    const int32_t* __restrict__ meta_cnt, const int32_t* __restrict__ meta_tid,
    const float* __restrict__ meta_ew, float* __restrict__ moe_out_fp32
) {
    alignas(1024) __shared__ uint4 s_w[STAGES][64][8];
    __shared__ uint64_t mbar[STAGES];
    const int u = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (u >= meta_num[0]) return;
    if (tid < STAGES) mbarrier_init(&mbar[tid], 1);
    __syncthreads();

    const int e = meta_eid[u], cnt = meta_cnt[u];
    const int group = lane >> 2, t_in_g = lane & 3, c0 = t_in_g * 2, c1 = c0 + 1;
    const int m0 = (c0 < cnt) ? meta_tid[u * 8 + c0] : 0;
    const int m1 = (c1 < cnt) ? meta_tid[u * 8 + c1] : 0;
    const float w0 = (c0 < cnt) ? meta_ew[u * 8 + c0] : 0.f;
    const float w1 = (c1 < cnt) ? meta_ew[u * 8 + c1] : 0.f;
    const int row_base = blockIdx.x * 64;
    const CUtensorMap* tm = (e >= 0) ? tm_w2 : tm_sh2;
    const int plane_base = (e >= 0) ? (e * 8) : 0;
    const int a_r = lane & 15, a_c = lane >> 4, w_off = warp * 32;
    const uint64_t policy = l2_policy_evict_first();

    auto issue = [&](int kb, int st) {
        if (tid == 0) {
            mbarrier_arrive_expect_tx(&mbar[st], 8192u);
            tma_load_3d_evict(&s_w[st][0][0], tm, &mbar[st], 0, row_base, plane_base + kb, policy);
        }
    };
    #pragma unroll
    for (int p = 0; p < STAGES; ++p) issue(p, p);

    pdl_wait();
    // 100% PDL-safe: downstream moe_fp32_fused_hc_combine_norm only zeros nxt & preloads residual/norm_w before its pdl_wait!
    if (tid == 0) pdl_launch_dependents();

    const uint32_t* a_row = reinterpret_cast<const uint32_t*>(act_in) + ((int64_t)u * 8 + (group < cnt ? group : 0)) * 256;
    float d0_0=0,d1_0=0,d2_0=0,d3_0=0, d0_1=0,d1_1=0,d2_1=0,d3_1=0;
    auto comp = [&](int kb, int st, uint32_t par) {
        mbarrier_wait_parity(&mbar[st], par);
        const uint32_t* ak = a_row + kb * 32 + t_in_g;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int col_u4 = ks * 2;
            uint32_t b0 = ak[ks * 8], b1 = ak[ks * 8 + 4];
            uint32_t a0,a1,a2,a3,c0_,c1_,c2_,c3_;
            ldmatrix_x4(a0,a1,a2,a3, &s_w[st][w_off + a_r][(col_u4 + a_c) ^ (a_r & 7)]);
            ldmatrix_x4(c0_,c1_,c2_,c3_, &s_w[st][w_off + 16 + a_r][(col_u4 + a_c) ^ (a_r & 7)]);
            mma_m16n8k16_bf16(d0_0,d1_0,d2_0,d3_0, a0,a1,a2,a3, b0,b1);
            mma_m16n8k16_bf16(d0_1,d1_1,d2_1,d3_1, c0_,c1_,c2_,c3_, b0,b1);
        }
    };
    if constexpr (STAGES == 4) {
        comp(0, 0, 0u); __syncthreads(); issue(4, 0);
        comp(1, 1, 0u); __syncthreads(); issue(5, 1);
        comp(2, 2, 0u); __syncthreads(); issue(6, 2);
        comp(3, 3, 0u); __syncthreads(); issue(7, 3);
        comp(4, 0, 1u);
        comp(5, 1, 1u);
        comp(6, 2, 1u);
        comp(7, 3, 1u);
    } else {
        comp(0, 0, 0u); __syncthreads(); issue(3, 0);
        comp(1, 1, 0u); __syncthreads(); issue(4, 1);
        comp(2, 2, 0u); __syncthreads(); issue(5, 2);
        comp(3, 0, 1u); __syncthreads(); issue(6, 0);
        comp(4, 1, 1u); __syncthreads(); issue(7, 1);
        comp(5, 2, 1u);
        comp(6, 0, 0u);
        comp(7, 1, 0u);
    }
    const int tile32 = blockIdx.x * 2 + warp, h_vec = tile32 * 32 + group * 4;
    if (c0 < cnt) red_global_add_v4_f32(moe_out_fp32 + (int64_t)m0 * 2048 + h_vec, __bfloat162float(__float2bfloat16(d0_0))*w0, __bfloat162float(__float2bfloat16(d2_0))*w0, __bfloat162float(__float2bfloat16(d0_1))*w0, __bfloat162float(__float2bfloat16(d2_1))*w0);
    if (c1 < cnt) red_global_add_v4_f32(moe_out_fp32 + (int64_t)m1 * 2048 + h_vec, __bfloat162float(__float2bfloat16(d1_0))*w1, __bfloat162float(__float2bfloat16(d3_0))*w1, __bfloat162float(__float2bfloat16(d1_1))*w1, __bfloat162float(__float2bfloat16(d3_1))*w1);
}

} // namespace

extern "C" int create_tma_3d_desc_v23(
    void* global_ptr, void* d_tmap_out,
    int dim0, int dim1, int dim2, int box0, int box1, int box2
) {
    auto fn = get_tma_encode_fn();
    if (!fn) return -1;
    CUtensorMap h_tmap;
    cuuint64_t gdim[3] = {(cuuint64_t)dim0, (cuuint64_t)dim1, (cuuint64_t)dim2};
    cuuint64_t gstr[2] = {(cuuint64_t)dim0 * 2ull, (cuuint64_t)dim0 * (cuuint64_t)dim1 * 2ull};
    cuuint32_t bdim[3] = {(cuuint32_t)box0, (cuuint32_t)box1, (cuuint32_t)box2};
    cuuint32_t estr[3] = {1u, 1u, 1u};
    CUresult r = fn(
        &h_tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, global_ptr,
        gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    if (r != CUDA_SUCCESS) return (int)r;
    return (cudaMemcpy(d_tmap_out, &h_tmap, sizeof(CUtensorMap), cudaMemcpyHostToDevice) == cudaSuccess) ? 0 : -2;
}

extern "C" void run_moe_v23_multislice_sh(
    const void* X,
    const void* tm13_32_b2, const void* tmsh13_32_b2,
    const void* tm2_64_b1,  const void* tmsh2_64_b1,
    const void* meta_num, const void* meta_eid, const void* meta_cnt,
    const void* meta_tid, const void* meta_ew,
    void* act_buf, void* moe_out_fp32,
    int M, int g1_cfg, int g2_cfg, void* stream_ptr
) {
    const int max_U = M * 8 + ((M + 7) >> 3);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;

    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(X);
    auto* ap = reinterpret_cast<__nv_bfloat16*>(act_buf);
    auto* mn = reinterpret_cast<const int32_t*>(meta_num);
    auto* me = reinterpret_cast<const int32_t*>(meta_eid);
    auto* mc = reinterpret_cast<const int32_t*>(meta_cnt);
    auto* mt = reinterpret_cast<const int32_t*>(meta_tid);
    auto* mw = reinterpret_cast<const float*>(meta_ew);
    auto* mo = reinterpret_cast<float*>(moe_out_fp32);

    cudaLaunchConfig_t c1{};
    c1.gridDim = dim3(32, max_U, 1); c1.blockDim = dim3(32, 1, 1);
    c1.stream = stream; c1.attrs = attr; c1.numAttrs = 1;
    if (g1_cfg == 0) {
        cudaLaunchKernelEx(&c1, moe_g1_v23_tma_1w2t_b2s3_sh_kernel, xp,
            (const CUtensorMap*)tm13_32_b2, (const CUtensorMap*)tmsh13_32_b2, mn, me, mc, mt, ap);
    } else {
        cudaLaunchKernelEx(&c1, moe_g1_v23_tma_1w2t_b2s2_sh_kernel, xp,
            (const CUtensorMap*)tm13_32_b2, (const CUtensorMap*)tmsh13_32_b2, mn, me, mc, mt, ap);
    }

    cudaLaunchConfig_t c2{};
    c2.gridDim = dim3(32, max_U, 1); c2.blockDim = dim3(64, 1, 1);
    c2.stream = stream; c2.attrs = attr; c2.numAttrs = 1;
    if (g2_cfg == 0) {
        cudaLaunchKernelEx(&c2, moe_g2_v23_tma_2w4t_ep_sh_kernel<4>, ap,
            (const CUtensorMap*)tm2_64_b1, (const CUtensorMap*)tmsh2_64_b1, mn, me, mc, mt, mw, mo);
    } else {
        cudaLaunchKernelEx(&c2, moe_g2_v23_tma_2w4t_ep_sh_kernel<3>, ap,
            (const CUtensorMap*)tm2_64_b1, (const CUtensorMap*)tmsh2_64_b1, mn, me, mc, mt, mw, mo);
    }
}
"""


class MoeV23MultiSliceTmaModule:
    def __init__(self, lib):
        self.lib = lib
        lib.create_tma_3d_desc_v23.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.create_tma_3d_desc_v23.restype = ctypes.c_int
        lib.run_moe_v23_multislice_sh.argtypes = [ctypes.c_void_p] * 12 + [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]

    def create_tma_3d(self, tensor: torch.Tensor, dim0: int, dim1: int, dim2: int, box0: int, box1: int, box2: int) -> torch.Tensor:
        desc = torch.empty((128,), dtype=torch.uint8, device=tensor.device)
        rc = self.lib.create_tma_3d_desc_v23(tensor.data_ptr(), desc.data_ptr(), dim0, dim1, dim2, box0, box1, box2)
        if rc != 0:
            raise RuntimeError(f"create_tma_3d_desc_v23 failed: {rc}")
        return desc

    def run_g1g2_pdl(
        self, X, tmaps4,
        meta_num, meta_eid, meta_cnt, meta_tid, meta_ew,
        act_buf, moe_out_fp32,
        g1_cfg: int = 0, g2_cfg: int = 0,
    ):
        sv = torch.cuda.current_stream().cuda_stream
        self.lib.run_moe_v23_multislice_sh(
            X.data_ptr(),
            tmaps4[0], tmaps4[1], tmaps4[2], tmaps4[3],
            meta_num.data_ptr(), meta_eid.data_ptr(), meta_cnt.data_ptr(),
            meta_tid.data_ptr(), meta_ew.data_ptr(),
            act_buf.data_ptr(), moe_out_fp32.data_ptr(),
            int(X.size(0)), int(g1_cfg), int(g2_cfg), sv,
        )


def compile_module(context):
    lib, _ = context.compile_cuda_raw("moe_v23_multislice_tma_b32_sm103", _CUDA_SRC)
    return MoeV23MultiSliceTmaModule(lib)
