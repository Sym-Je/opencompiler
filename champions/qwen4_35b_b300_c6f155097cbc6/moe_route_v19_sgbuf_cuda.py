"""SM103a Fast 2.48us Route+Dedup from FP32 router logits + pre-computed FP32 sg_buf (32B read vs 32KB X!)
Emits u=0 as shared expert (eid=-1, cnt=M, tid=0..M-1, ew=sigmoid(sg_fp32[m])) and u=1..U as routed experts!
"""
from __future__ import annotations

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace {

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ uint32_t redux_max_u32(uint32_t val) {
    uint32_t res;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(res) : "r"(val));
    return res;
}
__device__ __forceinline__ uint32_t bf16_to_key(uint16_t raw, uint32_t exp_id) {
    if ((raw & 0x7FFFu) > 0x7F80u) return 0u;
    uint32_t ord = (raw & 0x8000u) ? (uint32_t)(~raw & 0xFFFFu) : (uint32_t)(raw ^ 0x8000u);
    return (ord << 8) | (255u - exp_id);
}
__device__ __forceinline__ uint32_t f32_as_bf16_key(float f, uint32_t exp_id) {
    __nv_bfloat16 b = __float2bfloat16(f);
    uint16_t raw = *reinterpret_cast<const uint16_t*>(&b);
    return bf16_to_key(raw, exp_id);
}
__device__ __forceinline__ float key_to_f32(uint32_t key) {
    uint32_t ord = key >> 8;
    uint16_t raw = (ord & 0x8000u) ? (uint16_t)(ord ^ 0x8000u) : (uint16_t)(~ord & 0xFFFFu);
    __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&raw);
    return __bfloat162float(b);
}

__global__ __launch_bounds__(256, 4)
void moe_route_dedup_v19_sgbuf_pdl_kernel(
    const float* __restrict__ logits_fp32, // [M, 256]
    const float* __restrict__ sg_fp32,     // [8] (only 32 bytes!)
    int32_t* __restrict__ meta_num_active,
    int32_t* __restrict__ meta_exp_id,
    int32_t* __restrict__ meta_tok_cnt,
    int32_t* __restrict__ meta_tok_id,
    float* __restrict__ meta_exp_weight,
    float routed_scaling_factor,
    int M
) {
    __shared__ float    s_exp_w[256 * 8];
    __shared__ uint8_t  s_exp_tok[256 * 8];
    __shared__ uint32_t s_exp_cnt[256];
    __shared__ uint32_t s_warp_cnt[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    s_exp_cnt[tid] = 0u;
    pdl_wait();
    __syncthreads();

    if (warp < M) {
        if (lane == 0) {
            float sg = sg_fp32[warp];
            meta_tok_id[warp] = warp;
            meta_exp_weight[warp] = 1.0f / (1.0f + expf(-sg));
        }

        const float4* row_f4 = reinterpret_cast<const float4*>(logits_fp32 + (int64_t)warp * 256);
        float4 v0 = row_f4[lane * 2 + 0];
        float4 v1 = row_f4[lane * 2 + 1];

        uint32_t e0 = lane * 8u;
        uint32_t k0 = f32_as_bf16_key(v0.x, e0 + 0u);
        uint32_t k1 = f32_as_bf16_key(v0.y, e0 + 1u);
        uint32_t k2 = f32_as_bf16_key(v0.z, e0 + 2u);
        uint32_t k3 = f32_as_bf16_key(v0.w, e0 + 3u);
        uint32_t k4 = f32_as_bf16_key(v1.x, e0 + 4u);
        uint32_t k5 = f32_as_bf16_key(v1.y, e0 + 5u);
        uint32_t k6 = f32_as_bf16_key(v1.z, e0 + 6u);
        uint32_t k7 = f32_as_bf16_key(v1.w, e0 + 7u);

        uint32_t top_k[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t m01 = max(k0, k1);
            uint32_t m23 = max(k2, k3);
            uint32_t m45 = max(k4, k5);
            uint32_t m67 = max(k6, k7);
            uint32_t lmax = max(max(m01, m23), max(m45, m67));
            uint32_t gmax = redux_max_u32(lmax);
            top_k[i] = gmax;
            if (k0 == gmax) k0 = 0u;
            if (k1 == gmax) k1 = 0u;
            if (k2 == gmax) k2 = 0u;
            if (k3 == gmax) k3 = 0u;
            if (k4 == gmax) k4 = 0u;
            if (k5 == gmax) k5 = 0u;
            if (k6 == gmax) k6 = 0u;
            if (k7 == gmax) k7 = 0u;
        }

        if (lane < 8) {
            float mv = key_to_f32(top_k[0]);
            uint32_t my_k = top_k[lane];
            float my_v = key_to_f32(my_k);
            float ex = __expf(my_v - mv);
            float sum = ex;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0x000000ff, sum, off);
            int e = 255 - (int)(my_k & 0xFFu);
            if (my_k == 0u) e = lane;
            uint32_t slot = atomicAdd(&s_exp_cnt[e], 1u);
            if (slot < 8u) {
                s_exp_tok[e * 8 + slot] = static_cast<uint8_t>(warp);
                s_exp_w[e * 8 + slot]   = (ex / sum) * routed_scaling_factor;
            }
        }
    }
    __syncthreads();

    uint32_t cnt = s_exp_cnt[tid];
    if (cnt > 8u) cnt = 8u;
    const uint32_t mask = __ballot_sync(0xffffffff, cnt > 0u);
    if (lane == 0) s_warp_cnt[warp] = __popc(mask);
    __syncthreads();

    int warp_off = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (w < warp) warp_off += (int)s_warp_cnt[w];
    const int lane_off = __popc(mask & ((1u << lane) - 1u));
    if (cnt > 0u) {
        int u = 1 + warp_off + lane_off;
        meta_exp_id[u]  = tid;
        meta_tok_cnt[u] = (int)cnt;
        for (uint32_t c = 0; c < cnt; ++c) {
            meta_tok_id[u * 8 + c]     = (int)s_exp_tok[tid * 8 + c];
            meta_exp_weight[u * 8 + c] = s_exp_w[tid * 8 + c];
        }
    }
    if (tid == 0) {
        int total_u = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total_u += (int)s_warp_cnt[w];
        meta_exp_id[0] = -1;
        meta_tok_cnt[0] = M;
        meta_num_active[0] = 1 + total_u;
    }
    __syncthreads();
    pdl_launch_dependents();
}

} // namespace

void moe_route_dedup_v19_sgbuf_pdl(
    torch::Tensor logits_fp32,
    torch::Tensor sg_fp32,
    torch::Tensor meta_num_active,
    torch::Tensor meta_exp_id,
    torch::Tensor meta_tok_cnt,
    torch::Tensor meta_tok_id,
    torch::Tensor meta_exp_weight,
    double routed_scaling_factor
) {
    const int M = (int)logits_fp32.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(1, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(
        &cfg, moe_route_dedup_v19_sgbuf_pdl_kernel,
        logits_fp32.data_ptr<float>(),
        sg_fp32.data_ptr<float>(),
        meta_num_active.data_ptr<int32_t>(),
        meta_exp_id.data_ptr<int32_t>(),
        meta_tok_cnt.data_ptr<int32_t>(),
        meta_tok_id.data_ptr<int32_t>(),
        meta_exp_weight.data_ptr<float>(),
        (float)routed_scaling_factor, M
    );
}
"""

_CPP_DECL = r"""
void moe_route_dedup_v19_sgbuf_pdl(
    torch::Tensor logits_fp32,
    torch::Tensor sg_fp32,
    torch::Tensor meta_num_active,
    torch::Tensor meta_exp_id,
    torch::Tensor meta_tok_cnt,
    torch::Tensor meta_tok_id,
    torch::Tensor meta_exp_weight,
    double routed_scaling_factor
);
"""


def compile_module(context):
    mod, _ = context.compile_cuda(
        "moe_route_v19_sgbuf_pdl",
        _CUDA_SRC,
        cpp_decl=_CPP_DECL,
        functions=["moe_route_dedup_v19_sgbuf_pdl"],
    )
    return mod
