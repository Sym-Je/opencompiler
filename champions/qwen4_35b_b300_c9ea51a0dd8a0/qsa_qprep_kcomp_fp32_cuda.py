"""SM103a QSA Indexer Q-Prep + K-Compress accepting FP32 qk directly from fused hc_mix_up_v9_idxqk!
100% bit-exact with BF16 index_qk_proj + qsa_index_qprep_kcomp_pdl via in-register __float2bfloat16.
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

__device__ __forceinline__ void gdc_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void gdc_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float block_reduce_sum_128(float val, float* s_warp) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, off);
    }
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) s_warp[wid] = val;
    __syncthreads();
    return s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
}

template <bool IS_NEOX>
__global__ __launch_bounds__(128, 8)
void qsa_index_qprep_kcomp_fp32_pdl_kernel(
    const float* __restrict__ qk_f32,                 // [B, 640] (4*128 Q + 128 K)
    const int64_t* __restrict__ pos_i64,
    const int32_t* __restrict__ pos_i32,
    bool pos_is_i64,
    int n_axes,
    int64_t pos_stride_axis,
    int64_t pos_stride_tok,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ axis_map,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const int64_t* __restrict__ cache_loc_i64,
    const int32_t* __restrict__ cache_loc_i32,
    bool loc_is_i64,
    const int32_t* __restrict__ group_locs_i32,
    const int64_t* __restrict__ group_locs_i64,
    bool gloc_is_i64,
    const int32_t* __restrict__ write_locs_i32,
    const int64_t* __restrict__ write_locs_i64,
    bool wloc_is_i64,
    __nv_bfloat16* __restrict__ key_state_buf,
    int64_t* __restrict__ rope_pos_buf,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ comp_k_buf,
    int64_t qk_stride_b,
    int64_t ks_stride,
    int64_t ck_stride,
    int q_heads_padded,
    int rotary_dim,
    float q_eps,
    float k_eps
) {
    const int kind = blockIdx.x; // 0..3 = Q heads, 4 = K store + compress
    const int b    = blockIdx.y;
    const int d    = threadIdx.x; // 0..127
    const int half = rotary_dim >> 1;

    __shared__ float s_warp[4];
    __shared__ float s_x[128];
    __shared__ int64_t s_pos[3];

    const float w_val = 1.0f + __bfloat162float(__ldg((kind < 4 ? q_weight : k_weight) + d));
    const int64_t my_loc = loc_is_i64 ? __ldg(cache_loc_i64 + b) : (int64_t)__ldg(cache_loc_i32 + b);

    auto load_tok_pos = [&](int ax) -> int64_t {
        int a = (ax < n_axes) ? ax : 0;
        int64_t off = (int64_t)a * pos_stride_axis + (int64_t)b * pos_stride_tok;
        return pos_is_i64 ? __ldg(pos_i64 + off) : (int64_t)__ldg(pos_i32 + off);
    };

    if (d < 3) {
        s_pos[d] = load_tok_pos(d);
    }

    gdc_wait();

    if (kind < 4) {
        // Match BF16 index_qk_proj rounding!
        float x = __bfloat162float(__float2bfloat16(__ldg(qk_f32 + (int64_t)b * qk_stride_b + kind * 128 + d)));
        float sum_sq = block_reduce_sum_128(x * x, s_warp);
        float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + q_eps);
        float xn = __bfloat162float(__float2bfloat16(x * inv_rms * w_val));
        s_x[d] = xn;
        __syncthreads();

        float y = xn;
        if (d < rotary_dim) {
            if constexpr (IS_NEOX) {
                int pair_i = (d < half) ? d : (d - half);
                int ax = __ldg(axis_map + pair_i);
                int64_t p = s_pos[ax];
                const float* cs = cos_sin_cache + p * rotary_dim;
                float c = __ldg(cs + pair_i);
                float s = __ldg(cs + half + pair_i);
                if (d < half) {
                    float x1 = s_x[d + half];
                    y = xn * c - x1 * s;
                } else {
                    float x0 = s_x[d - half];
                    y = xn * c + x0 * s;
                }
            } else {
                int pair_i = d >> 1;
                int ax = __ldg(axis_map + pair_i);
                int64_t p = s_pos[ax];
                const float* cs = cos_sin_cache + p * rotary_dim;
                float c = __ldg(cs + pair_i);
                float s = __ldg(cs + half + pair_i);
                if ((d & 1) == 0) {
                    float x1 = s_x[d + 1];
                    y = xn * c - x1 * s;
                } else {
                    float x0 = s_x[d - 1];
                    y = xn * c + x0 * s;
                }
            }
        }
        q_out[((int64_t)b * q_heads_padded + kind) * 128 + d] = __float2bfloat16(y);
        if (q_heads_padded == 8) {
            q_out[((int64_t)b * q_heads_padded + kind + 4) * 128 + d] = __float2bfloat16(0.0f);
        }
    } else {
        __nv_bfloat16 tk_bf16 = __float2bfloat16(__ldg(qk_f32 + (int64_t)b * qk_stride_b + 512 + d));
        key_state_buf[my_loc * ks_stride + d] = tk_bf16;
        if (d < 3) {
            rope_pos_buf[my_loc * 3 + d] = s_pos[d];
        }

        int64_t g0 = gloc_is_i64 ? __ldg(group_locs_i64 + (int64_t)b * 4 + 0) : (int64_t)__ldg(group_locs_i32 + (int64_t)b * 4 + 0);
        int64_t g1 = gloc_is_i64 ? __ldg(group_locs_i64 + (int64_t)b * 4 + 1) : (int64_t)__ldg(group_locs_i32 + (int64_t)b * 4 + 1);
        int64_t g2 = gloc_is_i64 ? __ldg(group_locs_i64 + (int64_t)b * 4 + 2) : (int64_t)__ldg(group_locs_i32 + (int64_t)b * 4 + 2);
        int64_t g3 = gloc_is_i64 ? __ldg(group_locs_i64 + (int64_t)b * 4 + 3) : (int64_t)__ldg(group_locs_i32 + (int64_t)b * 4 + 3);
        int64_t wloc = wloc_is_i64 ? __ldg(write_locs_i64 + b) : (int64_t)__ldg(write_locs_i32 + b);

        float k0 = __bfloat162float((g0 == my_loc) ? tk_bf16 : __ldg(key_state_buf + g0 * ks_stride + d));
        float k1 = __bfloat162float((g1 == my_loc) ? tk_bf16 : __ldg(key_state_buf + g1 * ks_stride + d));
        float k2 = __bfloat162float((g2 == my_loc) ? tk_bf16 : __ldg(key_state_buf + g2 * ks_stride + d));
        float k3 = __bfloat162float((g3 == my_loc) ? tk_bf16 : __ldg(key_state_buf + g3 * ks_stride + d));
        if (d < 3 && g0 != my_loc) {
            s_pos[d] = __ldg(rope_pos_buf + g0 * 3 + d);
        }
        float km = __bfloat162float(__float2bfloat16((k0 + k1 + k2 + k3) * 0.25f));
        float sum_sq = block_reduce_sum_128(km * km, s_warp);
        float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + k_eps);
        float kn = __bfloat162float(__float2bfloat16(km * inv_rms * w_val));
        s_x[d] = kn;
        __syncthreads();

        float y = kn;
        if (d < rotary_dim) {
            if constexpr (IS_NEOX) {
                int pair_i = (d < half) ? d : (d - half);
                int ax = __ldg(axis_map + pair_i);
                int64_t p = s_pos[ax];
                const float* cs = cos_sin_cache + p * rotary_dim;
                float c = __ldg(cs + pair_i);
                float s = __ldg(cs + half + pair_i);
                if (d < half) {
                    float x1 = s_x[d + half];
                    y = kn * c - x1 * s;
                } else {
                    float x0 = s_x[d - half];
                    y = kn * c + x0 * s;
                }
            } else {
                int pair_i = d >> 1;
                int ax = __ldg(axis_map + pair_i);
                int64_t p = s_pos[ax];
                const float* cs = cos_sin_cache + p * rotary_dim;
                float c = __ldg(cs + pair_i);
                float s = __ldg(cs + half + pair_i);
                if ((d & 1) == 0) {
                    float x1 = s_x[d + 1];
                    y = kn * c - x1 * s;
                } else {
                    float x0 = s_x[d - 1];
                    y = kn * c + x0 * s;
                }
            }
        }
        comp_k_buf[wloc * ck_stride + d] = __float2bfloat16(y);
    }

    gdc_launch_dependents();
}

} // namespace

void qsa_index_qprep_kcomp_fp32_pdl(
    torch::Tensor qk_f32,
    torch::Tensor positions,
    torch::Tensor cos_sin_cache,
    torch::Tensor axis_map,
    torch::Tensor q_weight,
    torch::Tensor k_weight,
    torch::Tensor cache_loc,
    torch::Tensor group_locs,
    torch::Tensor write_locs,
    torch::Tensor key_state_buf,
    torch::Tensor rope_pos_buf,
    torch::Tensor q_out,
    torch::Tensor comp_k_buf,
    int rotary_dim,
    double q_eps,
    double k_eps,
    bool is_neox_style
) {
    const int B = (int)qk_f32.size(0);
    const int q_heads_padded = (int)q_out.size(1);
    const bool pos_is_i64 = (positions.scalar_type() == torch::kInt64);
    const int n_axes = (positions.dim() == 2) ? (int)positions.size(0) : 1;
    const int64_t pos_stride_axis = (positions.dim() == 2) ? (int64_t)positions.stride(0) : 0;
    const int64_t pos_stride_tok  = (positions.dim() == 2) ? (int64_t)positions.stride(1) : (int64_t)positions.stride(0);

    const bool loc_is_i64  = (cache_loc.scalar_type() == torch::kInt64);
    const bool gloc_is_i64 = (group_locs.scalar_type() == torch::kInt64);
    const bool wloc_is_i64 = (write_locs.scalar_type() == torch::kInt64);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(5, B, 1);
    cfg.blockDim = dim3(128, 1, 1);
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;

    auto launch = [&](auto kernel) {
        cudaLaunchKernelEx(&cfg, kernel,
            qk_f32.data_ptr<float>(),
            pos_is_i64 ? positions.data_ptr<int64_t>() : nullptr,
            !pos_is_i64 ? positions.data_ptr<int32_t>() : nullptr,
            pos_is_i64, n_axes, pos_stride_axis, pos_stride_tok,
            cos_sin_cache.data_ptr<float>(),
            axis_map.data_ptr<int32_t>(),
            reinterpret_cast<const __nv_bfloat16*>(q_weight.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k_weight.data_ptr()),
            loc_is_i64 ? cache_loc.data_ptr<int64_t>() : nullptr,
            !loc_is_i64 ? cache_loc.data_ptr<int32_t>() : nullptr,
            loc_is_i64,
            !gloc_is_i64 ? group_locs.data_ptr<int32_t>() : nullptr,
            gloc_is_i64 ? group_locs.data_ptr<int64_t>() : nullptr,
            gloc_is_i64,
            !wloc_is_i64 ? write_locs.data_ptr<int32_t>() : nullptr,
            wloc_is_i64 ? write_locs.data_ptr<int64_t>() : nullptr,
            wloc_is_i64,
            reinterpret_cast<__nv_bfloat16*>(key_state_buf.data_ptr()),
            rope_pos_buf.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(comp_k_buf.data_ptr()),
            (int64_t)qk_f32.stride(0), (int64_t)key_state_buf.stride(0), (int64_t)comp_k_buf.stride(0),
            q_heads_padded, rotary_dim, (float)q_eps, (float)k_eps
        );
    };
    if (is_neox_style) {
        launch(qsa_index_qprep_kcomp_fp32_pdl_kernel<true>);
    } else {
        launch(qsa_index_qprep_kcomp_fp32_pdl_kernel<false>);
    }
}
"""

_CPP_DECL = r"""
void qsa_index_qprep_kcomp_fp32_pdl(
    torch::Tensor qk_f32,
    torch::Tensor positions,
    torch::Tensor cos_sin_cache,
    torch::Tensor axis_map,
    torch::Tensor q_weight,
    torch::Tensor k_weight,
    torch::Tensor cache_loc,
    torch::Tensor group_locs,
    torch::Tensor write_locs,
    torch::Tensor key_state_buf,
    torch::Tensor rope_pos_buf,
    torch::Tensor q_out,
    torch::Tensor comp_k_buf,
    int rotary_dim,
    double q_eps,
    double k_eps,
    bool is_neox_style
);
"""


def compile_module(context):
    mod, _ = context.compile_cuda(
        "qsa_index_qprep_kcomp_fp32_pdl_v1",
        _CUDA_SRC,
        cpp_decl=_CPP_DECL,
        functions=["qsa_index_qprep_kcomp_fp32_pdl"],
    )
    return mod
