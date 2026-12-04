// Experimental true-W4A4: int4 activations with per-256-K-group MSE scales.
// HIP/gfx11 only; the generated CUDA/MUSA translation units stay empty.
#if defined(SD_CUDA_VENDOR_HIP)
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>

#include "core/ggml_extensions.h"
#include "int8_common.h"
#include "runtime.h"

namespace SD_CUDA_NAMESPACE {
    namespace sd_w4a4_i4 {

        typedef int int32x2_t __attribute__((ext_vector_type(2)));
        typedef int int32x8_t __attribute__((ext_vector_type(8)));

        template <int Width = 32>
        static __device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
            for (int offset = Width / 2; offset > 0; offset >>= 1)
                value += cuda_shuffle_xor(value, offset, Width);
            return value;
        }

        static __device__ __forceinline__ float convrot_h4(float a, float b, float c, float d, int index) {
            a = index == 3 ? -a : a;
            b = index == 2 ? -b : b;
            c = index == 1 ? -c : c;
            d = index == 0 ? -d : d;
            return __fadd_rn(__fadd_rn(__fadd_rn(a, b), c), d);
        }

        // One block per row. Warps own H256 groups; each lane holds the 8 values
        // at indices group*256 + j*32 + lane. Shared memory: float values[k]
        // followed by int8 qvals[k], plus a small spare.
        static __global__ void quantize_convrot_i4(const float* __restrict__ src,
                                                   int8_t* __restrict__ dst,
                                                   int k,
                                                   int padded,
                                                   int groups) {
            const int row  = int(blockIdx.x);
            const int tid  = int(threadIdx.x);
            const int lane = tid % 32;
            const int warp = tid / 32;
            const int nwarps = int(blockDim.x) / 32;
            constexpr int group_size = 256;

            extern __shared__ float values[];
            int8_t* qvals = reinterpret_cast<int8_t*>(values + k);
            float* scales = reinterpret_cast<float*>(dst + size_t(padded) * (k / 2));
            const float* src_row = src + size_t(row) * k;
            int8_t* dst_row      = dst + size_t(row) * (k / 2);

            // Phase 1: H256 rotation x1/16, copied from quantize_convrot.
            for (int group = warp; group < k / group_size; group += nwarps) {
                float v[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int i = group * group_size + j * 32 + lane;
                    v[j]        = src_row[i] * (1.0f / 16.0f);
                }
#pragma unroll
                for (int stride = 1; stride <= 4; stride *= 4) {
                    const int base = lane & ~(3 * stride);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float a = cuda_shuffle(v[j], base, 32);
                        const float b = cuda_shuffle(v[j], base + stride, 32);
                        const float c = cuda_shuffle(v[j], base + 2 * stride, 32);
                        const float d = cuda_shuffle(v[j], base + 3 * stride, 32);
                        v[j]          = convrot_h4(a, b, c, d, (lane / stride) % 4);
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    const float a = cuda_shuffle(v[j], lane % 16, 32);
                    const float b = cuda_shuffle(v[j], lane % 16 + 16, 32);
                    const float c = cuda_shuffle(v[j + 1], lane % 16, 32);
                    const float d = cuda_shuffle(v[j + 1], lane % 16 + 16, 32);
                    v[j]          = convrot_h4(a, b, c, d, lane / 16);
                    v[j + 1]      = convrot_h4(a, b, c, d, 2 + lane / 16);
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float a = v[j], b = v[j + 2], c = v[j + 4], d = v[j + 6];
#pragma unroll
                    for (int t = 0; t < 4; ++t)
                        values[group * group_size + (j + 2 * t) * 32 + lane] = convrot_h4(a, b, c, d, t);
                }
            }
            __syncthreads();

            // Phase 2: per-group MSE-optimal scale (Lloyd iterations), then quantize.
            for (int group = warp; group < k / group_size; group += nwarps) {
                float w[8];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    w[j] = values[group * group_size + j * 32 + lane];
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    amax = fmaxf(amax, fabsf(w[j]));
                amax       = i8::warp_reduce_max<32>(amax);
                float s    = amax / 8.0f;
#pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
                    float num = 0.0f, den = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int q = __float2int_rn(w[j] * inv);
                        q     = max(-8, min(7, q));
                        num += w[j] * float(q);
                        den += float(q) * float(q);
                    }
                    num = warp_reduce_sum<32>(num);
                    den = warp_reduce_sum<32>(den);
                    s   = den > 0.0f ? num / den : amax / 8.0f;
                }
                const float inv = s > 0.0f ? 1.0f / s : 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int q = __float2int_rn(w[j] * inv);
                    q     = max(-8, min(7, q));
                    qvals[group * group_size + j * 32 + lane] = static_cast<int8_t>(q & 0xF);
                }
                if (lane == 0)
                    scales[size_t(row) * groups + group] = s;
            }
            __syncthreads();

            // Phase 3: pack two nibbles per byte (low nibble = even k).
            for (int b = tid; b < k / 2; b += int(blockDim.x))
                dst_row[b] = static_cast<int8_t>((qvals[2 * b] & 0xF) | ((qvals[2 * b + 1] & 0xF) << 4));
        }

        // Validated group GEMM: C[m,n] = sum_g (sum_{k in g} A*B) * gscale[m,g] * col_scale[n] + bias[n].
        __global__ __launch_bounds__(512) void w4a4_i4_gemm(
            const uint8_t* __restrict__ A,
            const uint8_t* __restrict__ B,
            const float* __restrict__ gscale,
            const float* __restrict__ col_scale,
            const float* __restrict__ bias,
            float* __restrict__ C,
            int M,
            int N,
            int K,
            int has_bias) {
            const int tid   = int(threadIdx.x);
            const int wave  = tid / 32, lane = tid % 32;
            const int wm    = wave / 4, wn = wave % 4;
            const int half  = lane / 16, r = lane % 16;
            const int m0    = int(blockIdx.y) * 64, n0 = int(blockIdx.x) * 64;
            const int kb    = K / 2, groups = K / 256, blocks = K / 64;

            __shared__ uint64_t A_lds[2][4][64];
            __shared__ uint64_t B_lds[2][4][64];

            auto load_block = [&](int buf, int blk) {
                if (tid < 128) {
                    const int chunk = tid / 32, idx = tid % 32;
                    const size_t off = size_t(blk * 32 + chunk * 8);
                    const uint8_t* ap0 = A + size_t(m0 + idx) * kb + off;
                    const uint8_t* ap1 = A + size_t(m0 + idx + 32) * kb + off;
                    const uint8_t* bp0 = B + size_t(n0 + idx) * kb + off;
                    const uint8_t* bp1 = B + size_t(n0 + idx + 32) * kb + off;
                    A_lds[buf][chunk][idx]      = (m0 + idx < M) ? *reinterpret_cast<const uint64_t*>(ap0) : 0;
                    A_lds[buf][chunk][idx + 32] = (m0 + idx + 32 < M) ? *reinterpret_cast<const uint64_t*>(ap1) : 0;
                    B_lds[buf][chunk][idx]      = (n0 + idx < N) ? *reinterpret_cast<const uint64_t*>(bp0) : 0;
                    B_lds[buf][chunk][idx + 32] = (n0 + idx + 32 < N) ? *reinterpret_cast<const uint64_t*>(bp1) : 0;
                }
            };

            float sum[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) sum[j] = 0.f;
            int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};

            load_block(0, 0);
            __syncthreads();
            for (int blk = 0; blk < blocks; ++blk) {
                const int cur = blk & 1;
                if (blk + 1 < blocks) load_block(cur ^ 1, blk + 1);
                const int arow = wm * 16 + r, bcol = wn * 16 + r;
#pragma unroll
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const uint64_t aw = A_lds[cur][chunk][arow], bw = B_lds[cur][chunk][bcol];
                    int32x2_t a, b;
                    a[0] = (int)(uint32_t)aw; a[1] = (int)(uint32_t)(aw >> 32);
                    b[0] = (int)(uint32_t)bw; b[1] = (int)(uint32_t)(bw >> 32);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
                }
                if ((blk & 3) == 3) {
                    const int g = blk / 4;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int m = m0 + wm * 16 + 2 * j + half;
                        const int n = n0 + wn * 16 + r;
                        if (m < M && n < N) sum[j] += (float)c[j] * gscale[size_t(m) * groups + g] * col_scale[n];
                    }
                    c = {0, 0, 0, 0, 0, 0, 0, 0};
                }
                __syncthreads();
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int m = m0 + wm * 16 + 2 * j + half;
                const int n = n0 + wn * 16 + r;
                if (m < M && n < N) C[size_t(m) * N + n] = sum[j] + (has_bias ? bias[n] : 0.f);
            }
        }

        static bool quantize_supports(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
            int group;
            if (!sd_ggml_convrot_i4_describe(node, &group) || group != 256 ||
                !i8::aligned(node) || !i8::aligned(node->src[0]))
                return false;
            int64_t k, rows, padded, groups;
            if (!sd_ggml_convrot_i4_params(node, &k, &rows, &padded, &groups))
                return false;
            const size_t shared = 5 * size_t(k) + 128;
            const auto info     = cuda_device_info(device);
            return k <= INT_MAX && rows <= INT_MAX && shared <= info.shared_memory && info.device >= 0;
        }

        static ggml_status quantize_execute(const ggml_ext_execution_context* e,
                                            ggml_tensor* const* nodes,
                                            int count,
                                            void*,
                                            void*) {
            auto* dst = nodes[count - 1];
            int group;
            ggml_ext_gpu_context context;
            if (!sd_ggml_convrot_i4_describe(dst, &group) || group != 256 ||
                !cuda_context(e->backend, &context))
                return GGML_STATUS_FAILED;
            auto stream = static_cast<CUDAStream>(context.stream);
            int64_t k, rows, padded, groups;
            if (!sd_ggml_convrot_i4_params(dst, &k, &rows, &padded, &groups))
                return GGML_STATUS_FAILED;
            const float* src = static_cast<const float*>(dst->src[0]->data);
            int8_t* out      = static_cast<int8_t*>(dst->data);
            if (cuda_memset_async(out, 0, ggml_nbytes(dst), stream) != cuda_success)
                return GGML_STATUS_FAILED;
            const int threads = k <= 1024 ? 128 : k <= 8192 ? 256
                                                             : 1024;
            const size_t shared = 5 * size_t(k) + 128;
            quantize_convrot_i4<<<unsigned(rows), threads, shared, stream>>>(
                src, out, int(k), int(padded), int(groups));
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        static bool gemm_supports(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
            SDW4A4IOperation op;
            if (!sd_ggml_w4a4_i4_describe(node, &op) || !i8::aligned(node) ||
                !i8::aligned(op.weight, 8) || !i8::aligned(op.input, 8))
                return false;
            const auto info = cuda_device_info(device);
            return op.group == 256 && op.k % 256 == 0 && op.k <= INT_MAX &&
                   op.n <= INT_MAX && op.rows <= INT_MAX && info.device >= 0;
        }

        static ggml_status gemm_execute(const ggml_ext_execution_context* e,
                                        ggml_tensor* const* nodes,
                                        int count,
                                        void*,
                                        void*) {
            auto* dst = nodes[count - 1];
            SDW4A4IOperation op;
            ggml_ext_gpu_context context;
            if (!sd_ggml_w4a4_i4_describe(dst, &op) || !cuda_context(e->backend, &context))
                return GGML_STATUS_FAILED;
            auto stream = static_cast<CUDAStream>(context.stream);
            const uint8_t* A          = static_cast<const uint8_t*>(op.input->data);
            const uint8_t* B          = static_cast<const uint8_t*>(op.weight->data);
            const float* gscale       = reinterpret_cast<const float*>(A + size_t(op.padded) * (op.k / 2));
            const float* col_scale    = static_cast<const float*>(op.weight_scale->data);
            const float* bias         = op.bias ? static_cast<const float*>(op.bias->data) : nullptr;
            float* C                  = static_cast<float*>(dst->data);
            const int M               = int(op.rows), N = int(op.n), K = int(op.k);
            const int has_bias        = op.bias ? 1 : 0;
            const dim3 grid(unsigned((N + 63) / 64), unsigned((M + 63) / 64));
            w4a4_i4_gemm<<<grid, 512, 0, stream>>>(A, B, gscale, col_scale, bias, C, M, N, K, has_bias);
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

    }  // namespace sd_w4a4_i4

    void register_w4a4_i4(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.quantize_i4_convrot." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_convrot_i4_op();
        desc.priority             = 100;
        desc.supports             = sd_w4a4_i4::quantize_supports;
        desc.execute              = sd_w4a4_i4::quantize_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));

        desc                      = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.linear_w4a4_i4_convrot." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_w4a4_i4_op();
        desc.priority             = 100;
        desc.supports             = sd_w4a4_i4::gemm_supports;
        desc.execute              = sd_w4a4_i4::gemm_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }

}  // namespace SD_CUDA_NAMESPACE
#endif  // SD_CUDA_VENDOR_HIP
