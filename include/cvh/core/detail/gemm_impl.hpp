#ifndef CVH_CORE_DETAIL_GEMM_IMPL_HPP
#define CVH_CORE_DETAIL_GEMM_IMPL_HPP

#include "cvh/core/mat.h"
#include "cvh/core/basic_op.h"
#include "cvh/core/detail/gemm_isa.hpp"
#include "cvh/core/detail/gemm_reduction.hpp"
#include "cvh/core/detail/gemm_ui.hpp"
#include "cvh/core/parallel.h"
#include "cvh/core/system.h"
#include "cvh/core/utils.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cvh
{

inline bool GemmPackedB::empty() const
{
    return packed_fp32.empty() && packed_fp16.empty();
}

// GEMM 的输入输出对Mat Shape的要求是：目前只支持单通道的Mat计算，支持多维度，支持广播机制，输出维度为输入维度的广播结果，输入维度必须大于等于2，最后两个维度分别是M和K，K和N，输出维度的最后两个维度分别是M和N。
static inline
MatShape make_strides(const MatShape& shape)
{
    MatShape strides(shape.size() - 2);
    size_t stride = 1;
    // 排除最后2个维度，他们作为内部循环，而其他的作为外部循环
    for (int i = (int)shape.size() - 2 - 1; i >= 0; i--)
    {
        strides[i] = stride;
        stride *= shape[i];
    }

    return strides;
}

static inline
size_t broadcast_linear_index(const MatShape& src_shape, const MatShape& src_strides,
                              const std::vector<int>& out_batch_index, int out_batch_dims)
{
    const int src_batch_dims = static_cast<int>(src_shape.size()) - 2;
    if (src_batch_dims <= 0)
        return 0;

    const int offset = out_batch_dims - src_batch_dims;
    CV_Assert(offset >= 0 && "Invalid broadcast mapping for GEMM batch dims!");

    size_t linear = 0;
    for (int d = 0; d < src_batch_dims; ++d)
    {
        int coord = src_shape[d] == 1 ? 0 : out_batch_index[d + offset];
        linear += static_cast<size_t>(coord) * src_strides[d];
    }
    return linear;
}

template <class Fn>
inline void for_each_gemm_batch(size_t out_loop, int m, int n, int k, Fn&& fn)
{
    const bool do_parallel = static_cast<long long>(m) * n * k <= (1LL << 15) &&
                             cpu::should_parallelize_1d_loop(
                                 out_loop,
                                 static_cast<size_t>(m) * static_cast<size_t>(n) * static_cast<size_t>(k),
                                 1LL << 15,
                                 2);
    const size_t max_parallel_range = static_cast<size_t>(std::numeric_limits<int>::max());
    if (!do_parallel || out_loop > max_parallel_range)
    {
        for (size_t i = 0; i < out_loop; ++i)
        {
            fn(i);
        }
        return;
    }

    cvh::parallel_for_(
        cvh::Range(0, static_cast<int>(out_loop)),
        [&](const cvh::Range& range) {
            for (int idx = range.start; idx < range.end; ++idx)
            {
                fn(static_cast<size_t>(idx));
            }
        },
        static_cast<double>(out_loop));
}

template <class Fn>
inline void for_each_gemm_row(int m, int n, int k, Fn&& fn)
{
    if (m <= 0)
    {
        return;
    }

    const bool do_parallel =
        m > 1 &&
        cpu::should_parallelize_1d_loop(
            static_cast<size_t>(m),
            static_cast<size_t>(std::max(n, 1)) * static_cast<size_t>(std::max(k, 1)),
            1LL << 16,
            2);
    if (!do_parallel)
    {
        for (int i = 0; i < m; ++i)
        {
            fn(i);
        }
        return;
    }

    cvh::parallel_for_(
        cvh::Range(0, m),
        [&](const cvh::Range& range) {
            for (int i = range.start; i < range.end; ++i)
            {
                fn(i);
            }
        },
        static_cast<double>(m));
}

inline size_t gemm_packed_b_elements(int n, int k)
{
    return static_cast<size_t>(n) * static_cast<size_t>(k);
}

inline float gemm_weight_value(float value)
{
    return value;
}

inline float gemm_weight_value(hfloat value)
{
    return static_cast<float>(value);
}

inline float gemm_weight_value(std::int8_t value)
{
    return static_cast<float>(value);
}

template <typename WeightT>
inline void gemm_kernel_nn_row_scalar(const float* a, const WeightT* b, float* c, int n, int k)
{
    for (int col = 0; col < n; ++col)
    {
        int begin = 0;
        float sum = 0.0f;
        do
        {
            const int end = std::is_same_v<WeightT, float> ? detail::gemm_nn_panel_end(k, begin) : k;
            float partial = 0.0f;
            for (int kk = begin; kk < end; ++kk)
                partial += a[kk] * gemm_weight_value(b[static_cast<size_t>(kk) * n + col]);
            sum = begin ? sum + partial : partial;
            begin = end;
        } while (begin < k);
        c[col] = sum;
    }
}

template <typename WeightT>
inline void gemm_kernel_nt_scalar(const float* a,
                                  const WeightT* b,
                                  const float* scales,
                                  float* c,
                                  int m,
                                  int n,
                                  int k)
{
    for_each_gemm_row(m, n, k, [&](int row) {
        const float* a_row = a + static_cast<size_t>(row) * static_cast<size_t>(k);
        float* c_row = c + static_cast<size_t>(row) * static_cast<size_t>(n);
        for (int col = 0; col < n; ++col)
        {
            const WeightT* b_row = b + static_cast<size_t>(col) * static_cast<size_t>(k);
            float sum = 0.0f;
            for (int kk = 0; kk < k; ++kk)
            {
                sum += a_row[kk] * gemm_weight_value(b_row[kk]);
            }
            c_row[col] = scales == nullptr ? sum : sum * scales[col];
        }
    });
}

static inline
GemmPackedB gemm_pack_b_impl(const Mat& b)
{
    MatShape shape_b = b.shape();
    CV_Assert(shape_b.size() >= 2 && "Mat shape on gemm_pack_b function is miss matching!");

    const int K = shape_b[shape_b.size() - 2];
    const int N = shape_b[shape_b.size() - 1];

    CV_Assert((b.type() == CV_32F || b.type() == CV_16F) &&
              "gemm_pack_b currently supports FP32/FP16 weight matrix only!");

    GemmPackedB packed;
    packed.shape = shape_b;
    packed.strides = make_strides(shape_b);
    packed.type = b.type();
    packed.k = K;
    packed.n = N;
    packed.packed_step = gemm_packed_b_elements(N, K);

    const int batch_dims = static_cast<int>(shape_b.size()) - 2;
    const size_t batch_count = batch_dims > 0 ? total(shape_b, 0, shape_b.size() - 2) : 1;
    const size_t matrix_elements = static_cast<size_t>(K) * static_cast<size_t>(N);

    if (packed.type == CV_32F)
    {
        packed.packed_fp32.resize(batch_count * packed.packed_step);
        const float* pb = reinterpret_cast<const float*>(b.data);
        for (size_t i = 0; i < batch_count; ++i)
        {
            const float* pbi = pb + i * matrix_elements;
            float* packed_ptr = packed.packed_fp32.data() + i * packed.packed_step;
            std::copy(pbi, pbi + matrix_elements, packed_ptr);
        }
    }
    else
    {
        packed.packed_fp16.resize(batch_count * packed.packed_step);
        const hfloat* pb = reinterpret_cast<const hfloat*>(b.data);
        for (size_t i = 0; i < batch_count; ++i)
        {
            const hfloat* pbi = pb + i * matrix_elements;
            hfloat* packed_ptr = packed.packed_fp16.data() + i * packed.packed_step;
            std::copy(pbi, pbi + matrix_elements, packed_ptr);
        }
    }

    if (cpu::neon_runtime_available())
    {
        packed.isa_packed_step =
            detail::gemm_isa::neon_packed_b_elements(K, N);
        packed.isa_packed_fp32.resize(
            batch_count * packed.isa_packed_step + 15);
        packed.isa_alignment_offset =
            detail::gemm_isa::aligned_float_offset(
                packed.isa_packed_fp32);
        for (size_t i = 0; i < batch_count; ++i)
        {
            float* isa_ptr =
                packed.isa_packed_fp32.data() +
                packed.isa_alignment_offset +
                i * packed.isa_packed_step;
            if (packed.type == CV_32F)
            {
                detail::gemm_isa::pack_neon_b(
                    packed.packed_fp32.data() +
                        i * packed.packed_step,
                    isa_ptr,
                    K,
                    N,
                    false);
            }
            else
            {
                detail::gemm_isa::pack_neon_b(
                    packed.packed_fp16.data() +
                        i * packed.packed_step,
                    isa_ptr,
                    K,
                    N,
                    false);
            }
        }
    }

    return packed;
}

// naive impl, [M x K] x [K x N] = M x N
static inline
void gemm_impl_naive(const Mat& a, const Mat& b, Mat& c)
{
    MatShape shape_a = a.shape();
    MatShape shape_b = b.shape();

    // 目前不处理 K x KxN 这种情况。
    CV_Assert(shape_a.size() >= 2 && shape_b.size() >= 2 && "Mat shapes on gemm function are miss matching!");

    // generate output shape with brodcast rule
    // need to handle When a and b shape is 1xK x KxN, or MxK x 1xN, or MxK x Kx1
    MatShape shape_c = get_gemm_shape(shape_a, shape_b);

    // CV_Assert(shape_a.size() == shape_b.size() && "Two Mat dimension on gemm function are different!");
    int len_s = shape_a.size();
    CV_Assert(len_s >= 2 && "Only multi-dimension Mat is supported for gemm function!");

    int M = shape_a.size() == 1 ? 1 : shape_a[shape_a.size() - 2];
    int K = shape_a[shape_a.size() - 1];
    int N = shape_b.size() == 1 ? 1 : shape_b[shape_b.size() - 1];

    if (K != shape_b[shape_b.size() - 2])
    {
        std::string errorInfo = "Mat shapes on gemm([M,K] x [K,N]) function are miss matching!\n";
        errorInfo += "shape_a: ";
        errorInfo += shape_to_str(shape_a);
        errorInfo += "\n";
        errorInfo += "shape_b: ";
        errorInfo += shape_to_str(shape_b);
        errorInfo += "\n";
        errorInfo += "Expect gemm K = ";
        errorInfo += std::to_string(shape_b[shape_b.size() - 2]);
        errorInfo += ", but got ";
        errorInfo += std::to_string(K);
        errorInfo += "\n";
        CV_Error(Error::StsBadArg, errorInfo.c_str());
    }

    CV_Assert(a.type() == CV_32F && "Currently only FP32 activation mat is supported!");
    CV_Assert((b.type() == CV_32F || b.type() == CV_16F) && "NN gemm currently supports FP32/FP16 weights only!");

    // For dimension > 2, use numpy broadcasting rule for previous dimension.
    c = Mat(shape_c, CV_32F);

    const int out_batch_dims = static_cast<int>(shape_c.size()) - 2;
#if CVH_DETAIL_HAVE_GEMM_SME
    if (out_batch_dims == 0 && b.type() == CV_32F && a.isContinuous() && b.isContinuous() &&
        detail::gemm_isa::try_sme_nn(reinterpret_cast<const float*>(a.data),
                                     reinterpret_cast<const float*>(b.data),
                                     reinterpret_cast<float*>(c.data), M, N, K, false))
        return;
#endif
    size_t out_loop = out_batch_dims > 0 ? total(shape_c, 0, shape_c.size() - 2): 1;
    size_t step_a = M * K;
    size_t step_b = K * N;
    size_t step_c = M * N;

    MatShape stride_a = make_strides(shape_a);
    MatShape stride_b = make_strides(shape_b);
    MatShape stride_c = make_strides(shape_c);

    const float* pa = (const float*)a.data;
    float* pc = (float*)c.data;
    detail::gemm_isa::Backend isa_backend =
        detail::gemm_isa::select_backend(M, N, K);
    if (b.type() == CV_16F &&
        isa_backend == detail::gemm_isa::Backend::Avx2)
    {
        isa_backend = detail::gemm_isa::Backend::None;
    }
    const bool use_ui =
        b.type() == CV_32F &&
        (N == 1 ? detail::gemm_ui::can_vectorize_nt(K)
                : detail::gemm_ui::can_vectorize_nn(N));
    cpu::set_last_dispatch_tag(
        isa_backend != detail::gemm_isa::Backend::None
            ? detail::gemm_isa::dispatch_tag(isa_backend)
            : use_ui ? cpu::DispatchTag::OpenCVUI
                     : cpu::DispatchTag::Scalar);

    for_each_gemm_batch(out_loop, M, N, K, [&](size_t i) {
        size_t tmp = i;
        std::vector<int> idx_c(out_batch_dims);
        for (int d = 0; d < out_batch_dims; d++)
        {
            idx_c[d] = tmp / stride_c[d];
            tmp %= stride_c[d];
        }

        size_t lin_a = broadcast_linear_index(shape_a, stride_a, idx_c, out_batch_dims);
        size_t lin_b = broadcast_linear_index(shape_b, stride_b, idx_c, out_batch_dims);

        const float* pai = lin_a * step_a + pa;
        float* pci = i * step_c + pc;

        if (b.type() == CV_32F)
        {
            const float* pb = reinterpret_cast<const float*>(b.data);
            const float* pbi = lin_b * step_b + pb;

            if (detail::gemm_isa::run_nn_f32(
                    isa_backend,
                    pai,
                    pbi,
                    pci,
                    M,
                    N,
                    K))
            {
                return;
            }
            if (use_ui)
            {
                if (N == 1)
                {
                    detail::gemm_ui::kernel_nn_n1_4rows_f32(
                        pai, pbi, pci, M, K);
                }
                else
                {
                    detail::gemm_ui::kernel_nn_4x2_f32(
                        pai, pbi, pci, M, N, K);
                }
                return;
            }
            for_each_gemm_row(M, N, K, [&](int mi) {
                const float* a_row = pai + static_cast<size_t>(mi) * static_cast<size_t>(K);
                float* c_row = pci + static_cast<size_t>(mi) * static_cast<size_t>(N);
                gemm_kernel_nn_row_scalar(a_row, pbi, c_row, N, K);
            });
        }
        else
        {
            const hfloat* pb = reinterpret_cast<const hfloat*>(b.data);
            const hfloat* pbi = lin_b * step_b + pb;

            if (isa_backend ==
                    detail::gemm_isa::Backend::Neon &&
                detail::gemm_isa::run_neon(
                    pai, pbi, pci, M, N, K, false))
            {
                return;
            }
            for_each_gemm_row(M, N, K, [&](int mi) {
                const float* a_row = pai + static_cast<size_t>(mi) * static_cast<size_t>(K);
                float* c_row = pci + static_cast<size_t>(mi) * static_cast<size_t>(N);
                gemm_kernel_nn_row_scalar(a_row, pbi, c_row, N, K);
            });
        }
    });
}

// [M x K] x packed_B[K x N] = M x N
static inline
void gemm_impl_naive_packed(const Mat& a, const GemmPackedB& packed_b, Mat& c)
{
    MatShape shape_a = a.shape();
    MatShape shape_b = packed_b.shape;

    CV_Assert(shape_a.size() >= 2 && shape_b.size() >= 2 && "Mat shapes on gemm function are miss matching!");

    MatShape shape_c = get_gemm_shape(shape_a, shape_b);

    const int M = shape_a.size() == 1 ? 1 : shape_a[shape_a.size() - 2];
    const int K = shape_a[shape_a.size() - 1];
    const int N = shape_b.size() == 1 ? 1 : shape_b[shape_b.size() - 1];

    if (K != shape_b[shape_b.size() - 2])
    {
        std::string errorInfo = "Mat shapes on gemm([M,K] x [K,N]) function are miss matching!\n";
        errorInfo += "shape_a: ";
        errorInfo += shape_to_str(shape_a);
        errorInfo += "\n";
        errorInfo += "packed_b.shape: ";
        errorInfo += shape_to_str(shape_b);
        errorInfo += "\n";
        errorInfo += "Expect gemm K = ";
        errorInfo += std::to_string(shape_b[shape_b.size() - 2]);
        errorInfo += ", but got ";
        errorInfo += std::to_string(K);
        errorInfo += "\n";
        CV_Error(Error::StsBadArg, errorInfo.c_str());
    }

    CV_Assert(a.type() == CV_32F && "Currently only FP32 activation mat is supported!");
    CV_Assert((packed_b.type == CV_32F || packed_b.type == CV_16F) &&
              "Packed gemm currently supports FP32/FP16 weights only!");
    CV_Assert(packed_b.k == K && packed_b.n == N && "Packed gemm metadata does not match shape!");
    CV_Assert(packed_b.packed_step == gemm_packed_b_elements(N, K) && "Packed gemm metadata is invalid!");
    CV_Assert(!packed_b.empty() && "Packed gemm requires non-empty packed weights!");

    c = Mat(shape_c, CV_32F);

    const int out_batch_dims = static_cast<int>(shape_c.size()) - 2;
#if CVH_DETAIL_HAVE_GEMM_SME
    if (out_batch_dims == 0 && packed_b.type == CV_32F && a.isContinuous() &&
        packed_b.isa_packed_step == detail::gemm_isa::neon_packed_b_elements(K, N) &&
        packed_b.isa_alignment_offset <= packed_b.isa_packed_fp32.size() &&
        packed_b.isa_packed_step <= packed_b.isa_packed_fp32.size() - packed_b.isa_alignment_offset &&
        detail::gemm_isa::try_sme_nn(reinterpret_cast<const float*>(a.data),
                                     packed_b.isa_packed_fp32.data() + packed_b.isa_alignment_offset,
                                     reinterpret_cast<float*>(c.data), M, N, K, true))
        return;
#endif
    const size_t out_loop = out_batch_dims > 0 ? total(shape_c, 0, shape_c.size() - 2) : 1;
    const size_t step_a = static_cast<size_t>(M) * static_cast<size_t>(K);
    const size_t step_c = static_cast<size_t>(M) * static_cast<size_t>(N);

    const MatShape stride_a = make_strides(shape_a);
    const MatShape stride_c = make_strides(shape_c);
    const MatShape& stride_b = packed_b.strides;

    const float* pa = reinterpret_cast<const float*>(a.data);
    float* pc = reinterpret_cast<float*>(c.data);
    detail::gemm_isa::Backend isa_backend =
        detail::gemm_isa::select_backend(M, N, K);
    if (packed_b.type == CV_16F &&
        isa_backend == detail::gemm_isa::Backend::Avx2)
    {
        isa_backend = detail::gemm_isa::Backend::None;
    }
    const bool use_ui =
        packed_b.type == CV_32F &&
        (N == 1 ? detail::gemm_ui::can_vectorize_nt(K)
                : detail::gemm_ui::can_vectorize_nn(N));
    cpu::set_last_dispatch_tag(
        isa_backend != detail::gemm_isa::Backend::None
            ? detail::gemm_isa::dispatch_tag(isa_backend)
            : use_ui ? cpu::DispatchTag::OpenCVUI
                     : cpu::DispatchTag::Scalar);

    for_each_gemm_batch(out_loop, M, N, K, [&](size_t i) {
        size_t tmp = i;
        std::vector<int> idx_c(out_batch_dims);
        for (int d = 0; d < out_batch_dims; ++d)
        {
            idx_c[d] = static_cast<int>(tmp / stride_c[d]);
            tmp %= stride_c[d];
        }

        const size_t lin_a = broadcast_linear_index(shape_a, stride_a, idx_c, out_batch_dims);
        const size_t lin_b = broadcast_linear_index(shape_b, stride_b, idx_c, out_batch_dims);

        const float* pai = pa + lin_a * step_a;
        float* pci = pc + i * step_c;

        if (packed_b.type == CV_32F)
        {
            const float* packed_ptr = packed_b.packed_fp32.data() + lin_b * packed_b.packed_step;
            if (isa_backend ==
                    detail::gemm_isa::Backend::Neon &&
                packed_b.isa_packed_step ==
                    detail::gemm_isa::neon_packed_b_elements(K, N) &&
                packed_b.isa_packed_fp32.size() >=
                    packed_b.isa_alignment_offset +
                        (lin_b + 1) *
                            packed_b.isa_packed_step &&
                detail::gemm_isa::run_neon_packed(
                    pai,
                    packed_b.isa_packed_fp32.data() +
                        packed_b.isa_alignment_offset +
                        lin_b * packed_b.isa_packed_step,
                    pci,
                    M,
                    N,
                    K))
            {
                return;
            }
            if (isa_backend ==
                    detail::gemm_isa::Backend::Avx2 &&
                detail::gemm_avx2::kernel_nn_f32(
                    pai, packed_ptr, pci, M, N, K))
            {
                return;
            }
            if (use_ui)
            {
                if (N == 1)
                {
                    detail::gemm_ui::kernel_nn_n1_4rows_f32(
                        pai, packed_ptr, pci, M, K);
                }
                else
                {
                    detail::gemm_ui::kernel_nn_4x2_f32(
                        pai, packed_ptr, pci, M, N, K);
                }
                return;
            }
            for_each_gemm_row(M, N, K, [&](int mi) {
                const float* a_row = pai + static_cast<size_t>(mi) * static_cast<size_t>(K);
                float* c_row = pci + static_cast<size_t>(mi) * static_cast<size_t>(N);
                gemm_kernel_nn_row_scalar(
                    a_row, packed_ptr, c_row, N, K);
            });
        }
        else
        {
            const hfloat* packed_ptr = packed_b.packed_fp16.data() + lin_b * packed_b.packed_step;
            if (isa_backend ==
                    detail::gemm_isa::Backend::Neon &&
                packed_b.isa_packed_step ==
                    detail::gemm_isa::neon_packed_b_elements(K, N) &&
                packed_b.isa_packed_fp32.size() >=
                    packed_b.isa_alignment_offset +
                        (lin_b + 1) *
                            packed_b.isa_packed_step &&
                detail::gemm_isa::run_neon_packed(
                    pai,
                    packed_b.isa_packed_fp32.data() +
                        packed_b.isa_alignment_offset +
                        lin_b * packed_b.isa_packed_step,
                    pci,
                    M,
                    N,
                    K))
            {
                return;
            }
            for_each_gemm_row(M, N, K, [&](int mi) {
                const float* a_row = pai + static_cast<size_t>(mi) * static_cast<size_t>(K);
                float* c_row = pci + static_cast<size_t>(mi) * static_cast<size_t>(N);
                gemm_kernel_nn_row_scalar(a_row, packed_ptr, c_row, N, K);
            });
        }
    });
}

// Mat b is not transposed! [M x K] x [N x K] = M x N
static inline
void gemm_impl_row(const Mat& a, const Mat& b, const Mat* b_scales, Mat& c)
{
    MatShape shape_a = a.shape();
    MatShape shape_b = b.shape();

#if 0
    // print shape_a and shape_b
    std::cout << "shape_a: " << shape_to_str(shape_a) << std::endl;
    std::cout << "shape_b: " << shape_to_str(shape_b) << std::endl;
#endif

    // 目前不处理 K x KxN 这种情况。
    CV_Assert(shape_a.size() >= 2 && shape_b.size() >= 2 && "Mat shapes on gemm function are miss matching!");

    // generate output shape with brodcast rule
    // need to handle When a and b shape is 1xK x KxN, or MxK x 1xN, or MxK x Kx1
    MatShape shape_c;

    int index_a = shape_a.size() - 2;
    int index_b = shape_b.size() - 2;

    while (index_a > 0 || index_b > 0)
    {
        if (index_a > 0 && index_b > 0)
        {
            if (shape_a[index_a - 1] == shape_b[index_b - 1])
            {
                shape_c.insert(shape_c.begin(), shape_a[index_a - 1]);
            }
            else if (shape_a[index_a - 1] == 1)
            {
                shape_c.insert(shape_c.begin(), shape_b[index_b - 1]);
            }
            else if (shape_b[index_b - 1] == 1)
            {
                shape_c.insert(shape_c.begin(), shape_a[index_a - 1]);
            }
            else
            {
                CV_Error(Error::StsBadArg, "Mat shapes on gemm function are miss matching!");
            }
            index_a--;
            index_b--;
        }
        else if (index_a > 0)
        {
            shape_c.insert(shape_c.begin(), shape_a[index_a - 1]);
            index_a--;
        }
        else if (index_b > 0)
        {
            shape_c.insert(shape_c.begin(), shape_b[index_b - 1]);
            index_b--;
        }
        else
            CV_Error(Error::StsBadArg, "Mat shapes on gemm function are miss matching!");
    }

    // 如果有一个维度为1维度，说明 出现 MxK x K = M的情况
    if (shape_a.size() == 1 || shape_b.size() == 1)
    {
        if (shape_a.size() == 1 && shape_b.size() == 1)
        {
            shape_c = {1}; // 处理 1xK x Kx1 = 1的情况
        }
    }
    else
    {
        shape_c.push_back(shape_a[shape_a.size() - 2]);
        shape_c.push_back(shape_b[shape_b.size() - 2]);
    }

    // CV_Assert(shape_a.size() == shape_b.size() && "Two Mat dimension on gemm function are different!");
    int len_s = shape_a.size();
    CV_Assert(len_s >= 2 && "Only multi-dimension Mat is supported for gemm function!");

    int M = shape_a.size() == 1 ? 1 : shape_a[shape_a.size() - 2];
    int K = shape_a[shape_a.size() - 1];
    int N = shape_b.size() == 1 ? 1 : shape_b[shape_b.size() - 2];

    // Check if K == shape_b[shape_b.size() - 1]
    if (K != shape_b[shape_b.size() - 1])
    {
        std::string errorInfo = "Mat shapes on gemm([M,K] x [N,K]) function are miss matching!\n";
        errorInfo += "shape_a: ";
        errorInfo += shape_to_str(shape_a);
        errorInfo += "\n";
        errorInfo += "shape_b: ";
        errorInfo += shape_to_str(shape_b);
        errorInfo += "\n";
        errorInfo += "Expact gemm K = " + std::to_string(K) + ", but got " + std::to_string(shape_b[shape_b.size() - 1]) + "\n";
        CV_Error(Error::StsBadArg, errorInfo.c_str());
    }

    CV_Assert(a.type() == CV_32F && "Currently only FP32 activation mat is supported!");
    CV_Assert((b.type() == CV_32F || b.type() == CV_16F || b.type() == CV_8S) &&
             "NT gemm currently supports FP32/FP16/INT8 weights!");
    if (b.type() == CV_8S)
    {
        CV_Assert(b_scales && !b_scales->empty() && "INT8 gemm requires non-empty weight scales!");
        CV_Assert(b_scales->type() == CV_32F);
        CV_Assert(b_scales->total() == static_cast<size_t>(N));
    }

    // For dimension > 2, use numpy broadcasting rule for previous dimension.
    c = Mat(shape_c, CV_32F);

    const int out_batch_dims = static_cast<int>(shape_c.size()) - 2;
    size_t out_loop = out_batch_dims > 0 ? total(shape_c, 0, shape_c.size() - 2): 1;
    size_t step_a = M * K;
    size_t step_b = K * N;
    size_t step_c = M * N;

    MatShape stride_a = make_strides(shape_a);
    MatShape stride_b = make_strides(shape_b);
    MatShape stride_c = make_strides(shape_c);
    const float* pa = (const float*)a.data;
    float* pc = (float*)c.data;
    detail::gemm_isa::Backend isa_backend =
        detail::gemm_isa::select_backend(M, N, K);
    if (b.type() == CV_16F &&
        isa_backend == detail::gemm_isa::Backend::Avx2)
    {
        isa_backend = detail::gemm_isa::Backend::None;
    }
    if (b.type() == CV_8S)
    {
        isa_backend = detail::gemm_isa::Backend::None;
    }
    const bool use_ui =
        b.type() == CV_32F && detail::gemm_ui::can_vectorize_nt(K);
    cpu::set_last_dispatch_tag(
        isa_backend != detail::gemm_isa::Backend::None
            ? detail::gemm_isa::dispatch_tag(isa_backend)
            : use_ui ? cpu::DispatchTag::OpenCVUI
                     : cpu::DispatchTag::Scalar);

    for_each_gemm_batch(out_loop, M, N, K, [&](size_t i) {
        size_t tmp = i;
        std::vector<int> idx_c(out_batch_dims);
        for (int d = 0; d < out_batch_dims; d++)
        {
            idx_c[d] = tmp / stride_c[d];
            tmp %= stride_c[d];
        }

        size_t lin_a = broadcast_linear_index(shape_a, stride_a, idx_c, out_batch_dims);
        size_t lin_b = broadcast_linear_index(shape_b, stride_b, idx_c, out_batch_dims);

        const float* pai = lin_a * step_a + pa;
        float* pci = i * step_c + pc;

        if (b.type() == CV_32F)
        {
            const float* pb = reinterpret_cast<const float*>(b.data);
            const float* pbi = lin_b * step_b + pb;
            if (detail::gemm_isa::run_nt_f32(
                    isa_backend,
                    pai,
                    pbi,
                    pci,
                    M,
                    N,
                    K))
            {
                return;
            }
            if (use_ui)
            {
                for_each_gemm_row(M, N, K, [&](int row) {
                    const float* a_row =
                        pai + static_cast<size_t>(row) *
                                  static_cast<size_t>(K);
                    float* c_row =
                        pci + static_cast<size_t>(row) *
                                  static_cast<size_t>(N);
                    for (int col = 0; col < N; ++col)
                    {
                        c_row[col] = detail::gemm_ui::kernel_nt_dot_f32(
                            a_row,
                            pbi + static_cast<size_t>(col) *
                                      static_cast<size_t>(K),
                            K);
                    }
                });
            }
            else
            {
                gemm_kernel_nt_scalar(pai, pbi, nullptr, pci, M, N, K);
            }
        }
        else if (b.type() == CV_16F)
        {
            const hfloat* pb = reinterpret_cast<const hfloat*>(b.data);
            const hfloat* pbi = lin_b * step_b + pb;
            if (isa_backend ==
                    detail::gemm_isa::Backend::Neon &&
                detail::gemm_isa::run_neon(
                    pai, pbi, pci, M, N, K, true))
            {
                return;
            }
            gemm_kernel_nt_scalar(pai, pbi, nullptr, pci, M, N, K);
        }
        else
        {
            const int8_t* pb = reinterpret_cast<const int8_t*>(b.data);
            const int8_t* pbi = lin_b * step_b + pb;
            const float* scale_ptr = reinterpret_cast<const float*>(b_scales->data);
            gemm_kernel_nt_scalar(pai, pbi, scale_ptr, pci, M, N, K);
        }
    });
}

// implementation of rox x column
// TODO gemm support the different shape.
inline Mat gemm(const Mat& a, const Mat& b, bool transA, bool transB)
{
    Mat out;
    if (transA == false && transB == true)
    {
        gemm_impl_row(a, b, nullptr, out);
    }
    else
    {
        Mat aT;
        Mat bT;

        if (transA)
            aT = transpose(a);
        else
            aT = a;

        if (transB)
            bT = transpose(b);
        else
            bT = b;

        gemm_impl_naive(aT, bT, out);
    }

    return out;
}

inline GemmPackedB gemm_pack_b(const Mat& b, bool transB)
{
    Mat packed_source;
    if (transB)
    {
        packed_source = transpose(b);
    }
    else
    {
        packed_source = b;
    }

    return gemm_pack_b_impl(packed_source);
}

inline Mat gemm(const Mat& a, const GemmPackedB& packed_b, bool transA)
{
    Mat a_use;
    if (transA)
    {
        a_use = transpose(a);
    }
    else
    {
        a_use = a;
    }

    Mat out;
    gemm_impl_naive_packed(a_use, packed_b, out);
    return out;
}

inline Mat gemm(const Mat& a, const Mat& b, const Mat& b_scales, bool transA, bool transB)
{
    CV_Assert(!b_scales.empty() && "Quantized gemm requires non-empty scales!");
    if (b.type() != CV_8S)
    {
        return gemm(a, b, transA, transB);
    }

    Mat out;
    if (transA == false && transB == true)
    {
        gemm_impl_row(a, b, &b_scales, out);
        return out;
    }

    CV_Error_(Error::StsNotImplemented, ("INT8 gemm only supports transA=false, transB=true right now"));
    return {};
}

#endif  // CVH_CORE_DETAIL_GEMM_IMPL_HPP

}
