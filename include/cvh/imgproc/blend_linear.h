#ifndef CVH_IMGPROC_BLEND_LINEAR_H
#define CVH_IMGPROC_BLEND_LINEAR_H

#include "detail/common.h"
#include "cvh/core/detail/dispatch_control.h"
#include "cvh/core/simd/opencv_ui.h"

#include <cmath>
#include <limits>

namespace cvh
{

#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SIMD128 && \
    (CV_NEON || CV_SSE2 || CV_AVX2 || CV_AVX512_SKX)
namespace blend_detail
{
inline int blend_u8c3(const uchar* a, const uchar* b, const float* w1,
                     const float* w2, uchar* dst, int cols)
{
    int x = 0;
    for (; x <= cols - 16; x += 16)
    {
        // Reuse the weights across channels. Leave signed or extreme weights
        // to lrint so the scalar conversion also handles near-zero divisors.
        cv::v_float32x4 u[4], v[4], scale[4];
        for (int i = 0; i < 4; ++i)
        {
            u[i] = cv::v_load(w1 + x + 4 * i);
            v[i] = cv::v_load(w2 + x + 4 * i);
            const auto sum = cv::v_add(u[i], v[i]);
            const auto safe = cv::v_and(cv::v_ge(u[i], cv::v_setzero_f32()),
                                        cv::v_ge(v[i], cv::v_setzero_f32()));
            const auto limit = cv::v_setall_f32(std::numeric_limits<float>::max() / 256.f);
            if (!cv::v_check_all(cv::v_and(safe, cv::v_le(sum, limit))))
                return x;
            scale[i] = cv::v_div(cv::v_setall_f32(1.f), cv::v_add(sum, cv::v_setall_f32(1e-5f)));
        }
        const size_t offset = static_cast<size_t>(x) * 3;
        cv::v_uint8x16 a0, a1, a2, b0, b1, b2;
        cv::v_load_deinterleave(a + offset, a0, a1, a2);
        cv::v_load_deinterleave(b + offset, b0, b1, b2);
        const auto channel = [&](const cv::v_uint8x16& first, const cv::v_uint8x16& second) {
            const auto four = [&](cv::v_uint32x4 p, cv::v_uint32x4 q, int i) {
                const auto lhs = cv::v_cvt_f32(cv::v_reinterpret_as_s32(p));
                const auto rhs = cv::v_cvt_f32(cv::v_reinterpret_as_s32(q));
                const auto sum = cv::v_add(cv::v_mul(lhs, u[i]), cv::v_mul(rhs, v[i]));
                return cv::v_round(cv::v_mul(sum, scale[i]));
            };
            const auto eight = [&](cv::v_uint16x8 p, cv::v_uint16x8 q, int i) {
                return cv::v_pack(four(cv::v_expand_low(p), cv::v_expand_low(q), i),
                                  four(cv::v_expand_high(p), cv::v_expand_high(q), i + 1));
            };
            return cv::v_pack_u(eight(cv::v_expand_low(first), cv::v_expand_low(second), 0),
                                eight(cv::v_expand_high(first), cv::v_expand_high(second), 2));
        };
        cv::v_store_interleave(dst + offset, channel(a0, b0), channel(a1, b1), channel(a2, b2));
    }
    return x;
}
}  // namespace blend_detail
#endif

inline void blendLinear(const Mat& src1,
                        const Mat& src2,
                        const Mat& weights1,
                        const Mat& weights2,
                        Mat& dst)
{
    if (src1.empty() || src1.dims != 2 ||
        (src1.depth() != CV_8U && src1.depth() != CV_32F) ||
        (src1.channels() != 1 && src1.channels() != 3 &&
         src1.channels() != 4))
    {
        CV_Error(Error::StsBadArg, "blendLinear unsupported source");
    }
    const auto matches_source_shape = [&](const Mat& mat) {
        return mat.dims == 2 &&
               mat.size.p[0] == src1.size.p[0] &&
               mat.size.p[1] == src1.size.p[1];
    };
    if (!matches_source_shape(src2) || src2.type() != src1.type())
    {
        CV_Error(Error::StsBadArg, "blendLinear sources must match");
    }
    if (!matches_source_shape(weights1) ||
        !matches_source_shape(weights2) ||
        weights1.type() != CV_32FC1 ||
        weights2.type() != CV_32FC1)
    {
        CV_Error(
            Error::StsBadArg,
            "blendLinear weights must be matching CV_32FC1 matrices");
    }

    const Mat source1 = src1.data == dst.data ? src1.clone() : src1;
    const Mat source2 = src2.data == dst.data ? src2.clone() : src2;
    const Mat weight1 =
        weights1.data == dst.data ? weights1.clone() : weights1;
    const Mat weight2 =
        weights2.data == dst.data ? weights2.clone() : weights2;
    dst.create(source1.shape(), source1.type());
    const int rows = source1.size.p[0];
    const int cols = source1.size.p[1];
    const int channels = source1.channels();
    cpu::set_last_dispatch_tag(cpu::DispatchTag::Scalar);
    cpu::set_last_kernel_route("blend:scalar");
    for (int y = 0; y < rows; ++y)
    {
        const uchar* input1 =
            source1.data + static_cast<size_t>(y) * source1.step(0);
        const uchar* input2 =
            source2.data + static_cast<size_t>(y) * source2.step(0);
        const float* first_weight = reinterpret_cast<const float*>(
            weight1.data + static_cast<size_t>(y) * weight1.step(0));
        const float* second_weight = reinterpret_cast<const float*>(
            weight2.data + static_cast<size_t>(y) * weight2.step(0));
        uchar* output =
            dst.data + static_cast<size_t>(y) * dst.step(0);
        if (source1.depth() == CV_8U)
        {
            int x = 0;
#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SIMD128 && \
    (CV_NEON || CV_SSE2 || CV_AVX2 || CV_AVX512_SKX)
            if (channels == 3 && cols >= 16 && cpu::opencv_ui_allowed())
            {
                x = blend_detail::blend_u8c3(input1, input2, first_weight, second_weight, output, cols);
                if (x)
                {
                    cpu::set_last_dispatch_tag(cpu::DispatchTag::OpenCVUI);
                    cpu::set_last_kernel_route("blend:u8c3=opencv_ui;tail=scalar");
                }
            }
#endif
            for (; x < cols; ++x)
            {
                const float w1 = first_weight[x];
                const float w2 = second_weight[x];
                const float reciprocal =
                    1.0f / (w1 + w2 + 1e-5f);
                const size_t index =
                    static_cast<size_t>(x) * channels;
                for (int ch = 0; ch < channels; ++ch)
                {
                    const float value =
                        (static_cast<float>(
                             input1[index + static_cast<size_t>(ch)]) *
                             w1 +
                         static_cast<float>(
                             input2[index + static_cast<size_t>(ch)]) *
                             w2) *
                        reciprocal;
                    output[index + static_cast<size_t>(ch)] =
                        saturate_cast<uchar>(
                        static_cast<int>(std::lrint(value)));
                }
            }
            continue;
        }

        const float* first =
            reinterpret_cast<const float*>(input1);
        const float* second =
            reinterpret_cast<const float*>(input2);
        float* destination =
            reinterpret_cast<float*>(output);
        for (int x = 0; x < cols; ++x)
        {
            const float w1 = first_weight[x];
            const float w2 = second_weight[x];
            const float reciprocal =
                1.0f / (w1 + w2 + 1e-5f);
            const size_t index =
                static_cast<size_t>(x) * channels;
            for (int ch = 0; ch < channels; ++ch)
            {
                destination[index + static_cast<size_t>(ch)] =
                    (first[index + static_cast<size_t>(ch)] * w1 +
                     second[index + static_cast<size_t>(ch)] * w2) *
                    reciprocal;
            }
        }
    }
}

}  // namespace cvh

#endif  // CVH_IMGPROC_BLEND_LINEAR_H
