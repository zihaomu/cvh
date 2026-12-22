#ifndef CVH_IMGPROC_WARP_PERSPECTIVE_H
#define CVH_IMGPROC_WARP_PERSPECTIVE_H

#include "../core/detail/dispatch_control.h"
#include "../core/detail/cpu_features.hpp"
#include <cstring>
#include "detail/geometric_sampling.hpp"
#include "../core/simd/opencv_ui.h"

#include <array>

#include <algorithm>
#include <cmath>
#include <limits>

namespace cvh {
namespace detail {

inline void read_perspective_matrix(const Mat& matrix, double values[9])
{
    if (matrix.empty() || matrix.dims != 2 ||
        matrix.size[0] != 3 || matrix.size[1] != 3 ||
        (matrix.type() != CV_32FC1 && matrix.type() != CV_64FC1))
    {
        CV_Error(
            Error::StsBadArg,
            "warpPerspective expects a 3x3 F32/F64 matrix");
    }
    for (int row = 0; row < 3; ++row)
    {
        for (int col = 0; col < 3; ++col)
        {
            const double value = matrix.depth() == CV_32F
                ? matrix.at<float>(row, col)
                : matrix.at<double>(row, col);
            if (!std::isfinite(value))
            {
                CV_Error(
                    Error::StsBadArg,
                    "warpPerspective matrix values must be finite");
            }
            values[row * 3 + col] = value;
        }
    }
}

inline void invert_perspective_matrix(double values[9])
{
    double scale = 0.0;
    for (int index = 0; index < 9; ++index)
    {
        scale = std::max(scale, std::fabs(values[index]));
    }
    if (scale == 0.0)
    {
        CV_Error(
            Error::StsBadArg,
            "warpPerspective transform matrix is singular");
    }
    double matrix[9] = {};
    for (int index = 0; index < 9; ++index)
    {
        matrix[index] = values[index] / scale;
    }
    const double determinant =
        matrix[0] * (matrix[4] * matrix[8] - matrix[5] * matrix[7]) -
        matrix[1] * (matrix[3] * matrix[8] - matrix[5] * matrix[6]) +
        matrix[2] * (matrix[3] * matrix[7] - matrix[4] * matrix[6]);
    if (std::fabs(determinant) <=
        std::numeric_limits<double>::epsilon() * 64.0)
    {
        CV_Error(
            Error::StsBadArg,
            "warpPerspective transform matrix is singular");
    }
    const double factor = 1.0 / (determinant * scale);
    const double inverse[9] = {
        (matrix[4] * matrix[8] - matrix[5] * matrix[7]) * factor,
        (matrix[2] * matrix[7] - matrix[1] * matrix[8]) * factor,
        (matrix[1] * matrix[5] - matrix[2] * matrix[4]) * factor,
        (matrix[5] * matrix[6] - matrix[3] * matrix[8]) * factor,
        (matrix[0] * matrix[8] - matrix[2] * matrix[6]) * factor,
        (matrix[2] * matrix[3] - matrix[0] * matrix[5]) * factor,
        (matrix[3] * matrix[7] - matrix[4] * matrix[6]) * factor,
        (matrix[1] * matrix[6] - matrix[0] * matrix[7]) * factor,
        (matrix[0] * matrix[4] - matrix[1] * matrix[3]) * factor,
    };
    std::copy(inverse, inverse + 9, values);
}

// OpenCV first limits the scaled projection to int, then packs the
// integer tap as a signed short. Keep the fraction from the original tap.
inline void split_perspective_fixed(int fixed, int& integer, int& fraction)
{
    fraction = static_cast<unsigned>(fixed) & (INTER_TAB_SIZE - 1);
    integer = std::clamp((fixed - fraction) / INTER_TAB_SIZE, -32768, 32767);
}

inline void perspective_fixed_coordinate(double value, int& integer, int& fraction)
{
    constexpr double low = (std::numeric_limits<int>::min)();
    constexpr double high = (std::numeric_limits<int>::max)();
    const double scaled = std::max(low, std::min(high, value * INTER_TAB_SIZE));
    split_perspective_fixed(static_cast<int>(std::lrint(scaled)), integer, fraction);
}

struct PerspectiveWeights
{
    ushort w00, w01, w10, w11;
};

inline constexpr auto perspective_weights = []() constexpr {
    std::array<PerspectiveWeights, INTER_TAB_SIZE2> table{};
    for (int y = 0; y < INTER_TAB_SIZE; ++y)
        for (int x = 0; x < INTER_TAB_SIZE; ++x)
        {
            const int u = INTER_TAB_SIZE - x;
            const int v = INTER_TAB_SIZE - y;
            table[y * INTER_TAB_SIZE + x] = {
                static_cast<ushort>(u * v), static_cast<ushort>(x * v),
                static_cast<ushort>(u * y), static_cast<ushort>(x * y)};
        }
    return table;
}();

#if CVH_DETAIL_HAVE_NEON_KERNEL
inline void perspective_c3_sample_neon(
    const uchar* top, size_t stride, const PerspectiveWeights& weights, uchar* dst)
{
    // Shift by one RGB triple to align both horizontal neighbours.
    // The caller checks both eight-byte loads against the source ROI.
    const auto a = vmovl_u8(vld1_u8(top));
    const auto b = vmovl_u8(vld1_u8(top + stride));
    const uint16x4_t w = {weights.w00, weights.w01, weights.w10, weights.w11};
    auto sum = vmull_lane_u16(vget_low_u16(a), w, 0);
    sum = vmlal_lane_u16(sum, vget_low_u16(vextq_u16(a, a, 3)), w, 1);
    sum = vmlal_lane_u16(sum, vget_low_u16(b), w, 2);
    sum = vmlal_lane_u16(sum, vget_low_u16(vextq_u16(b, b, 3)), w, 3);
    const auto rounded = vrshrn_n_u32(sum, INTER_BITS * 2);
    const auto bytes = vmovn_u16(vcombine_u16(rounded, rounded));
    std::memcpy(dst, &bytes, 3);
}
#endif

template<bool UseUI, bool UseNeon = false>
inline bool perspective_linear_c3_row(
    const Mat& src, uchar* output, int count, int row, const double m[9],
    int border_type, const Scalar& border_value, int begin = 0)
{
    // Keep coefficients in registers even when output may alias a byte view.
    double cached[9];
    if constexpr (UseNeon)
    {
        std::memcpy(cached, m, sizeof(cached));
        m = cached;
    }
    bool sampled = false;
    const size_t stride = src.step(0);
    const unsigned xmax = static_cast<unsigned>(src.size[1] - 1);
    const unsigned ymax = static_cast<unsigned>(src.size[0] - 1);
    for (int col = begin; col < count; ++col, output += 3)
    {
        const double denominator = m[6] * col + m[7] * row + m[8];
        const double inv = denominator != 0.0 ? 1.0 / denominator : 0.0;
        const double sx = (m[0] * col + m[1] * row + m[2]) * inv;
        const double sy = (m[3] * col + m[4] * row + m[5]) * inv;
        int x, y, fx, fy;
#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SSE2
        if constexpr (UseUI)
        {
            // Round x and y together with the current rounding mode. SSE2
            // returns INT_MIN for overflow, so retry that pair with explicit limits.
            const auto xy = cv::v_round(cv::v_float64x2(
                sx * INTER_TAB_SIZE, sy * INTER_TAB_SIZE));
            int fixed[2];
            cv::v_store_low(fixed, xy);
            if (fixed[0] != (std::numeric_limits<int>::min)() &&
                fixed[1] != (std::numeric_limits<int>::min)())
            {
                split_perspective_fixed(fixed[0], x, fx);
                split_perspective_fixed(fixed[1], y, fy);
            }
            else
            {
                perspective_fixed_coordinate(sx, x, fx);
                perspective_fixed_coordinate(sy, y, fy);
            }
        }
        else
#endif
        {
            perspective_fixed_coordinate(sx, x, fx);
            perspective_fixed_coordinate(sy, y, fy);
        }

        if (static_cast<unsigned>(x) >= xmax || static_cast<unsigned>(y) >= ymax)
        {
            geometric_write_linear_u8_fixed(src, output, x, y, fx, fy,
                                            border_type, border_value);
            continue;
        }
        const auto& w = perspective_weights[fy * INTER_TAB_SIZE + fx];
        const uchar* a = src.data + static_cast<size_t>(y) * stride +
                         static_cast<size_t>(x) * 3;
#if CVH_DETAIL_HAVE_NEON_KERNEL
        if constexpr (UseNeon)
        {
            if (static_cast<unsigned>(x) + 1 < xmax)
            {
                perspective_c3_sample_neon(a, stride, w, output);
                sampled = true;
                continue;
            }
        }
#endif
        const uchar* b = a + stride;
        // Nonnegative weights sum to INTER_TAB_SIZE2, bounding the result to U8.
        for (int c = 0; c < 3; ++c)
            output[c] = static_cast<uchar>(
                (a[c] * w.w00 + a[c + 3] * w.w01 +
                 b[c] * w.w10 + b[c + 3] * w.w11 + INTER_TAB_SIZE2 / 2) /
                INTER_TAB_SIZE2);
    }
    return sampled;
}

#if CVH_DETAIL_HAVE_AVX2_KERNEL
CVH_DETAIL_TARGET_AVX2 inline void perspective_c3_sample_avx2(
    const uchar* top, size_t stride, const PerspectiveWeights& weights, uchar* dst)
{
    // Put each channel's four taps in table order, then accumulate adjacent
    // pairs into 32-bit integers. Both 8-byte reads stay inside the ROI.
    const auto rows = _mm_unpacklo_epi64(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(top)),
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(top + stride)));
    const auto taps = _mm_shuffle_epi8(rows, _mm_setr_epi8(
        0, 3, 8, 11, 1, 4, 9, 12, 2, 5, 10, 13, -1, -1, -1, -1));
    const auto w = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&weights));
    const auto products = _mm256_madd_epi16(_mm256_cvtepu8_epi16(taps), _mm256_broadcastq_epi64(w));
    const auto total = _mm_hadd_epi32(_mm256_castsi256_si128(products),
                                      _mm256_extracti128_si256(products, 1));
    const auto biased = _mm_add_epi32(total, _mm_set1_epi32(INTER_TAB_SIZE2 / 2));
    const auto rounded = _mm_srli_epi32(biased, INTER_BITS * 2);
    const auto bytes = _mm_packus_epi16(_mm_packs_epi32(rounded, rounded), rounded);
    const int pixel = _mm_cvtsi128_si32(bytes);
    std::memcpy(dst, &pixel, 3);
}

CVH_DETAIL_TARGET_AVX2 inline void perspective_linear_c3_row_avx2(
    const Mat& src, uchar* dst, int count, int row, const double m[9],
    int border_type, const Scalar& border_value)
{
    const size_t stride = src.step(0);
    const auto xmax = _mm_set1_epi32(src.size[1] - 2);
    const auto ymax = _mm_set1_epi32(src.size[0] - 1);
    const auto one = _mm256_set1_pd(1.0);
    const auto scale = _mm256_set1_pd(INTER_TAB_SIZE);
    int col = 0;
    for (; col <= count - 4; col += 4, dst += 12)
    {
        const auto x = _mm256_setr_pd(col, col + 1, col + 2, col + 3);
        const auto denom = _mm256_add_pd(_mm256_add_pd(
            _mm256_mul_pd(_mm256_set1_pd(m[6]), x), _mm256_set1_pd(m[7] * row)), _mm256_set1_pd(m[8]));
        const auto zero = _mm256_cmp_pd(denom, _mm256_setzero_pd(), _CMP_EQ_OQ);
        const auto inv = _mm256_andnot_pd(zero, _mm256_div_pd(one, _mm256_blendv_pd(denom, one, zero)));
        const auto sx = _mm256_add_pd(_mm256_add_pd(
            _mm256_mul_pd(_mm256_set1_pd(m[0]), x), _mm256_set1_pd(m[1] * row)), _mm256_set1_pd(m[2]));
        const auto sy = _mm256_add_pd(_mm256_add_pd(
            _mm256_mul_pd(_mm256_set1_pd(m[3]), x), _mm256_set1_pd(m[4] * row)), _mm256_set1_pd(m[5]));
        const auto fx = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_mul_pd(sx, inv), scale));
        const auto fy = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_mul_pd(sy, inv), scale));
        // Logical shifts also reject negative coordinates and INT_MIN overflow.
        const auto ix = _mm_srli_epi32(fx, INTER_BITS);
        const auto iy = _mm_srli_epi32(fy, INTER_BITS);
        const auto interior = _mm_and_si128(_mm_cmpgt_epi32(xmax, ix), _mm_cmpgt_epi32(ymax, iy));
        if (_mm_movemask_epi8(interior) != 0xffff)
        {
            perspective_linear_c3_row<false>(src, dst, col + 4, row, m, border_type, border_value, col);
            continue;
        }
        const auto mask = _mm_set1_epi32(INTER_TAB_SIZE - 1);
        const auto index = _mm_or_si128(_mm_and_si128(fx, mask),
                                        _mm_slli_epi32(_mm_and_si128(fy, mask), INTER_BITS));
        int xs[4], ys[4], ids[4];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(xs), ix);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(ys), iy);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(ids), index);
        for (int i = 0; i < 4; ++i)
            perspective_c3_sample_avx2(src.data + static_cast<size_t>(ys[i]) * stride +
                                       static_cast<size_t>(xs[i]) * 3, stride,
                                       perspective_weights[ids[i]], dst + i * 3);
    }
    perspective_linear_c3_row<false>(src, dst, count, row, m, border_type, border_value, col);
}
#endif

template<typename T>
inline void warp_perspective_typed(const Mat& source,
                                   Mat& destination,
                                   const double matrix[9],
                                   int interpolation,
                                   int border_type,
                                   const Scalar& border_value)
{
    for (int row = 0; row < destination.size[0]; ++row)
    {
        T* output = reinterpret_cast<T*>(
            destination.data +
            static_cast<size_t>(row) * destination.step(0));
        if constexpr (std::is_same<T, uchar>::value)
        {
            if (interpolation == INTER_LINEAR)
            {
                constexpr int block_size = 64;
                const int channels = source.channels();
                if (channels == 3 && (matrix[6] != 0.0 || matrix[7] != 0.0))
                {
#if CVH_DETAIL_HAVE_NEON_KERNEL
                    const auto mode = cpu::dispatch_mode();
                    if ((mode == cpu::DispatchMode::Auto || mode == cpu::DispatchMode::NeonOnly) &&
                        source.size[1] >= 3 && cpu::neon_runtime_available())
                    {
                        if (perspective_linear_c3_row<false, true>(
                                source, output, destination.size[1], row, matrix, border_type, border_value))
                        {
                            cpu::set_last_dispatch_tag(cpu::DispatchTag::NEON);
                            cpu::set_last_kernel_route("perspective:xy=scalar;sample=c3_neon;edge=scalar");
                        }
                        else if (cpu::last_dispatch_tag() == cpu::DispatchTag::Scalar)
                            cpu::set_last_kernel_route("perspective:xy=scalar;sample=c3_table");
                        continue;
                    }
#endif
#if CVH_DETAIL_HAVE_AVX2_KERNEL
                    const auto mode = cpu::dispatch_mode();
                    if ((mode == cpu::DispatchMode::Auto || mode == cpu::DispatchMode::Avx2Only) &&
                        destination.size[1] >= 4 && source.size[1] >= 3 &&
                        source.size[1] <= 32767 && source.size[0] <= 32767 &&
                        cpu::avx2_fma_runtime_available())
                    {
                        cpu::set_last_dispatch_tag(cpu::DispatchTag::AVX2);
                        cpu::set_last_kernel_route("perspective:xy4=avx2;sample=c3_table;edge=scalar");
                        perspective_linear_c3_row_avx2(
                            source, output, destination.size[1], row, matrix, border_type, border_value);
                        continue;
                    }
#endif
#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SSE2
                    if (cpu::opencv_ui_allowed())
                    {
                        cpu::set_last_dispatch_tag(cpu::DispatchTag::OpenCVUI);
                        cpu::set_last_kernel_route("perspective:xy=ui;sample=c3_table");
                        perspective_linear_c3_row<true>(
                            source, output, destination.size[1], row, matrix, border_type, border_value);
                        continue;
                    }
#endif
                    cpu::set_last_kernel_route("perspective:xy=scalar;sample=c3_table");
                    perspective_linear_c3_row<false>(
                        source, output, destination.size[1], row, matrix, border_type, border_value);
                    continue;
                }
                int coordinates[block_size * 2];
                ushort fractions[block_size];
                for (int block_start = 0;
                     block_start < destination.size[1];
                     block_start += block_size)
                {
                    const int count = std::min(
                        block_size,
                        destination.size[1] - block_start);
                    for (int index = 0; index < count; ++index)
                    {
                        const int col = block_start + index;
                        const double denominator =
                            matrix[6] * col +
                            matrix[7] * row +
                            matrix[8];
                        const double reciprocal =
                            denominator != 0.0
                                ? 1.0 / denominator
                                : 0.0;
                        const double source_x =
                            (matrix[0] * col +
                             matrix[1] * row +
                             matrix[2]) *
                            reciprocal;
                        const double source_y =
                            (matrix[3] * col +
                             matrix[4] * row +
                             matrix[5]) *
                            reciprocal;
                        int fraction_x = 0;
                        int fraction_y = 0;
                        perspective_fixed_coordinate(
                            source_x,
                            coordinates[index * 2],
                            fraction_x);
                        perspective_fixed_coordinate(
                            source_y,
                            coordinates[index * 2 + 1],
                            fraction_y);
                        fractions[index] =
                            geometric_pack_linear_fraction(
                                fraction_x,
                                fraction_y);
                    }
                    uchar* block = output + static_cast<size_t>(block_start) * channels;
                    geometric_write_linear_u8_fixed_row(
                        source, block, coordinates, fractions, count, border_type, border_value);
                }
                continue;
            }
        }
        for (int col = 0; col < destination.size[1]; ++col)
        {
            const double denominator =
                matrix[6] * col + matrix[7] * row + matrix[8];
            const double reciprocal =
                denominator != 0.0 ? 1.0 / denominator : 0.0;
            const double source_x =
                (matrix[0] * col + matrix[1] * row + matrix[2]) *
                reciprocal;
            const double source_y =
                (matrix[3] * col + matrix[4] * row + matrix[5]) *
                reciprocal;
            T* pixel =
                output + static_cast<size_t>(col) * source.channels();
            if constexpr (std::is_same<T, uchar>::value)
            {
                if (interpolation == INTER_LINEAR)
                {
                    int integer_x = 0;
                    int integer_y = 0;
                    int fraction_x = 0;
                    int fraction_y = 0;
                    geometric_fixed_linear_coordinate(
                        source_x,
                        integer_x,
                        fraction_x);
                    geometric_fixed_linear_coordinate(
                        source_y,
                        integer_y,
                        fraction_y);
                    geometric_write_linear_u8_fixed(
                        source,
                        pixel,
                        integer_x,
                        integer_y,
                        fraction_x,
                        fraction_y,
                        border_type,
                        border_value);
                    continue;
                }
            }
            geometric_write_coordinate(
                source,
                pixel,
                source_x,
                source_y,
                interpolation,
                border_type,
                border_value,
                true,
                true);
        }
    }
}

}  // namespace detail

inline void warpPerspective(const Mat& src,
                            Mat& dst,
                            const Mat& matrix,
                            Size dsize,
                            int flags = INTER_LINEAR,
                            int borderMode = BORDER_CONSTANT,
                            const Scalar& borderValue = Scalar())
{
    cpu::set_last_dispatch_tag(cpu::DispatchTag::Scalar);
    cpu::set_last_kernel_route("perspective:scalar");
    if (src.empty() || src.dims != 2)
    {
        CV_Error(
            Error::StsBadArg,
            "warpPerspective expects a non-empty 2D source");
    }
    if (dsize.width <= 0 || dsize.height <= 0)
    {
        CV_Error(
            Error::StsBadSize,
            "warpPerspective output size must be positive");
    }
    const int interpolation = flags & INTER_MAX;
    if ((interpolation != INTER_NEAREST &&
         interpolation != INTER_LINEAR) ||
        (flags & ~(INTER_MAX | WARP_INVERSE_MAP)) != 0)
    {
        CV_Error(
            Error::StsBadFlag,
            "warpPerspective supports nearest/linear and inverse-map only");
    }
    const int border_type = detail::normalize_border_type(borderMode);
    if (!detail::is_supported_filter_border(border_type))
    {
        CV_Error(
            Error::StsBadFlag,
            "warpPerspective supports constant, replicate, reflect, and reflect-101 borders");
    }
    if ((src.depth() != CV_8U && src.depth() != CV_32F) ||
        (src.channels() != 1 &&
         src.channels() != 3 &&
         src.channels() != 4))
    {
        CV_Error(
            Error::StsUnsupportedFormat,
            "warpPerspective supports U8/F32 C1/C3/C4 source");
    }

    double values[9] = {};
    detail::read_perspective_matrix(matrix, values);
    if ((flags & WARP_INVERSE_MAP) == 0)
    {
        detail::invert_perspective_matrix(values);
    }
    const Mat source =
        src.data == dst.data ? src.clone() : src;
    dst.create({dsize.height, dsize.width}, source.type());
    if (source.depth() == CV_8U)
    {
        detail::warp_perspective_typed<uchar>(
            source,
            dst,
            values,
            interpolation,
            border_type,
            borderValue);
    }
    else
    {
        detail::warp_perspective_typed<float>(
            source,
            dst,
            values,
            interpolation,
            border_type,
            borderValue);
    }
}

}  // namespace cvh

#endif  // CVH_IMGPROC_WARP_PERSPECTIVE_H
