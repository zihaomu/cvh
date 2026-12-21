#ifndef CVH_IMGPROC_REMAP_H
#define CVH_IMGPROC_REMAP_H

#include "../core/detail/dispatch_control.h"
#include "../core/detail/cpu_features.hpp"
#include "convert_maps.h"
#include "detail/geometric_sampling.hpp"

#include <algorithm>
#include <cfenv>
#include <limits>

namespace cvh {
namespace detail {

inline thread_local const char* g_last_remap_algorithm_path =
    "remap_generic";

inline const char* last_remap_algorithm_path()
{
    return g_last_remap_algorithm_path;
}

// Scale by a power of two before rounding. Arithmetic shifts give the
// floor for negative coordinates, with the low bits encoding the fraction.
// Stop at an out-of-range group and let the original wide conversion handle it.
#if CVH_DETAIL_HAVE_AVX2_KERNEL
CVH_DETAIL_TARGET_AVX2 inline int remap_pack_xy_avx2(
    const float* x, const float* y, int* xy, ushort* fractions, int count)
{
    const auto scale = _mm256_set1_ps(INTER_TAB_SIZE);
    const auto mask = _mm256_set1_epi32(INTER_TAB_SIZE - 1);
    const auto invalid = _mm256_set1_epi32(std::numeric_limits<int>::min());
    int i = 0;
    for (; i <= count - 8; i += 8)
    {
        const auto sx = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i), scale));
        const auto sy = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(y + i), scale));
        const auto bad = _mm256_or_si256(_mm256_cmpeq_epi32(sx, invalid), _mm256_cmpeq_epi32(sy, invalid));
        if (!_mm256_testz_si256(bad, bad))
            break;
        const auto ix = _mm256_srai_epi32(sx, INTER_BITS);
        const auto iy = _mm256_srai_epi32(sy, INTER_BITS);
        const auto lo = _mm256_unpacklo_epi32(ix, iy);
        const auto hi = _mm256_unpackhi_epi32(ix, iy);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(xy + 2 * i),
                            _mm256_permute2x128_si256(lo, hi, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(xy + 2 * i + 8),
                            _mm256_permute2x128_si256(lo, hi, 0x31));
        const auto f = _mm256_or_si256(_mm256_and_si256(sx, mask),
                                       _mm256_slli_epi32(_mm256_and_si256(sy, mask), INTER_BITS));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(fractions + i),
                         _mm_packs_epi32(_mm256_castsi256_si128(f), _mm256_extracti128_si256(f, 1)));
    }
    return i;
}
#endif

#if CVH_DETAIL_HAVE_NEON_KERNEL
inline int remap_pack_xy_neon(
    const float* x, const float* y, int* xy, ushort* fractions, int count)
{
    const auto mask = vdupq_n_s32(INTER_TAB_SIZE - 1);
    const auto limit = vdupq_n_f32(2147483648.0f);
    int i = 0;
    for (; i <= count - 4; i += 4)
    {
        const auto fx = vmulq_n_f32(vld1q_f32(x + i), INTER_TAB_SIZE);
        const auto fy = vmulq_n_f32(vld1q_f32(y + i), INTER_TAB_SIZE);
        if (!vminvq_u32(vandq_u32(vcltq_f32(vabsq_f32(fx), limit), vcltq_f32(vabsq_f32(fy), limit))))
            break;
        const auto sx = vcvtnq_s32_f32(fx);
        const auto sy = vcvtnq_s32_f32(fy);
        const int32x4x2_t pair = {{vshrq_n_s32(sx, INTER_BITS), vshrq_n_s32(sy, INTER_BITS)}};
        vst2q_s32(xy + 2 * i, pair);
        const auto f = vorrq_s32(vandq_s32(sx, mask), vshlq_n_s32(vandq_s32(sy, mask), INTER_BITS));
        vst1_u16(fractions + i, vmovn_u32(vreinterpretq_u32_s32(f)));
    }
    return i;
}
#endif

template<typename T>
inline void remap_typed(const Mat& source,
                        Mat& destination,
                        const Mat& map1,
                        const Mat& map2,
                        int interpolation,
                        int border_type,
                        const Scalar& border_value)
{
    const bool fixed = map1.type() == CV_16SC2;
#if CVH_DETAIL_HAVE_AVX2_KERNEL || CVH_DETAIL_HAVE_NEON_KERNEL
    const auto mode = cpu::dispatch_mode();
#if CVH_DETAIL_HAVE_AVX2_KERNEL
    const bool pack_xy = (mode == cpu::DispatchMode::Auto || mode == cpu::DispatchMode::Avx2Only)
                         && cpu::avx2_fma_runtime_available();
#else
    const bool pack_xy = (mode == cpu::DispatchMode::Auto || mode == cpu::DispatchMode::NeonOnly)
                         && cpu::neon_runtime_available() && std::fegetround() == FE_TONEAREST;
#endif
#endif
    for (int row = 0; row < map1.size[0]; ++row)
    {
        T* output = reinterpret_cast<T*>(
            destination.data +
            static_cast<size_t>(row) * destination.step(0));
        const short* fixed_coordinates =
            fixed
                ? reinterpret_cast<const short*>(
                      map1.data +
                      static_cast<size_t>(row) * map1.step(0))
                : nullptr;
        const ushort* fixed_fractions =
            fixed && !map2.empty()
                ? reinterpret_cast<const ushort*>(
                      map2.data +
                      static_cast<size_t>(row) * map2.step(0))
                : nullptr;
        const float* float_map1 =
            !fixed
                ? reinterpret_cast<const float*>(
                      map1.data +
                      static_cast<size_t>(row) * map1.step(0))
                : nullptr;
        const float* float_map2 =
            !fixed && map1.type() == CV_32FC1
                ? reinterpret_cast<const float*>(
                      map2.data +
                      static_cast<size_t>(row) * map2.step(0))
                : nullptr;
        if constexpr (std::is_same<T, uchar>::value)
        {
            if (fixed && interpolation == INTER_LINEAR &&
                fixed_fractions)
            {
                g_last_remap_algorithm_path =
                    "remap_fixed_contiguous_blocks";
                constexpr int block_size = 64;
                for (int block_start = 0;
                     block_start < map1.size[1];
                     block_start += block_size)
                {
                    const int count = std::min(
                        block_size,
                        map1.size[1] - block_start);
                    geometric_write_linear_u8_fixed_row(
                        source,
                        output +
                            static_cast<size_t>(block_start) *
                                source.channels(),
                        fixed_coordinates + block_start * 2,
                        fixed_fractions + block_start,
                        count,
                        border_type,
                        border_value);
                }
                continue;
            }
            if (!fixed && interpolation == INTER_LINEAR)
            {
                g_last_remap_algorithm_path =
                    "remap_float_fixed_blocks";
                constexpr int block_size = 64;
                int coordinates[block_size * 2];
                ushort fractions[block_size];
                for (int block_start = 0;
                     block_start < map1.size[1];
                     block_start += block_size)
                {
                    const int count = std::min(
                        block_size,
                        map1.size[1] - block_start);
                    int index = 0;
#if CVH_DETAIL_HAVE_AVX2_KERNEL || CVH_DETAIL_HAVE_NEON_KERNEL
                    if (float_map2 && pack_xy)
                    {
#if CVH_DETAIL_HAVE_AVX2_KERNEL
                        index = remap_pack_xy_avx2(float_map1 + block_start, float_map2 + block_start,
                                                   coordinates, fractions, count);
                        if (index)
                            cpu::set_last_dispatch_tag(cpu::DispatchTag::AVX2);
#else
                        index = remap_pack_xy_neon(float_map1 + block_start, float_map2 + block_start,
                                                   coordinates, fractions, count);
                        if (index)
                            cpu::set_last_dispatch_tag(cpu::DispatchTag::NEON);
#endif
                        if (index)
                            cpu::set_last_kernel_route("remap:xy=vector;sample=fixed;tail=scalar");
                    }
#endif
                    for (; index < count; ++index)
                    {
                        const int col = block_start + index;
                        const double source_x =
                            map1.type() == CV_32FC2
                                ? float_map1[col * 2]
                                : float_map1[col];
                        const double source_y =
                            map1.type() == CV_32FC2
                                ? float_map1[col * 2 + 1]
                                : float_map2[col];
                        int fraction_x = 0;
                        int fraction_y = 0;
                        geometric_fixed_linear_coordinate(
                            source_x,
                            coordinates[index * 2],
                            fraction_x);
                        geometric_fixed_linear_coordinate(
                            source_y,
                            coordinates[index * 2 + 1],
                            fraction_y);
                        fractions[index] =
                            geometric_pack_linear_fraction(
                                fraction_x,
                                fraction_y);
                    }
                    geometric_write_linear_u8_fixed_row(
                        source,
                        output +
                            static_cast<size_t>(block_start) *
                                source.channels(),
                        coordinates,
                        fractions,
                        count,
                        border_type,
                        border_value);
                }
                continue;
            }
        }
        for (int col = 0; col < map1.size[1]; ++col)
        {
            T* pixel =
                output + static_cast<size_t>(col) * source.channels();
            if (fixed)
            {
                const int integer_x =
                    fixed_coordinates[col * 2];
                const int integer_y =
                    fixed_coordinates[col * 2 + 1];
                const ushort fraction = !fixed_fractions
                    ? 0
                    : static_cast<ushort>(
                          fixed_fractions[col] &
                          (INTER_TAB_SIZE2 - 1));
                const int fraction_x =
                    fraction & (INTER_TAB_SIZE - 1);
                const int fraction_y =
                    fraction >> INTER_BITS;
                if (interpolation == INTER_NEAREST)
                {
                    geometric_write_nearest(
                        source,
                        pixel,
                        integer_x +
                            (fraction_x >= INTER_TAB_SIZE / 2),
                        integer_y +
                            (fraction_y >= INTER_TAB_SIZE / 2),
                        border_type,
                        border_value);
                }
                else
                {
                    if constexpr (std::is_same<T, uchar>::value)
                    {
                        geometric_write_linear_u8_fixed(
                            source,
                            pixel,
                            integer_x,
                            integer_y,
                            fraction_x,
                            fraction_y,
                            border_type,
                            border_value);
                    }
                    else
                    {
                        geometric_write_linear(
                            source,
                            pixel,
                            integer_x,
                            integer_y,
                            static_cast<double>(fraction_x) /
                                INTER_TAB_SIZE,
                            static_cast<double>(fraction_y) /
                                INTER_TAB_SIZE,
                            border_type,
                            border_value);
                    }
                }
                continue;
            }

            const double source_x =
                map1.type() == CV_32FC2
                    ? float_map1[col * 2]
                    : float_map1[col];
            const double source_y =
                map1.type() == CV_32FC2
                    ? float_map1[col * 2 + 1]
                    : float_map2[col];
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

inline void remap(const Mat& src,
                  Mat& dst,
                  const Mat& map1,
                  const Mat& map2,
                  int interpolation,
                  int borderMode = BORDER_CONSTANT,
                  const Scalar& borderValue = Scalar())
{
    cpu::set_last_dispatch_tag(cpu::DispatchTag::Scalar);
    detail::g_last_remap_algorithm_path = "remap_generic";
    cpu::set_last_kernel_route("remap:scalar");
    if (src.empty() || src.dims != 2)
    {
        CV_Error(Error::StsBadArg, "remap expects a non-empty 2D source");
    }
    detail::validate_map_input(map1, map2);
    if (interpolation != INTER_NEAREST &&
        interpolation != INTER_LINEAR)
    {
        CV_Error(
            Error::StsBadFlag,
            "remap supports INTER_NEAREST and INTER_LINEAR only");
    }
    const int border_type = detail::normalize_border_type(borderMode);
    if (!detail::is_supported_filter_border(border_type))
    {
        CV_Error(
            Error::StsBadFlag,
            "remap supports constant, replicate, reflect, and reflect-101 borders");
    }
    if ((src.depth() != CV_8U && src.depth() != CV_32F) ||
        (src.channels() != 1 &&
         src.channels() != 3 &&
         src.channels() != 4))
    {
        CV_Error(
            Error::StsUnsupportedFormat,
            "remap supports U8/F32 C1/C3/C4 source");
    }

    const Mat source =
        src.data == dst.data ? src.clone() : src;
    const Mat first =
        map1.data == dst.data ? map1.clone() : map1;
    const Mat second =
        !map2.empty() && map2.data == dst.data
            ? map2.clone()
            : map2;
    dst.create(
        {first.size[0], first.size[1]},
        source.type());
    if (source.depth() == CV_8U)
    {
        detail::remap_typed<uchar>(
            source,
            dst,
            first,
            second,
            interpolation,
            border_type,
            borderValue);
    }
    else
    {
        detail::remap_typed<float>(
            source,
            dst,
            first,
            second,
            interpolation,
            border_type,
            borderValue);
    }
}

}  // namespace cvh

#endif  // CVH_IMGPROC_REMAP_H
