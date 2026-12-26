#ifndef CVH_IMGPROC_DETAIL_CVTCOLOR_RGB_GRAY_HPP
#define CVH_IMGPROC_DETAIL_CVTCOLOR_RGB_GRAY_HPP

#include "fastpath_common.hpp"
#include "../../core/detail/cpu_features.hpp"
#include "cvtcolor_yuv_ui.hpp"

namespace cvh
{
namespace detail
{

namespace cvtcolor_rgb_gray_fastpath
{
inline void cvtcolor_bgr2gray_u8(const uchar* src_data,
                          std::size_t src_step,
                          uchar* dst_data,
                          std::size_t dst_step,
                          int rows,
                          int cols)
{
    // Integer coefficients matching BT.601 luminance conversion.
    constexpr int kB = 7471;
    constexpr int kG = 38470;
    constexpr int kR = 19595;
    constexpr int kRound = 1 << 15;

    const bool do_parallel = should_parallelize_cvtcolor(rows, cols, 3);
    parallel_for_index_if(do_parallel, rows, [&](int y) {
        const uchar* src_row = src_data + static_cast<std::size_t>(y) * src_step;
        uchar* dst_row = dst_data + static_cast<std::size_t>(y) * dst_step;

        int x = 0;
        for (; x + 3 < cols; x += 4)
        {
            const int sx0 = x * 3;
            const int sx1 = sx0 + 3;
            const int sx2 = sx1 + 3;
            const int sx3 = sx2 + 3;

            dst_row[x + 0] = static_cast<uchar>((kB * src_row[sx0 + 0] + kG * src_row[sx0 + 1] + kR * src_row[sx0 + 2] + kRound) >> 16);
            dst_row[x + 1] = static_cast<uchar>((kB * src_row[sx1 + 0] + kG * src_row[sx1 + 1] + kR * src_row[sx1 + 2] + kRound) >> 16);
            dst_row[x + 2] = static_cast<uchar>((kB * src_row[sx2 + 0] + kG * src_row[sx2 + 1] + kR * src_row[sx2 + 2] + kRound) >> 16);
            dst_row[x + 3] = static_cast<uchar>((kB * src_row[sx3 + 0] + kG * src_row[sx3 + 1] + kR * src_row[sx3 + 2] + kRound) >> 16);
        }
        for (; x < cols; ++x)
        {
            const int sx = x * 3;
            dst_row[x] = static_cast<uchar>((kB * src_row[sx + 0] + kG * src_row[sx + 1] + kR * src_row[sx + 2] + kRound) >> 16);
        }
    });
}

inline void cvtcolor_gray2bgr_u8(const uchar* src_data,
                          std::size_t src_step,
                          uchar* dst_data,
                          std::size_t dst_step,
                          int rows,
                          int cols)
{
    const bool do_parallel = should_parallelize_cvtcolor(rows, cols, 1);
    parallel_for_index_if(do_parallel, rows, [&](int y) {
        const uchar* src_row = src_data + static_cast<std::size_t>(y) * src_step;
        uchar* dst_row = dst_data + static_cast<std::size_t>(y) * dst_step;

        int x = 0;
        for (; x + 7 < cols; x += 8)
        {
            const int dx = x * 3;
            const uchar g0 = src_row[x + 0];
            const uchar g1 = src_row[x + 1];
            const uchar g2 = src_row[x + 2];
            const uchar g3 = src_row[x + 3];
            const uchar g4 = src_row[x + 4];
            const uchar g5 = src_row[x + 5];
            const uchar g6 = src_row[x + 6];
            const uchar g7 = src_row[x + 7];

            dst_row[dx + 0] = g0; dst_row[dx + 1] = g0; dst_row[dx + 2] = g0;
            dst_row[dx + 3] = g1; dst_row[dx + 4] = g1; dst_row[dx + 5] = g1;
            dst_row[dx + 6] = g2; dst_row[dx + 7] = g2; dst_row[dx + 8] = g2;
            dst_row[dx + 9] = g3; dst_row[dx + 10] = g3; dst_row[dx + 11] = g3;
            dst_row[dx + 12] = g4; dst_row[dx + 13] = g4; dst_row[dx + 14] = g4;
            dst_row[dx + 15] = g5; dst_row[dx + 16] = g5; dst_row[dx + 17] = g5;
            dst_row[dx + 18] = g6; dst_row[dx + 19] = g6; dst_row[dx + 20] = g6;
            dst_row[dx + 21] = g7; dst_row[dx + 22] = g7; dst_row[dx + 23] = g7;
        }
        for (; x < cols; ++x)
        {
            const uchar g = src_row[x];
            const int dx = x * 3;
            dst_row[dx + 0] = g;
            dst_row[dx + 1] = g;
            dst_row[dx + 2] = g;
        }
    });
}

template <typename T>
inline void cvtcolor_gray_to_4ch_alpha(const uchar* src_data,
                                std::size_t src_step,
                                uchar* dst_data,
                                std::size_t dst_step,
                                int rows,
                                int cols,
                                T alpha)
{
    const bool do_parallel = should_parallelize_cvtcolor(rows, cols, 1);
    parallel_for_index_if(do_parallel, rows, [&](int y) {
        const T* src_row = reinterpret_cast<const T*>(src_data + static_cast<std::size_t>(y) * src_step);
        T* dst_row = reinterpret_cast<T*>(dst_data + static_cast<std::size_t>(y) * dst_step);

        for (int x = 0; x < cols; ++x)
        {
            const T g = src_row[x];
            const int dx = x * 4;
            dst_row[dx + 0] = g;
            dst_row[dx + 1] = g;
            dst_row[dx + 2] = g;
            dst_row[dx + 3] = alpha;
        }
    });
}

inline void cvtcolor_4ch_to_gray_u8(const uchar* src_data,
                             std::size_t src_step,
                             uchar* dst_data,
                             std::size_t dst_step,
                             int rows,
                             int cols,
                             bool rgba_order)
{
    constexpr int kB = 7471;
    constexpr int kG = 38470;
    constexpr int kR = 19595;
    constexpr int kRound = 1 << 15;

    const bool do_parallel = should_parallelize_cvtcolor(rows, cols, 4);
    parallel_for_index_if(do_parallel, rows, [&](int y) {
        const uchar* src_row = src_data + static_cast<std::size_t>(y) * src_step;
        uchar* dst_row = dst_data + static_cast<std::size_t>(y) * dst_step;

        int x = 0;
        for (; x + 3 < cols; x += 4)
        {
            const int sx0 = x * 4;
            const int sx1 = sx0 + 4;
            const int sx2 = sx1 + 4;
            const int sx3 = sx2 + 4;

            dst_row[x + 0] = static_cast<uchar>((kB * src_row[sx0 + (rgba_order ? 2 : 0)] + kG * src_row[sx0 + 1] + kR * src_row[sx0 + (rgba_order ? 0 : 2)] + kRound) >> 16);
            dst_row[x + 1] = static_cast<uchar>((kB * src_row[sx1 + (rgba_order ? 2 : 0)] + kG * src_row[sx1 + 1] + kR * src_row[sx1 + (rgba_order ? 0 : 2)] + kRound) >> 16);
            dst_row[x + 2] = static_cast<uchar>((kB * src_row[sx2 + (rgba_order ? 2 : 0)] + kG * src_row[sx2 + 1] + kR * src_row[sx2 + (rgba_order ? 0 : 2)] + kRound) >> 16);
            dst_row[x + 3] = static_cast<uchar>((kB * src_row[sx3 + (rgba_order ? 2 : 0)] + kG * src_row[sx3 + 1] + kR * src_row[sx3 + (rgba_order ? 0 : 2)] + kRound) >> 16);
        }
        for (; x < cols; ++x)
        {
            const int sx = x * 4;
            dst_row[x] = static_cast<uchar>((kB * src_row[sx + (rgba_order ? 2 : 0)] + kG * src_row[sx + 1] + kR * src_row[sx + (rgba_order ? 0 : 2)] + kRound) >> 16);
        }
    });
}

inline void cvtcolor_4ch_to_gray_f32(const uchar* src_data,
                              std::size_t src_step,
                              uchar* dst_data,
                              std::size_t dst_step,
                              int rows,
                              int cols,
                              bool rgba_order)
{
    const bool do_parallel = should_parallelize_cvtcolor(rows, cols, 4);
    parallel_for_index_if(do_parallel, rows, [&](int y) {
        const float* src_row = reinterpret_cast<const float*>(src_data + static_cast<std::size_t>(y) * src_step);
        float* dst_row = reinterpret_cast<float*>(dst_data + static_cast<std::size_t>(y) * dst_step);

        int x = 0;
        for (; x + 3 < cols; x += 4)
        {
            const int sx0 = x * 4;
            const int sx1 = sx0 + 4;
            const int sx2 = sx1 + 4;
            const int sx3 = sx2 + 4;

            dst_row[x + 0] = 0.114f * src_row[sx0 + (rgba_order ? 2 : 0)] + 0.587f * src_row[sx0 + 1] + 0.299f * src_row[sx0 + (rgba_order ? 0 : 2)];
            dst_row[x + 1] = 0.114f * src_row[sx1 + (rgba_order ? 2 : 0)] + 0.587f * src_row[sx1 + 1] + 0.299f * src_row[sx1 + (rgba_order ? 0 : 2)];
            dst_row[x + 2] = 0.114f * src_row[sx2 + (rgba_order ? 2 : 0)] + 0.587f * src_row[sx2 + 1] + 0.299f * src_row[sx2 + (rgba_order ? 0 : 2)];
            dst_row[x + 3] = 0.114f * src_row[sx3 + (rgba_order ? 2 : 0)] + 0.587f * src_row[sx3 + 1] + 0.299f * src_row[sx3 + (rgba_order ? 0 : 2)];
        }
        for (; x < cols; ++x)
        {
            const int sx = x * 4;
            dst_row[x] = 0.114f * src_row[sx + (rgba_order ? 2 : 0)] + 0.587f * src_row[sx + 1] + 0.299f * src_row[sx + (rgba_order ? 0 : 2)];
        }
    });
}

#if CVH_DETAIL_HAVE_AVX2_KERNEL
CVH_DETAIL_TARGET_AVX2 inline int swap_rb_f32_avx2(const float* src, float* dst, int cols)
{
    int x = 0;
    for (; x <= cols - 8; x += 8, src += 24, dst += 24)
    {
        // Read all eight pixels before writing any of them (in-place swap).
        const __m256 a = _mm256_loadu_ps(src);
        const __m256 b = _mm256_loadu_ps(src + 8);
        const __m256 c = _mm256_loadu_ps(src + 16);
        // Pixels 2 and 5 straddle registers. Align R2 and B5 with B2 and R5
        // in lanes 6 and 1, then exchange those channels across registers.
        const __m256 mid = _mm256_permutevar8x32_ps(b, _mm256_setr_epi32(6,7,2,3,4,5,0,1));
        const __m256 left = _mm256_blend_ps(a, mid, 0x40);
        const __m256 right = _mm256_blend_ps(c, mid, 0x02);
        const __m256 center = _mm256_blend_ps(mid, _mm256_blend_ps(a, c, 0x02), 0x42);
        _mm256_storeu_ps(dst, _mm256_permutevar8x32_ps(left, _mm256_setr_epi32(2,1,0,5,4,3,6,7)));
        _mm256_storeu_ps(dst + 8, _mm256_permutevar8x32_ps(center, _mm256_setr_epi32(6,3,2,7,0,5,4,1)));
        _mm256_storeu_ps(dst + 16, _mm256_permutevar8x32_ps(right, _mm256_setr_epi32(0,1,4,3,2,7,6,5)));
    }
    return x;
}

template<int Outputs>
CVH_DETAIL_TARGET_AVX2 inline int reorder_u8(const uchar* src, uchar* dst, int cols, bool swap_rb)
{
    // Each lane shuffles either five RGB pixels or four RGBA pixels.
    // Preserve byte 15 in RGB so the next group can also be read in place.
    constexpr int pixels = Outputs == 3 ? 5 : 4;
    const auto order = Outputs == 3
        ? _mm_setr_epi8(2,1,0, 5,4,3, 8,7,6, 11,10,9, 14,13,12, 15)
        : swap_rb ? _mm_setr_epi8(2,1,0,-1, 5,4,3,-1, 8,7,6,-1, 11,10,9,-1)
                  : _mm_setr_epi8(0,1,2,-1, 3,4,5,-1, 6,7,8,-1, 9,10,11,-1);
    const auto mask = _mm256_broadcastsi128_si256(order);
    int x = 0;
    // The second 16-byte load also stays within the logical source row.
    for (; x <= cols - pixels - 6; x += 2 * pixels, src += 6 * pixels, dst += 2 * pixels * Outputs)
    {
        const auto data = _mm256_loadu2_m128i(
            reinterpret_cast<const __m128i*>(src + 3 * pixels),
            reinterpret_cast<const __m128i*>(src));
        auto shuffled = _mm256_shuffle_epi8(data, mask);
        if constexpr (Outputs == 4)
            shuffled = _mm256_or_si256(shuffled, _mm256_set1_epi32(static_cast<int>(0xff000000u)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm256_castsi256_si128(shuffled));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + pixels * Outputs),
                         _mm256_extracti128_si256(shuffled, 1));
    }
    return x;
}
#endif

template<typename T, int Outputs>
inline void reorder_three(const Mat& src, Mat& dst, bool swap_rb, T alpha)
{
    const int rows = src.size[0], cols = src.size[1];
#if CVH_DETAIL_HAVE_OPENCV_UI
    const bool f32_swap = std::is_same_v<T, float> && Outputs == 3 && swap_rb;
    const auto mode = cpu::dispatch_mode();
    const bool use_avx2 = ((std::is_same_v<T, uchar> && cols >= 32) || (f32_swap && cols >= 8)) &&
        (mode == cpu::DispatchMode::Auto || mode == cpu::DispatchMode::Avx2Only) &&
        cpu::avx2_fma_runtime_available();
    const bool use_ui = f32_swap && !use_avx2 && cols >= 4 &&
        (mode == cpu::DispatchMode::Auto || mode == cpu::DispatchMode::OpenCVUIOnly);
    if (use_avx2)
    {
        cpu::set_last_dispatch_tag(cpu::DispatchTag::AVX2);
        cpu::set_last_kernel_route("cvtcolor_packed:reorder=avx2;tail=scalar");
    }
    else if (use_ui)
    {
        cpu::set_last_dispatch_tag(cpu::DispatchTag::OpenCVUI);
        cpu::set_last_kernel_route("cvtcolor_packed:reorder=opencv_ui;tail=scalar");
    }
#endif
    parallel_for_index_if(should_parallelize_cvtcolor(rows, cols, 3), rows, [&](int y) {
        const T* in = reinterpret_cast<const T*>(src.data + y * src.step(0));
        T* out = reinterpret_cast<T*>(dst.data + y * dst.step(0));
        int x = 0;
#if CVH_DETAIL_HAVE_AVX2_KERNEL
        if (use_avx2)
        {
            if constexpr (std::is_same_v<T, uchar>)
                x = reorder_u8<Outputs>(in, out, cols, swap_rb);
            else
                x = swap_rb_f32_avx2(in, out, cols);
            in += size_t(x) * 3;
            out += size_t(x) * Outputs;
        }
#endif
#if CVH_DETAIL_HAVE_OPENCV_UI
        if constexpr (std::is_same_v<T, float> && Outputs == 3)
        {
            if (use_ui)
            {
                for (; x <= cols - 4; x += 4, in += 12, out += 12)
                {
                    cv::v_float32x4 b, g, r;
                    cv::v_load_deinterleave(in, b, g, r);
                    cv::v_store_interleave(out, r, g, b);
                }
            }
        }
#endif
        for (; x < cols; ++x, in += 3, out += Outputs)
        {
            const T last = in[swap_rb ? 0 : 2];
            out[0] = in[swap_rb ? 2 : 0];
            out[1] = in[1];
            out[2] = last;
            if constexpr (Outputs == 4)
                out[3] = alpha;
        }
    });
}

template <typename T>
inline void cvtcolor_4ch_to_3ch_drop_alpha(const uchar* src_data,
                                    std::size_t src_step,
                                    uchar* dst_data,
                                    std::size_t dst_step,
                                    int rows,
                                    int cols,
                                    bool swap_rb)
{
    const bool do_parallel = should_parallelize_cvtcolor(rows, cols, 4);
    parallel_for_index_if(do_parallel, rows, [&](int y) {
        const T* src_row = reinterpret_cast<const T*>(src_data + static_cast<std::size_t>(y) * src_step);
        T* dst_row = reinterpret_cast<T*>(dst_data + static_cast<std::size_t>(y) * dst_step);

        int x = 0;
        for (; x + 3 < cols; x += 4)
        {
            for (int i = 0; i < 4; ++i)
            {
                const int sx = (x + i) * 4;
                const int dx = (x + i) * 3;
                dst_row[dx + 0] = src_row[sx + (swap_rb ? 2 : 0)];
                dst_row[dx + 1] = src_row[sx + 1];
                dst_row[dx + 2] = src_row[sx + (swap_rb ? 0 : 2)];
            }
        }
        for (; x < cols; ++x)
        {
            const int sx = x * 4;
            const int dx = x * 3;
            dst_row[dx + 0] = src_row[sx + (swap_rb ? 2 : 0)];
            dst_row[dx + 1] = src_row[sx + 1];
            dst_row[dx + 2] = src_row[sx + (swap_rb ? 0 : 2)];
        }
    });
}

template <typename T>
inline void cvtcolor_swap_rb_4ch(const uchar* src_data,
                          std::size_t src_step,
                          uchar* dst_data,
                          std::size_t dst_step,
                          int rows,
                          int cols)
{
    const bool do_parallel = should_parallelize_cvtcolor(rows, cols, 4);
    parallel_for_index_if(do_parallel, rows, [&](int y) {
        const T* src_row = reinterpret_cast<const T*>(src_data + static_cast<std::size_t>(y) * src_step);
        T* dst_row = reinterpret_cast<T*>(dst_data + static_cast<std::size_t>(y) * dst_step);

        int x = 0;
        for (; x + 3 < cols; x += 4)
        {
            for (int i = 0; i < 4; ++i)
            {
                const int sx = (x + i) * 4;
                dst_row[sx + 0] = src_row[sx + 2];
                dst_row[sx + 1] = src_row[sx + 1];
                dst_row[sx + 2] = src_row[sx + 0];
                dst_row[sx + 3] = src_row[sx + 3];
            }
        }
        for (; x < cols; ++x)
        {
            const int sx = x * 4;
            dst_row[sx + 0] = src_row[sx + 2];
            dst_row[sx + 1] = src_row[sx + 1];
            dst_row[sx + 2] = src_row[sx + 0];
            dst_row[sx + 3] = src_row[sx + 3];
        }
    });
}

template <typename T>
inline void cvtcolor_3ch_to_yuv(const uchar* src_data,
                         std::size_t src_step,
                         uchar* dst_data,
                         std::size_t dst_step,
                         int rows,
                         int cols,
                         bool rgb_order)
{
    const bool use_ui = std::is_same_v<T, uchar> && yuv_ui::enabled(cols);
    if (use_ui)
    {
        cpu::set_last_dispatch_tag(cpu::DispatchTag::OpenCVUI);
        cpu::set_last_kernel_route("cvtcolor_yuv444:encode=opencv_ui;tail=scalar");
    }
    const bool do_parallel = should_parallelize_cvtcolor(rows, cols, 3);
    const float delta = std::is_same_v<T, uchar> ? 128.0f : 0.5f;
    parallel_for_index_if(do_parallel, rows, [&](int y) {
        const T* src_row = reinterpret_cast<const T*>(src_data + static_cast<std::size_t>(y) * src_step);
        T* dst_row = reinterpret_cast<T*>(dst_data + static_cast<std::size_t>(y) * dst_step);

        int x = 0;
#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SSE2
        if constexpr (std::is_same_v<T, uchar>)
        {
            if (use_ui)
                for (; x <= cols - 16; x += 16)
                {
                    yuv_ui::Bytes a, g, b;
                    const auto offset = static_cast<size_t>(x) * 3;
                    cv::v_load_deinterleave(src_row + offset, a, g, b);
                    yuv_ui::transform(dst_row + offset, rgb_order ? b : a, g, rgb_order ? a : b,
                                      false, yuv_ui::encode);
                }
        }
#endif
        for (; x < cols; ++x)
        {
            const int sx = x * 3;
            const float r = static_cast<float>(src_row[sx + (rgb_order ? 0 : 2)]);
            const float g = static_cast<float>(src_row[sx + 1]);
            const float b = static_cast<float>(src_row[sx + (rgb_order ? 2 : 0)]);
            float yy, uu, vv;
#if defined(__FMA__)
            if constexpr (std::is_same_v<T, uchar>)
            {
                // Match the packed path even when implicit contraction is disabled.
                yy = std::fma(b, 0.114f, std::fma(r, 0.299f, g * 0.587f));
                uu = std::fma(b - yy, 0.492f, delta);
                vv = std::fma(r - yy, 0.877f, delta);
            }
            else
#endif
            {
                yy = 0.299f * r + 0.587f * g + 0.114f * b;
                uu = 0.492f * (b - yy) + delta;
                vv = 0.877f * (r - yy) + delta;
            }

            if constexpr (std::is_same_v<T, uchar>)
            {
                dst_row[sx + 0] = saturate_cast<uchar>(yy);
                dst_row[sx + 1] = saturate_cast<uchar>(uu);
                dst_row[sx + 2] = saturate_cast<uchar>(vv);
            }
            else
            {
                dst_row[sx + 0] = yy;
                dst_row[sx + 1] = uu;
                dst_row[sx + 2] = vv;
            }
        }
    });
}

template <typename T>
inline void cvtcolor_yuv_to_3ch(const uchar* src_data,
                         std::size_t src_step,
                         uchar* dst_data,
                         std::size_t dst_step,
                         int rows,
                         int cols,
                         bool rgb_order)
{
#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SSE2
    const bool use_ui = std::is_same_v<T, uchar> && yuv_ui::enabled(cols);
    if (use_ui)
    {
        cpu::set_last_dispatch_tag(cpu::DispatchTag::OpenCVUI);
        cpu::set_last_kernel_route("cvtcolor_yuv444:decode=opencv_ui;tail=scalar");
    }
#endif
    const bool do_parallel = should_parallelize_cvtcolor(rows, cols, 3);
    const float delta = std::is_same_v<T, uchar> ? 128.0f : 0.5f;
    parallel_for_index_if(do_parallel, rows, [&](int y) {
        const T* src_row = reinterpret_cast<const T*>(src_data + static_cast<std::size_t>(y) * src_step);
        T* dst_row = reinterpret_cast<T*>(dst_data + static_cast<std::size_t>(y) * dst_step);

        int x = 0;
#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SSE2
        if constexpr (std::is_same_v<T, uchar>)
        {
            if (use_ui)
                for (; x <= cols - 16; x += 16)
                {
                    yuv_ui::Bytes luma, u, v;
                    cv::v_load_deinterleave(src_row + 3 * x, luma, u, v);
                    yuv_ui::store<false>(dst_row + 3 * x, luma, u, v, rgb_order);
                }
        }
#endif
        for (; x + 3 < cols; x += 4)
        {
            for (int i = 0; i < 4; ++i)
            {
                const int sx = (x + i) * 3;
                const float yy = static_cast<float>(src_row[sx + 0]);
                const float uu = static_cast<float>(src_row[sx + 1]) - delta;
                const float vv = static_cast<float>(src_row[sx + 2]) - delta;
                const float b = yy + 2.032f * uu;
                const float g = yy - 0.395f * uu - 0.581f * vv;
                const float r = yy + 1.140f * vv;

                if constexpr (std::is_same_v<T, uchar>)
                {
                    dst_row[sx + (rgb_order ? 0 : 2)] = saturate_cast<uchar>(r);
                    dst_row[sx + 1] = saturate_cast<uchar>(g);
                    dst_row[sx + (rgb_order ? 2 : 0)] = saturate_cast<uchar>(b);
                }
                else
                {
                    dst_row[sx + (rgb_order ? 0 : 2)] = r;
                    dst_row[sx + 1] = g;
                    dst_row[sx + (rgb_order ? 2 : 0)] = b;
                }
            }
        }
        for (; x < cols; ++x)
        {
            const int sx = x * 3;
            const float yy = static_cast<float>(src_row[sx + 0]);
            const float uu = static_cast<float>(src_row[sx + 1]) - delta;
            const float vv = static_cast<float>(src_row[sx + 2]) - delta;
            const float b = yy + 2.032f * uu;
            const float g = yy - 0.395f * uu - 0.581f * vv;
            const float r = yy + 1.140f * vv;

            if constexpr (std::is_same_v<T, uchar>)
            {
                dst_row[sx + (rgb_order ? 0 : 2)] = saturate_cast<uchar>(r);
                dst_row[sx + 1] = saturate_cast<uchar>(g);
                dst_row[sx + (rgb_order ? 2 : 0)] = saturate_cast<uchar>(b);
            }
            else
            {
                dst_row[sx + (rgb_order ? 0 : 2)] = r;
                dst_row[sx + 1] = g;
                dst_row[sx + (rgb_order ? 2 : 0)] = b;
            }
        }
    });
}

inline void cvtcolor_bgr2gray_f32(const uchar* src_data,
                           std::size_t src_step,
                           uchar* dst_data,
                           std::size_t dst_step,
                           int rows,
                           int cols)
{
    const bool do_parallel = should_parallelize_cvtcolor(rows, cols, 3);
    parallel_for_index_if(do_parallel, rows, [&](int y) {
        const float* src_row = reinterpret_cast<const float*>(src_data + static_cast<std::size_t>(y) * src_step);
        float* dst_row = reinterpret_cast<float*>(dst_data + static_cast<std::size_t>(y) * dst_step);

        int x = 0;
        for (; x + 3 < cols; x += 4)
        {
            const int sx0 = x * 3;
            const int sx1 = sx0 + 3;
            const int sx2 = sx1 + 3;
            const int sx3 = sx2 + 3;

            dst_row[x + 0] = 0.114f * src_row[sx0 + 0] + 0.587f * src_row[sx0 + 1] + 0.299f * src_row[sx0 + 2];
            dst_row[x + 1] = 0.114f * src_row[sx1 + 0] + 0.587f * src_row[sx1 + 1] + 0.299f * src_row[sx1 + 2];
            dst_row[x + 2] = 0.114f * src_row[sx2 + 0] + 0.587f * src_row[sx2 + 1] + 0.299f * src_row[sx2 + 2];
            dst_row[x + 3] = 0.114f * src_row[sx3 + 0] + 0.587f * src_row[sx3 + 1] + 0.299f * src_row[sx3 + 2];
        }
        for (; x < cols; ++x)
        {
            const int sx = x * 3;
            dst_row[x] = 0.114f * src_row[sx + 0] + 0.587f * src_row[sx + 1] + 0.299f * src_row[sx + 2];
        }
    });
}

inline void cvtcolor_gray2bgr_f32(const uchar* src_data,
                           std::size_t src_step,
                           uchar* dst_data,
                           std::size_t dst_step,
                           int rows,
                           int cols)
{
    const bool do_parallel = should_parallelize_cvtcolor(rows, cols, 1);
    parallel_for_index_if(do_parallel, rows, [&](int y) {
        const float* src_row = reinterpret_cast<const float*>(src_data + static_cast<std::size_t>(y) * src_step);
        float* dst_row = reinterpret_cast<float*>(dst_data + static_cast<std::size_t>(y) * dst_step);

        int x = 0;
        for (; x + 3 < cols; x += 4)
        {
            const float g0 = src_row[x + 0];
            const float g1 = src_row[x + 1];
            const float g2 = src_row[x + 2];
            const float g3 = src_row[x + 3];
            const int dx = x * 3;

            dst_row[dx + 0] = g0; dst_row[dx + 1] = g0; dst_row[dx + 2] = g0;
            dst_row[dx + 3] = g1; dst_row[dx + 4] = g1; dst_row[dx + 5] = g1;
            dst_row[dx + 6] = g2; dst_row[dx + 7] = g2; dst_row[dx + 8] = g2;
            dst_row[dx + 9] = g3; dst_row[dx + 10] = g3; dst_row[dx + 11] = g3;
        }
        for (; x < cols; ++x)
        {
            const float g = src_row[x];
            const int dx = x * 3;
            dst_row[dx + 0] = g;
            dst_row[dx + 1] = g;
            dst_row[dx + 2] = g;
        }
    });
}


inline bool try_cvtcolor_fastpath_u8_rgb_gray(const Mat& src, Mat& dst, int code)
{
    if (src.empty() || src.dims != 2 || src.depth() != CV_8U)
    {
        return false;
    }

    const int rows = src.size[0];
    const int cols = src.size[1];
    const size_t src_step = src.step(0);

    if (code == COLOR_BGR2GRAY)
    {
        if (src.channels() != 3)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_8UC1);
        cvtcolor_bgr2gray_u8(src.data, src_step, dst.data, dst.step(0), rows, cols);
        return true;
    }

    if (code == COLOR_GRAY2BGR)
    {
        if (src.channels() != 1)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_8UC3);
        cvtcolor_gray2bgr_u8(src.data, src_step, dst.data, dst.step(0), rows, cols);
        return true;
    }

    if (code == COLOR_GRAY2BGRA || code == COLOR_GRAY2RGBA)
    {
        if (src.channels() != 1)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_8UC4);
        cvtcolor_gray_to_4ch_alpha<uchar>(src.data, src_step, dst.data, dst.step(0), rows, cols, static_cast<uchar>(255));
        return true;
    }

    if (code == COLOR_BGR2RGB || code == COLOR_RGB2BGR)
    {
        if (src.channels() != 3)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_8UC3);
        reorder_three<uchar, 3>(src, dst, true, 0);
        return true;
    }

    if (code == COLOR_BGR2YUV || code == COLOR_RGB2YUV)
    {
        if (src.channels() != 3)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_8UC3);
        cvtcolor_3ch_to_yuv<uchar>(src.data, src_step, dst.data, dst.step(0), rows, cols, code == COLOR_RGB2YUV);
        return true;
    }

    if (code == COLOR_YUV2BGR || code == COLOR_YUV2RGB)
    {
        if (src.channels() != 3)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_8UC3);
        cvtcolor_yuv_to_3ch<uchar>(src.data, src_step, dst.data, dst.step(0), rows, cols, code == COLOR_YUV2RGB);
        return true;
    }

    if (code == COLOR_BGRA2GRAY || code == COLOR_RGBA2GRAY)
    {
        if (src.channels() != 4)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_8UC1);
        cvtcolor_4ch_to_gray_u8(src.data, src_step, dst.data, dst.step(0), rows, cols, code == COLOR_RGBA2GRAY);
        return true;
    }

    if (code == COLOR_BGR2BGRA ||
        code == COLOR_RGB2RGBA ||
        code == COLOR_BGR2RGBA ||
        code == COLOR_RGB2BGRA)
    {
        const bool swap_rb = (code == COLOR_BGR2RGBA || code == COLOR_RGB2BGRA);
        if (src.channels() != 3)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_8UC4);
        reorder_three<uchar, 4>(src, dst, swap_rb, static_cast<uchar>(255));
        return true;
    }

    if (code == COLOR_BGRA2BGR ||
        code == COLOR_RGBA2RGB ||
        code == COLOR_BGRA2RGB ||
        code == COLOR_RGBA2BGR)
    {
        const bool swap_rb = (code == COLOR_BGRA2RGB || code == COLOR_RGBA2BGR);
        if (src.channels() != 4)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_8UC3);
        cvtcolor_4ch_to_3ch_drop_alpha<uchar>(src.data, src_step, dst.data, dst.step(0), rows, cols, swap_rb);
        return true;
    }

    if (code == COLOR_BGRA2RGBA || code == COLOR_RGBA2BGRA)
    {
        if (src.channels() != 4)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_8UC4);
        cvtcolor_swap_rb_4ch<uchar>(src.data, src_step, dst.data, dst.step(0), rows, cols);
        return true;
    }

    return false;
}

inline bool try_cvtcolor_fastpath_f32_rgb_gray(const Mat& src, Mat& dst, int code)
{
    if (src.empty() || src.dims != 2 || src.depth() != CV_32F)
    {
        return false;
    }

    const int rows = src.size[0];
    const int cols = src.size[1];
    const size_t src_step = src.step(0);

    if (code == COLOR_BGR2GRAY)
    {
        if (src.channels() != 3)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_32FC1);
        cvtcolor_bgr2gray_f32(src.data, src_step, dst.data, dst.step(0), rows, cols);
        return true;
    }

    if (code == COLOR_GRAY2BGR)
    {
        if (src.channels() != 1)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_32FC3);
        cvtcolor_gray2bgr_f32(src.data, src_step, dst.data, dst.step(0), rows, cols);
        return true;
    }

    if (code == COLOR_GRAY2BGRA || code == COLOR_GRAY2RGBA)
    {
        if (src.channels() != 1)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_32FC4);
        cvtcolor_gray_to_4ch_alpha<float>(src.data, src_step, dst.data, dst.step(0), rows, cols, 1.0f);
        return true;
    }

    if (code == COLOR_BGR2RGB || code == COLOR_RGB2BGR)
    {
        if (src.channels() != 3)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_32FC3);
        reorder_three<float, 3>(src, dst, true, 0);
        return true;
    }

    if (code == COLOR_BGR2YUV || code == COLOR_RGB2YUV)
    {
        if (src.channels() != 3)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_32FC3);
        cvtcolor_3ch_to_yuv<float>(src.data, src_step, dst.data, dst.step(0), rows, cols, code == COLOR_RGB2YUV);
        return true;
    }

    if (code == COLOR_YUV2BGR || code == COLOR_YUV2RGB)
    {
        if (src.channels() != 3)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_32FC3);
        cvtcolor_yuv_to_3ch<float>(src.data, src_step, dst.data, dst.step(0), rows, cols, code == COLOR_YUV2RGB);
        return true;
    }

    if (code == COLOR_BGRA2GRAY || code == COLOR_RGBA2GRAY)
    {
        if (src.channels() != 4)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_32FC1);
        cvtcolor_4ch_to_gray_f32(src.data, src_step, dst.data, dst.step(0), rows, cols, code == COLOR_RGBA2GRAY);
        return true;
    }

    if (code == COLOR_BGR2BGRA ||
        code == COLOR_RGB2RGBA ||
        code == COLOR_BGR2RGBA ||
        code == COLOR_RGB2BGRA)
    {
        const bool swap_rb = (code == COLOR_BGR2RGBA || code == COLOR_RGB2BGRA);
        if (src.channels() != 3)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_32FC4);
        reorder_three<float, 4>(src, dst, swap_rb, 1.0f);
        return true;
    }

    if (code == COLOR_BGRA2BGR ||
        code == COLOR_RGBA2RGB ||
        code == COLOR_BGRA2RGB ||
        code == COLOR_RGBA2BGR)
    {
        const bool swap_rb = (code == COLOR_BGRA2RGB || code == COLOR_RGBA2BGR);
        if (src.channels() != 4)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_32FC3);
        cvtcolor_4ch_to_3ch_drop_alpha<float>(src.data, src_step, dst.data, dst.step(0), rows, cols, swap_rb);
        return true;
    }

    if (code == COLOR_BGRA2RGBA || code == COLOR_RGBA2BGRA)
    {
        if (src.channels() != 4)
        {
            return false;
        }

        dst.create(std::vector<int>{rows, cols}, CV_32FC4);
        cvtcolor_swap_rb_4ch<float>(src.data, src_step, dst.data, dst.step(0), rows, cols);
        return true;
    }

    return false;
}

} // namespace cvtcolor_rgb_gray_fastpath
} // namespace detail
} // namespace cvh

#endif // CVH_IMGPROC_DETAIL_CVTCOLOR_RGB_GRAY_HPP
