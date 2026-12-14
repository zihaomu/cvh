#ifndef CVH_IMGPROC_DETAIL_RESIZE_IMPL_HPP
#define CVH_IMGPROC_DETAIL_RESIZE_IMPL_HPP

#include "fastpath_common.hpp"
#include "resize_fixed_u8c3.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

namespace cvh
{
namespace detail
{

namespace resize_fastpath
{
inline std::vector<int> build_x_ofs_nearest(int src_cols, int dst_cols, bool exact)
{
    std::vector<int> x_ofs(static_cast<std::size_t>(dst_cols), 0);
    if (exact)
    {
        const int64_t ifx = ((static_cast<int64_t>(src_cols) << 16) + dst_cols / 2) / dst_cols;
        const int64_t ifx0 = ifx / 2 - (src_cols % 2);
        for (int x = 0; x < dst_cols; ++x)
        {
            const int sx = static_cast<int>((ifx * x + ifx0) >> 16);
            x_ofs[static_cast<std::size_t>(x)] = std::clamp(sx, 0, src_cols - 1);
        }
        return x_ofs;
    }

    for (int x = 0; x < dst_cols; ++x)
    {
        x_ofs[static_cast<std::size_t>(x)] = std::min(src_cols - 1, (x * src_cols) / dst_cols);
    }
    return x_ofs;
}

inline std::vector<int> build_y_ofs_nearest(int src_rows, int dst_rows, bool exact)
{
    std::vector<int> y_ofs(static_cast<std::size_t>(dst_rows), 0);
    if (exact)
    {
        const int64_t ify = ((static_cast<int64_t>(src_rows) << 16) + dst_rows / 2) / dst_rows;
        const int64_t ify0 = ify / 2 - (src_rows % 2);
        for (int y = 0; y < dst_rows; ++y)
        {
            const int sy = static_cast<int>((ify * y + ify0) >> 16);
            y_ofs[static_cast<std::size_t>(y)] = std::clamp(sy, 0, src_rows - 1);
        }
        return y_ofs;
    }

    for (int y = 0; y < dst_rows; ++y)
    {
        y_ofs[static_cast<std::size_t>(y)] = std::min(src_rows - 1, (y * src_rows) / dst_rows);
    }
    return y_ofs;
}

inline void resize_nearest_u8(const uchar* src_data,
                       std::size_t src_step,
                       uchar* dst_data,
                       std::size_t dst_step,
                       int src_rows,
                       int src_cols,
                       int dst_rows,
                       int dst_cols,
                       int channels,
                       bool exact)
{
    const std::vector<int> x_ofs = build_x_ofs_nearest(src_cols, dst_cols, exact);
    const std::vector<int> y_ofs = build_y_ofs_nearest(src_rows, dst_rows, exact);
    const bool do_parallel = should_parallelize_resize(dst_rows, dst_cols, channels);

    parallel_for_index_if(do_parallel, dst_rows, [&](int y) {
        const int sy = y_ofs[static_cast<std::size_t>(y)];
        const uchar* src_row = src_data + static_cast<std::size_t>(sy) * src_step;
        uchar* dst_row = dst_data + static_cast<std::size_t>(y) * dst_step;

        if (channels == 1)
        {
            for (int x = 0; x < dst_cols; ++x)
            {
                dst_row[x] = src_row[x_ofs[static_cast<std::size_t>(x)]];
            }
            return;
        }

        if (channels == 3)
        {
            for (int x = 0; x < dst_cols; ++x)
            {
                const int sx3 = x_ofs[static_cast<std::size_t>(x)] * 3;
                const int dx3 = x * 3;
                dst_row[dx3 + 0] = src_row[sx3 + 0];
                dst_row[dx3 + 1] = src_row[sx3 + 1];
                dst_row[dx3 + 2] = src_row[sx3 + 2];
            }
            return;
        }

        if (channels == 4)
        {
            for (int x = 0; x < dst_cols; ++x)
            {
                const int sx4 = x_ofs[static_cast<std::size_t>(x)] << 2;
                const int dx4 = x << 2;
                dst_row[dx4 + 0] = src_row[sx4 + 0];
                dst_row[dx4 + 1] = src_row[sx4 + 1];
                dst_row[dx4 + 2] = src_row[sx4 + 2];
                dst_row[dx4 + 3] = src_row[sx4 + 3];
            }
            return;
        }

        for (int x = 0; x < dst_cols; ++x)
        {
            const int sx = x_ofs[static_cast<std::size_t>(x)];
            const uchar* src_px = src_row + static_cast<std::size_t>(sx) * channels;
            uchar* dst_px = dst_row + static_cast<std::size_t>(x) * channels;
            std::memcpy(dst_px, src_px, static_cast<std::size_t>(channels));
        }
    });
}

inline void resize_linear_u8(const uchar* src_data,
                      std::size_t src_step,
                      uchar* dst_data,
                      std::size_t dst_step,
                      int src_rows,
                      int src_cols,
                      int dst_rows,
                      int dst_cols,
                      int channels)
{
    const float scale_x = static_cast<float>(src_cols) / static_cast<float>(dst_cols);
    const float scale_y = static_cast<float>(src_rows) / static_cast<float>(dst_rows);

    // The ARM64 OpenCV C4 and C1 enlargement backend truncates the weight of the first
    // sample to seven fractional bits, rounding after each axis (Y then X).
    // Keep these scalar semantics even when SIMD dispatch is disabled.
#if defined(__aarch64__) || defined(_M_ARM64)
    const bool use_q7 = dst_rows >= 8 &&
        ((channels == 4 && src_cols >= 2 && dst_cols >= 2 &&
          (src_cols != 2LL * dst_cols || src_rows != 2LL * dst_rows)) ||
         (channels == 1 && src_cols >= 8 && dst_cols >= src_cols && dst_rows >= src_rows &&
          !(dst_cols == 2LL * src_cols && dst_rows == 2LL * src_rows) &&
          !(dst_cols == 4LL * src_cols && dst_rows == 4LL * src_rows)));
#else
    constexpr bool use_q7 = false;
#endif
    std::vector<int> x0b(static_cast<std::size_t>(dst_cols), 0);
    std::vector<int> x1b(static_cast<std::size_t>(dst_cols), 0);
    std::vector<float> wx(static_cast<std::size_t>(dst_cols), 0.0f);
    for (int x = 0; x < dst_cols; ++x)
    {
        const float fx_src = use_q7
            ? std::fma(static_cast<float>(x), scale_x, 0.5f * scale_x - 0.5f)
            : (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
        const int ix0 = std::clamp(static_cast<int>(std::floor(fx_src)), 0, src_cols - 1);
        const int ix1 = std::min(ix0 + 1, src_cols - 1);
        x0b[static_cast<std::size_t>(x)] = ix0 * channels;
        x1b[static_cast<std::size_t>(x)] = ix1 * channels;
        const float weight = std::max(0.0f, fx_src - static_cast<float>(ix0));
        wx[static_cast<std::size_t>(x)] = use_q7 ? std::ceil(weight * 128.0f) : weight;
    }

    std::vector<int> y0(static_cast<std::size_t>(dst_rows), 0);
    std::vector<int> y1(static_cast<std::size_t>(dst_rows), 0);
    std::vector<float> wy(static_cast<std::size_t>(dst_rows), 0.0f);
    for (int y = 0; y < dst_rows; ++y)
    {
        const float fy_src = use_q7
            ? std::fma(static_cast<float>(y), scale_y, 0.5f * scale_y - 0.5f)
            : (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        const int iy0 = std::clamp(static_cast<int>(std::floor(fy_src)), 0, src_rows - 1);
        const int iy1 = std::min(iy0 + 1, src_rows - 1);
        y0[static_cast<std::size_t>(y)] = iy0;
        y1[static_cast<std::size_t>(y)] = iy1;
        const float weight = std::max(0.0f, fy_src - static_cast<float>(iy0));
        wy[static_cast<std::size_t>(y)] = use_q7 ? std::ceil(weight * 128.0f) : weight;
    }

    const bool do_parallel = should_parallelize_resize(dst_rows, dst_cols, channels);

    parallel_for_index_if(do_parallel, dst_rows, [&](int y) {
        const int iy0 = y0[static_cast<std::size_t>(y)];
        const int iy1 = y1[static_cast<std::size_t>(y)];
        const float wyv = wy[static_cast<std::size_t>(y)];

        const uchar* src_row0 = src_data + static_cast<std::size_t>(iy0) * src_step;
        const uchar* src_row1 = src_data + static_cast<std::size_t>(iy1) * src_step;
        uchar* dst_row = dst_data + static_cast<std::size_t>(y) * dst_step;

        if (use_q7)
        {
            const auto mix = [](int a, int b, int w) {
                return (a * (128 - w) + b * w + 64) >> 7;
            };
            const int v = static_cast<int>(wyv);
            if (channels == 4)
            {
                // Widen four bytes into independent 16-bit fields. The largest
                // weighted sum is 255*128+64, so no carry crosses a field.
                static constexpr std::uint64_t mask = 0x00ff00ff00ff00ffULL;
                const auto load_pixel = [](const uchar* p) {
                    std::uint32_t word;
                    std::memcpy(&word, p, sizeof(word));
                    return (word | (std::uint64_t{word} << 24)) & mask;
                };
                const auto blend = [](std::uint64_t a, std::uint64_t b, int w) {
                    return ((a * (128 - w) + b * w + 0x0040004000400040ULL) >> 7) & mask;
                };
                for (int x = 0; x < dst_cols; ++x)
                {
                    const int l = x0b[x], r = x1b[x];
                    const auto pixel = blend(
                        blend(load_pixel(src_row0 + l), load_pixel(src_row1 + l), v),
                        blend(load_pixel(src_row0 + r), load_pixel(src_row1 + r), v),
                        static_cast<int>(wx[x]));
                    const auto packed = static_cast<std::uint32_t>(pixel | (pixel >> 24));
                    std::memcpy(dst_row + 4 * x, &packed, sizeof(packed));
                }
                return;
            }
            for (int x = 0; x < dst_cols; ++x)
            {
                const int u = static_cast<int>(wx[x]);
                for (int c = 0; c < channels; ++c)
                {
                    const int l = x0b[x] + c, r = x1b[x] + c;
                    dst_row[x * channels + c] = static_cast<uchar>(mix(
                        mix(src_row0[l], src_row1[l], v),
                        mix(src_row0[r], src_row1[r], v), u));
                }
            }
            return;
        }

        if (channels == 1)
        {
            for (int x = 0; x < dst_cols; ++x)
            {
                const int ix0 = x0b[static_cast<std::size_t>(x)];
                const int ix1 = x1b[static_cast<std::size_t>(x)];
                const float wxv = wx[static_cast<std::size_t>(x)];
                const float top = lerp(static_cast<float>(src_row0[ix0]), static_cast<float>(src_row0[ix1]), wxv);
                const float bot = lerp(static_cast<float>(src_row1[ix0]), static_cast<float>(src_row1[ix1]), wxv);
                dst_row[x] = saturate_cast<uchar>(lerp(top, bot, wyv));
            }
            return;
        }

        if (channels == 3)
        {
            for (int x = 0; x < dst_cols; ++x)
            {
                const int ix0 = x0b[static_cast<std::size_t>(x)];
                const int ix1 = x1b[static_cast<std::size_t>(x)];
                const float wxv = wx[static_cast<std::size_t>(x)];
                const int dx3 = x * 3;

                const float top0 = lerp(static_cast<float>(src_row0[ix0 + 0]), static_cast<float>(src_row0[ix1 + 0]), wxv);
                const float top1 = lerp(static_cast<float>(src_row0[ix0 + 1]), static_cast<float>(src_row0[ix1 + 1]), wxv);
                const float top2 = lerp(static_cast<float>(src_row0[ix0 + 2]), static_cast<float>(src_row0[ix1 + 2]), wxv);
                const float bot0 = lerp(static_cast<float>(src_row1[ix0 + 0]), static_cast<float>(src_row1[ix1 + 0]), wxv);
                const float bot1 = lerp(static_cast<float>(src_row1[ix0 + 1]), static_cast<float>(src_row1[ix1 + 1]), wxv);
                const float bot2 = lerp(static_cast<float>(src_row1[ix0 + 2]), static_cast<float>(src_row1[ix1 + 2]), wxv);

                dst_row[dx3 + 0] = saturate_cast<uchar>(lerp(top0, bot0, wyv));
                dst_row[dx3 + 1] = saturate_cast<uchar>(lerp(top1, bot1, wyv));
                dst_row[dx3 + 2] = saturate_cast<uchar>(lerp(top2, bot2, wyv));
            }
            return;
        }

        if (channels == 4)
        {
            for (int x = 0; x < dst_cols; ++x)
            {
                const int ix0 = x0b[static_cast<std::size_t>(x)];
                const int ix1 = x1b[static_cast<std::size_t>(x)];
                const float wxv = wx[static_cast<std::size_t>(x)];
                const int dx4 = x << 2;

                const float top0 = lerp(static_cast<float>(src_row0[ix0 + 0]), static_cast<float>(src_row0[ix1 + 0]), wxv);
                const float top1 = lerp(static_cast<float>(src_row0[ix0 + 1]), static_cast<float>(src_row0[ix1 + 1]), wxv);
                const float top2 = lerp(static_cast<float>(src_row0[ix0 + 2]), static_cast<float>(src_row0[ix1 + 2]), wxv);
                const float top3 = lerp(static_cast<float>(src_row0[ix0 + 3]), static_cast<float>(src_row0[ix1 + 3]), wxv);
                const float bot0 = lerp(static_cast<float>(src_row1[ix0 + 0]), static_cast<float>(src_row1[ix1 + 0]), wxv);
                const float bot1 = lerp(static_cast<float>(src_row1[ix0 + 1]), static_cast<float>(src_row1[ix1 + 1]), wxv);
                const float bot2 = lerp(static_cast<float>(src_row1[ix0 + 2]), static_cast<float>(src_row1[ix1 + 2]), wxv);
                const float bot3 = lerp(static_cast<float>(src_row1[ix0 + 3]), static_cast<float>(src_row1[ix1 + 3]), wxv);

                dst_row[dx4 + 0] = saturate_cast<uchar>(lerp(top0, bot0, wyv));
                dst_row[dx4 + 1] = saturate_cast<uchar>(lerp(top1, bot1, wyv));
                dst_row[dx4 + 2] = saturate_cast<uchar>(lerp(top2, bot2, wyv));
                dst_row[dx4 + 3] = saturate_cast<uchar>(lerp(top3, bot3, wyv));
            }
            return;
        }

        for (int x = 0; x < dst_cols; ++x)
        {
            const int ix0 = x0b[static_cast<std::size_t>(x)];
            const int ix1 = x1b[static_cast<std::size_t>(x)];
            const float wxv = wx[static_cast<std::size_t>(x)];
            uchar* dst_px = dst_row + static_cast<std::size_t>(x) * channels;
            for (int c = 0; c < channels; ++c)
            {
                const float top = lerp(static_cast<float>(src_row0[ix0 + c]), static_cast<float>(src_row0[ix1 + c]), wxv);
                const float bot = lerp(static_cast<float>(src_row1[ix0 + c]), static_cast<float>(src_row1[ix1 + c]), wxv);
                dst_px[c] = saturate_cast<uchar>(lerp(top, bot, wyv));
            }
        }
    });
}

inline bool try_resize_fastpath_u8(const Mat& src, Mat& dst, Size dsize, double fx, double fy, int interpolation)
{
    if (src.empty() || src.dims != 2 || src.depth() != CV_8U)
    {
        return false;
    }

    const int channels = src.channels();
    if (!is_u8_fastpath_channels(channels))
    {
        return false;
    }

    if (interpolation != INTER_NEAREST &&
        interpolation != INTER_NEAREST_EXACT &&
        interpolation != INTER_LINEAR)
    {
        return false;
    }

    const int src_rows = src.size[0];
    const int src_cols = src.size[1];
    const int dst_cols = resolve_resize_dim(src_cols, dsize.width, fx);
    const int dst_rows = resolve_resize_dim(src_rows, dsize.height, fy);
    if (dst_cols <= 0 || dst_rows <= 0)
    {
        return false;
    }

#if CVH_DETAIL_HAVE_OPENCV_UI
    if (cpu::opencv_ui_allowed() &&
        resize_linear_u8c1_downsample2_opencv_intrin_supported(src, dst_rows, dst_cols, interpolation))
    {
        return false;
    }
#endif

    if (interpolation == INTER_LINEAR && channels == 3 &&
        resize_fixed_u8c3::is_exact_three_quarter_shape(
            src_rows, src_cols, dst_rows, dst_cols))
    {
#if defined(__aarch64__) || defined(_M_ARM64)
        cpu::set_last_kernel_route(
            "resize_linear_u8c3:map=fixed_q16_q8;layout=flat_c3;interpolate=fixed8_scalar;store=scalar;tail=scalar");
#else
        cpu::set_last_kernel_route(
            "resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar");
#endif
        resize_fixed_u8c3::resize_linear_scalar_reference(
            src, dst, dst_rows, dst_cols);
        return true;
    }

    dst.create(std::vector<int>{dst_rows, dst_cols}, src.type());

    const size_t src_step = src.step(0);
    const size_t dst_step = dst.step(0);
    const uchar* src_data = src.data;
    uchar* dst_data = dst.data;

    if (interpolation == INTER_NEAREST || interpolation == INTER_NEAREST_EXACT)
    {
        resize_nearest_u8(src_data, src_step, dst_data, dst_step,
                          src_rows, src_cols, dst_rows, dst_cols, channels,
                          interpolation == INTER_NEAREST_EXACT);
        return true;
    }

    resize_linear_u8(src_data, src_step, dst_data, dst_step,
                     src_rows, src_cols, dst_rows, dst_cols, channels);

    return true;
}

} // namespace resize_fastpath

inline void resize_fast_impl(const Mat& src, Mat& dst, Size dsize, double fx, double fy, int interpolation)
{
    cpu::set_last_dispatch_tag(cpu::DispatchTag::Scalar);
    if (dsize.width <= 0 || dsize.height <= 0)
    {
        CV_Assert(!src.empty() && src.dims == 2);
        const int width = resolve_resize_dim(src.size[1], 0, fx);
        const int height = resolve_resize_dim(src.size[0], 0, fy);
        CV_Assert(width > 0 && height > 0);
        // Rounding changes the effective ratio. Only use size-based kernels
        // when the coordinate mapping is identical or the output is a copy.
        if ((width != src.size[1] || height != src.size[0]) &&
            (width != src.size[1] * fx || height != src.size[0] * fy))
        {
            resize_fallback(src, dst, Size(), fx, fy, interpolation);
            return;
        }
        dsize = Size(width, height);
    }
    if (resize_neon::try_resize_linear_u8c3(
            src, dst, dsize, fx, fy, interpolation))
    {
        return;
    }
    if (resize_fastpath::try_resize_fastpath_u8(src, dst, dsize, fx, fy, interpolation))
    {
        return;
    }

    resize_fallback(src, dst, dsize, fx, fy, interpolation);
}

} // namespace detail
} // namespace cvh

#endif // CVH_IMGPROC_DETAIL_RESIZE_IMPL_HPP
