#ifndef CVH_IMGPROC_RESIZE_H
#define CVH_IMGPROC_RESIZE_H

#include "../detail/config.h"
#include "../core/detail/dispatch_control.h"
#include "detail/common.h"
#if CVH_DETAIL_HAVE_OPENCV_UI
#include "../core/simd/opencv_ui.h"
#endif

#include <cstring>
#include <type_traits>
#include <vector>

namespace cvh {
namespace detail {

template <typename T>
inline T resize_interpolate_cast(float v)
{
    if constexpr (std::is_same<T, uchar>::value)
    {
        return saturate_cast<uchar>(v);
    }
    else
    {
        return static_cast<T>(v);
    }
}

#if CVH_DETAIL_HAVE_OPENCV_UI
inline bool resize_linear_u8c1_downsample2_opencv_intrin_supported(const Mat& src,
                                                                  int dst_rows,
                                                                  int dst_cols,
                                                                  int interpolation)
{
    return interpolation == INTER_LINEAR &&
           src.dims == 2 &&
           src.depth() == CV_8U &&
           src.channels() == 1 &&
           src.size[0] == dst_rows * 2 &&
           src.size[1] == dst_cols * 2;
}

inline uchar resize_linear_u8c1_downsample2_pixel(uchar p00, uchar p01, uchar p10, uchar p11)
{
    return static_cast<uchar>(
        (static_cast<int>(p00) +
         static_cast<int>(p01) +
         static_cast<int>(p10) +
         static_cast<int>(p11) +
         2) >> 2);
}

inline void resize_linear_u8c1_downsample2_opencv_intrin_impl(const Mat& src, Mat& dst)
{
    CV_Assert(src.depth() == CV_8U);
    CV_Assert(src.channels() == 1);
    CV_Assert(src.dims == 2);

    const int dst_rows = src.size[0] / 2;
    const int dst_cols = src.size[1] / 2;
    dst.create(std::vector<int>{dst_rows, dst_cols}, CV_8UC1);

    const size_t src_step = src.step(0);
    const size_t dst_step = dst.step(0);
    const int lanes = cv::VTraits<cv::v_uint8x16>::vlanes();

    for (int y = 0; y < dst_rows; ++y)
    {
        const uchar* src_row0 = src.data + static_cast<size_t>(y * 2) * src_step;
        const uchar* src_row1 = src.data + static_cast<size_t>(y * 2 + 1) * src_step;
        uchar* dst_row = dst.data + static_cast<size_t>(y) * dst_step;

        int x = 0;
        for (; x + lanes <= dst_cols; x += lanes)
        {
            cv::v_uint8x16 r0_even;
            cv::v_uint8x16 r0_odd;
            cv::v_uint8x16 r1_even;
            cv::v_uint8x16 r1_odd;
            cv::v_load_deinterleave(src_row0 + static_cast<size_t>(x) * 2, r0_even, r0_odd);
            cv::v_load_deinterleave(src_row1 + static_cast<size_t>(x) * 2, r1_even, r1_odd);

            cv::v_uint16x8 r0_even_lo;
            cv::v_uint16x8 r0_even_hi;
            cv::v_uint16x8 r0_odd_lo;
            cv::v_uint16x8 r0_odd_hi;
            cv::v_uint16x8 r1_even_lo;
            cv::v_uint16x8 r1_even_hi;
            cv::v_uint16x8 r1_odd_lo;
            cv::v_uint16x8 r1_odd_hi;
            cv::v_expand(r0_even, r0_even_lo, r0_even_hi);
            cv::v_expand(r0_odd, r0_odd_lo, r0_odd_hi);
            cv::v_expand(r1_even, r1_even_lo, r1_even_hi);
            cv::v_expand(r1_odd, r1_odd_lo, r1_odd_hi);

            const cv::v_uint16x8 sum_lo = cv::v_add(
                cv::v_add(r0_even_lo, r0_odd_lo),
                cv::v_add(r1_even_lo, r1_odd_lo));
            const cv::v_uint16x8 sum_hi = cv::v_add(
                cv::v_add(r0_even_hi, r0_odd_hi),
                cv::v_add(r1_even_hi, r1_odd_hi));
            cv::v_store(dst_row + x, cv::v_rshr_pack<2>(sum_lo, sum_hi));
        }

        for (; x < dst_cols; ++x)
        {
            const int sx = x * 2;
            dst_row[x] = resize_linear_u8c1_downsample2_pixel(
                src_row0[sx],
                src_row0[sx + 1],
                src_row1[sx],
                src_row1[sx + 1]);
        }
    }
}
#endif

// Form the half-pixel coordinate in double, then round it to float before
// splitting the integer location and weight, as in the reference resize.
inline void resize_linear_f32(const Mat& src, Mat& dst, double fx, double fy)
{
    const int channels = src.channels();
    const int cols = dst.size[1];
    const int rows = dst.size[0];
    const double dx = 1.0 / (fx > 0 ? fx : static_cast<double>(cols) / src.size[1]);
    const double dy = 1.0 / (fy > 0 ? fy : static_cast<double>(rows) / src.size[0]);
    struct Tap
    {
        int first, second;
        float weight;
    };
    const auto tap = [](int pos, double scale, int extent) {
        const float coordinate = static_cast<float>((pos + 0.5) * scale - 0.5);
        const int first = static_cast<int>(std::floor(coordinate));
        if (first < 0)
            return Tap{0, 0, 0.f};
        if (first >= extent - 1)
            return Tap{extent - 1, extent - 1, 0.f};
        return Tap{first, first + 1, coordinate - first};
    };
    std::vector<Tap> columns(static_cast<size_t>(cols));
    for (int x = 0; x < cols; ++x)
        columns[x] = tap(x, dx, src.size[1]);

    const size_t src_step = src.step(0);
    const size_t dst_step = dst.step(0);
    const auto load = [](const uchar* row, size_t index) {
        float value;
        std::memcpy(&value, row + index * sizeof(float), sizeof(float));
        return value;
    };
    for (int y = 0; y < rows; ++y)
    {
        const Tap v = tap(y, dy, src.size[0]);
        const uchar* top = src.data + v.first * src_step;
        const uchar* bottom = src.data + v.second * src_step;
        uchar* out = dst.data + y * dst_step;
        const auto interpolate_row = [&](size_t cn) {
            for (int x = 0; x < cols; ++x)
            {
                const Tap h = columns[x];
                for (size_t c = 0; c < cn; ++c)
                {
                    const size_t left = h.first * cn + c;
                    const size_t right = h.second * cn + c;
                    const float a = load(top, left) * (1.f - h.weight) + load(top, right) * h.weight;
                    const float b = load(bottom, left) * (1.f - h.weight) + load(bottom, right) * h.weight;
                    const float value = a * (1.f - v.weight) + b * v.weight;
                    std::memcpy(out + (x * cn + c) * sizeof(float), &value, sizeof(float));
                }
            }
        };
        if (channels == 1)
            interpolate_row(1);
        else
            interpolate_row(static_cast<size_t>(channels));
    }
}

template <typename T>
inline void resize_fallback_impl_typed(const Mat& src, Mat& dst, int interpolation,
                                       double fx = 0, double fy = 0)
{
    const int src_rows = src.size[0];
    const int src_cols = src.size[1];
    const int dst_rows = dst.size[0];
    const int dst_cols = dst.size[1];

    const int channels = src.channels();
    const size_t src_step = src.step(0);
    const size_t dst_step = dst.step(0);
    const uchar* src_data = src.data;
    uchar* dst_data = dst.data;

    if (interpolation == INTER_NEAREST || interpolation == INTER_NEAREST_EXACT)
    {
        // Build the column map once. Preserve the supplied ratio when implicit
        // dimension rounding would change it, and keep Exact's fixed-point grid.
        const auto axis = [interpolation](int input, int output, double scale) {
            const int64_t step = ((static_cast<int64_t>(input) << 16) + output / 2) / output;
            const int64_t offset = step / 2 - input % 2;
            const double inverse = scale > 0 ? 1.0 / scale : 0.0;
            return [=](int pos) {
                if (interpolation == INTER_NEAREST_EXACT)
                    return std::clamp(static_cast<int>((step * pos + offset) >> 16), 0, input - 1);
                if (inverse > 0)
                    return std::min(input - 1, static_cast<int>(pos * inverse));
                return static_cast<int>(static_cast<int64_t>(pos) * input / output);
            };
        };
        const auto source_x = axis(src_cols, dst_cols, fx);
        const auto source_y = axis(src_rows, dst_rows, fy);
        const size_t pixel_bytes = sizeof(T) * channels;
        std::vector<size_t> offsets(static_cast<size_t>(dst_cols));
        for (int x = 0; x < dst_cols; ++x)
            offsets[x] = static_cast<size_t>(source_x(x)) * pixel_bytes;

        // Constant copy sizes avoid a runtime channel loop per pixel. Byte
        // copies also preserve NaN payloads and work with unaligned storage.
        for (int y = 0; y < dst_rows; ++y)
        {
            const uchar* in = src_data + static_cast<size_t>(source_y(y)) * src_step;
            uchar* out = dst_data + static_cast<size_t>(y) * dst_step;
            const auto copy_row = [&](size_t bytes) {
                for (int x = 0; x < dst_cols; ++x)
                    std::memcpy(out + x * bytes, in + offsets[x], bytes);
            };
            switch (channels)
            {
                case 1: copy_row(sizeof(T)); break;
                case 2: copy_row(2 * sizeof(T)); break;
                case 3: copy_row(3 * sizeof(T)); break;
                case 4: copy_row(4 * sizeof(T)); break;
                default: copy_row(pixel_bytes); break;
            }
        }
        return;
    }

    if constexpr (std::is_same<T, float>::value)
    {
        resize_linear_f32(src, dst, fx, fy);
        return;
    }

    const float scale_x = fx > 0 ? static_cast<float>(1.0 / fx)
                                 : static_cast<float>(src_cols) / dst_cols;
    const float scale_y = fy > 0 ? static_cast<float>(1.0 / fy)
                                 : static_cast<float>(src_rows) / dst_rows;

    for (int y = 0; y < dst_rows; ++y)
    {
        const float fy_src = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        const int y0 = std::clamp(static_cast<int>(std::floor(fy_src)), 0, src_rows - 1);
        const int y1 = std::min(y0 + 1, src_rows - 1);
        const float wy = std::max(0.0f, fy_src - static_cast<float>(y0));

        const T* src_row0 = reinterpret_cast<const T*>(src_data + static_cast<size_t>(y0) * src_step);
        const T* src_row1 = reinterpret_cast<const T*>(src_data + static_cast<size_t>(y1) * src_step);
        T* dst_row = reinterpret_cast<T*>(dst_data + static_cast<size_t>(y) * dst_step);

        for (int x = 0; x < dst_cols; ++x)
        {
            const float fx_src = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            const int x0 = std::clamp(static_cast<int>(std::floor(fx_src)), 0, src_cols - 1);
            const int x1 = std::min(x0 + 1, src_cols - 1);
            const float wx = std::max(0.0f, fx_src - static_cast<float>(x0));

            const T* p00 = src_row0 + static_cast<size_t>(x0) * channels;
            const T* p01 = src_row0 + static_cast<size_t>(x1) * channels;
            const T* p10 = src_row1 + static_cast<size_t>(x0) * channels;
            const T* p11 = src_row1 + static_cast<size_t>(x1) * channels;
            T* dst_px = dst_row + static_cast<size_t>(x) * channels;

            for (int c = 0; c < channels; ++c)
            {
                const float top = detail::lerp(static_cast<float>(p00[c]), static_cast<float>(p01[c]), wx);
                const float bot = detail::lerp(static_cast<float>(p10[c]), static_cast<float>(p11[c]), wx);
                dst_px[c] = resize_interpolate_cast<T>(detail::lerp(top, bot, wy));
            }
        }
    }
}

inline void resize_fallback(const Mat& src, Mat& dst, Size dsize, double fx, double fy, int interpolation)
{
    cpu::set_last_dispatch_tag(cpu::DispatchTag::Scalar);
    CV_Assert(!src.empty() && "resize: source image can not be empty");
    CV_Assert(src.dims == 2 && "resize: only 2D Mat is supported");

    const int src_rows = src.size[0];
    const int src_cols = src.size[1];
    const bool implicit_size = dsize.width <= 0 || dsize.height <= 0;
    const int dst_cols = detail::resolve_resize_dim(src_cols, dsize.width, fx);
    const int dst_rows = detail::resolve_resize_dim(src_rows, dsize.height, fy);
    CV_Assert(dst_cols > 0 && dst_rows > 0 && "resize: invalid output size");

    if (interpolation != INTER_NEAREST &&
        interpolation != INTER_NEAREST_EXACT &&
        interpolation != INTER_LINEAR)
    {
        CV_Error_(Error::StsBadArg, ("resize: unsupported interpolation=%d", interpolation));
    }

    const int src_depth = src.depth();
    if (src_depth != CV_8U && src_depth != CV_32F)
    {
        CV_Error_(Error::StsBadArg, ("resize: unsupported src depth=%d", src_depth));
    }

#if CVH_DETAIL_HAVE_OPENCV_UI
    if (!implicit_size && cpu::opencv_ui_allowed() &&
        resize_linear_u8c1_downsample2_opencv_intrin_supported(src, dst_rows, dst_cols, interpolation))
    {
        resize_linear_u8c1_downsample2_opencv_intrin_impl(src, dst);
        cpu::set_last_dispatch_tag(cpu::DispatchTag::OpenCVUI);
        return;
    }
#endif

    dst.create(std::vector<int>{dst_rows, dst_cols}, src.type());

    if (src_depth == CV_8U)
    {
        resize_fallback_impl_typed<uchar>(src, dst, interpolation, implicit_size ? fx : 0, implicit_size ? fy : 0);
        return;
    }

    resize_fallback_impl_typed<float>(src, dst, interpolation, implicit_size ? fx : 0, implicit_size ? fy : 0);
}

}  // namespace detail
}  // namespace cvh

#include "detail/resize_fixed_u8c3.hpp"
#include "detail/resize_neon.hpp"
#include "detail/resize_impl.hpp"

namespace cvh {

inline void resize(const Mat& src, Mat& dst, Size dsize, double fx = 0.0, double fy = 0.0, int interpolation = INTER_LINEAR)
{
    if (dst.data && dst.data == src.data)
    {
        Mat src_copy = src.clone();
        detail::resize_fast_impl(src_copy, dst, dsize, fx, fy, interpolation);
        return;
    }
    detail::resize_fast_impl(src, dst, dsize, fx, fy, interpolation);
}

}  // namespace cvh

#endif  // CVH_IMGPROC_RESIZE_H
