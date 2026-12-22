#ifndef CVH_IMGPROC_DETAIL_CANNY_IMPL_HPP
#define CVH_IMGPROC_DETAIL_CANNY_IMPL_HPP

#include "fastpath_common.hpp"
#include "filter_ui.hpp"

namespace cvh
{
namespace detail
{

namespace canny_fastpath
{
inline thread_local const char* g_last_canny_algorithm_path =
    "canny_fallback";

inline bool try_canny_from_derivatives_fastpath_s16(const Mat& dx,
                                             const Mat& dy,
                                             Mat& edges,
                                             double threshold1,
                                             double threshold2,
                                             bool L2gradient)
{
    if (dx.empty() || dy.empty())
    {
        return false;
    }
    if (dx.dims != 2 || dy.dims != 2)
    {
        return false;
    }
    if (dx.type() != CV_16SC1 || dy.type() != CV_16SC1)
    {
        return false;
    }
    if (dx.size[0] != dy.size[0] || dx.size[1] != dy.size[1])
    {
        return false;
    }

    const int rows = dx.size[0];
    const int cols = dx.size[1];
    if (rows <= 0 || cols <= 0)
    {
        return false;
    }

    const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t dx_step = dx.step(0);
    const std::size_t dy_step = dy.step(0);
    const float low_threshold = static_cast<float>(std::min(threshold1, threshold2));
    const float high_threshold = static_cast<float>(std::max(threshold1, threshold2));
    // A zero halo lets the first and last columns use the same comparisons.
    const std::size_t pitch = static_cast<std::size_t>(cols) + 2;
    std::vector<float> magnitude_ring(pitch * 4u, 0.0f);
    const auto magnitude = [&](int y) {
        return magnitude_ring.data() + static_cast<std::size_t>(y % 3) * pitch + 1;
    };
    const float* zero_magnitude = magnitude_ring.data() + 3 * pitch + 1;
    const auto compute_magnitude_row = [&](int y) {
        const short* dx_row = reinterpret_cast<const short*>(dx.data + static_cast<std::size_t>(y) * dx_step);
        const short* dy_row = reinterpret_cast<const short*>(dy.data + static_cast<std::size_t>(y) * dy_step);
        float* mag_row = magnitude(y);
        for (int x = 0; x < cols; ++x)
        {
            const int gx = dx_row[x];
            const int gy = dy_row[x];
            if (L2gradient)
            {
                mag_row[x] =
                    static_cast<float>(std::sqrt(static_cast<double>(gx) * gx + static_cast<double>(gy) * gy));
            }
            else
            {
                mag_row[x] = static_cast<float>(std::abs(gx) + std::abs(gy));
            }
        }
    };
    compute_magnitude_row(0);

    std::vector<uchar> edge_state((static_cast<std::size_t>(rows) + 2) * pitch, 0);
    for (int y = 0; y < rows; ++y)
    {
        if (y + 1 < rows)
            compute_magnitude_row(y + 1);
        const auto* dx_row = reinterpret_cast<const short*>(dx.data + static_cast<std::size_t>(y) * dx_step);
        const auto* dy_row = reinterpret_cast<const short*>(dy.data + static_cast<std::size_t>(y) * dy_step);
        const float* prev = y > 0 ? magnitude(y - 1) : zero_magnitude;
        const float* curr = magnitude(y);
        const float* next = y + 1 < rows ? magnitude(y + 1) : zero_magnitude;
        uchar* state = edge_state.data() + (y + 1) * pitch + 1;
        for (int x = 0; x < cols; ++x)
        {
            const int gx = dx_row[x], gy = dy_row[x];
            const int ax = std::abs(gx), ay = std::abs(gy);
            // 13860/33461 is a convergent of tan(pi/8). Its error is
            // below 1/33461^2, so all S16 slopes (denominator <= 32768)
            // compare identically. The products fit signed 32-bit integers.
            const int horizontal = ay * 33461 < ax * 13860;
            const int vertical = ax * 33461 < ay * 13860;
            const int same_sign = (gx ^ gy) >= 0;
            const float a = curr[x];
            const int along_x = (a > curr[x - 1]) & (a >= curr[x + 1]);
            const int along_y = (a > prev[x]) & (a >= next[x]);
            const int down = (a > prev[x - 1]) & (a > next[x + 1]);
            const int up = (a > prev[x + 1]) & (a > next[x - 1]);
            const int diagonal = (same_sign & down) | ((!same_sign) & up);
            const int keep = (horizontal & along_x) | (vertical & along_y) |
                             ((!(horizontal | vertical)) & diagonal);
            state[x] = (keep & !(a <= low_threshold)) ? (a > high_threshold ? 255 : 1) : 0;
        }
    }

    // Strong edges already have their final value. Only traverse a weak
    // component when one of its pixels touches a strong edge.
    const std::ptrdiff_t stride = static_cast<std::ptrdiff_t>(pitch);
    const std::ptrdiff_t neighbors[] = {-stride - 1, -stride, -stride + 1, -1, 1,
                                       stride - 1, stride, stride + 1};
    std::vector<uchar*> stack;
    stack.reserve(count / 128 + 8);
    for (int y = 0; y < rows; ++y)
    {
        uchar* state = edge_state.data() + (y + 1) * pitch + 1;
        for (int x = 0; x < cols; ++x)
        {
            if (state[x] != 1)
                continue;
            uchar* seed = state + x;
            int nearby = 0;
            for (auto delta : neighbors)
                nearby |= seed[delta];
            if (nearby != 255)
                continue;
            *seed = 255;
            stack.push_back(seed);
            while (!stack.empty())
            {
                uchar* pixel = stack.back();
                stack.pop_back();
                for (auto delta : neighbors)
                {
                    if (pixel[delta] == 1)
                    {
                        pixel[delta] = 255;
                        stack.push_back(pixel + delta);
                    }
                }
            }
        }
    }

    edges.create(std::vector<int>{rows, cols}, CV_8UC1);
    for (int y = 0; y < rows; ++y)
    {
        const uchar* state = edge_state.data() + (y + 1) * pitch + 1;
        uchar* out = edges.data + static_cast<std::size_t>(y) * edges.step(0);
        for (int x = 0; x < cols; ++x)
            out[x] = state[x] == 255 ? 255 : 0;
    }

    return true;
}

inline bool try_canny_image_fastpath_u8(const Mat& image,
                                 Mat& edges,
                                 double threshold1,
                                 double threshold2,
                                 int apertureSize,
                                 bool L2gradient)
{
    if (image.empty() || image.dims != 2 || image.type() != CV_8UC1)
    {
        return false;
    }
    if (apertureSize != 3 && apertureSize != 5)
    {
        return false;
    }

    Mat src_local;
    const Mat* src_ref = &image;
    if (image.data == edges.data)
    {
        src_local = image.clone();
        src_ref = &src_local;
    }

    Mat dx;
    Mat dy;
    const int sobel_border = BORDER_REPLICATE | BORDER_ISOLATED;
    const bool fused_gradient =
        apertureSize == 3 &&
        filter_ui::spatial_gradient_u8_c1(
            *src_ref, dx, dy, BORDER_REPLICATE);
    if (!fused_gradient)
    {
        Sobel(
            *src_ref,
            dx,
            CV_16S,
            1,
            0,
            apertureSize,
            1.0,
            0.0,
            sobel_border);
        Sobel(
            *src_ref,
            dy,
            CV_16S,
            0,
            1,
            apertureSize,
            1.0,
            0.0,
            sobel_border);
    }
    const bool handled = try_canny_from_derivatives_fastpath_s16(
        dx, dy, edges, threshold1, threshold2, L2gradient);
    if (handled)
    {
        g_last_canny_algorithm_path =
            fused_gradient ? "canny_fused_gradient_ring_nms"
                           : "canny_ring_nms";
    }
    return handled;
}

} // namespace canny_fastpath

inline const char* last_canny_algorithm_path()
{
    return canny_fastpath::g_last_canny_algorithm_path;
}

inline void canny_image_fast_impl(const Mat& image,
                              Mat& edges,
                              double threshold1,
                              double threshold2,
                              int apertureSize,
                              bool L2gradient)
{
    cpu::set_last_dispatch_tag(cpu::DispatchTag::Scalar);
    canny_fastpath::g_last_canny_algorithm_path = "canny_fallback";
    if (canny_fastpath::try_canny_image_fastpath_u8(
            image, edges, threshold1, threshold2, apertureSize, L2gradient))
    {
        return;
    }

    canny_fallback(image, edges, threshold1, threshold2, apertureSize, L2gradient);
}

inline void canny_deriv_fast_impl(const Mat& dx,
                                  const Mat& dy,
                                  Mat& edges,
                                  double threshold1,
                                  double threshold2,
                                  bool L2gradient)
{
    cpu::set_last_dispatch_tag(cpu::DispatchTag::Scalar);
    if (canny_fastpath::try_canny_from_derivatives_fastpath_s16(
            dx, dy, edges, threshold1, threshold2, L2gradient))
    {
        canny_fastpath::g_last_canny_algorithm_path = "canny_ring_nms";
        return;
    }

    canny_from_derivatives_fallback(dx, dy, edges, threshold1, threshold2, L2gradient);
}

} // namespace detail
} // namespace cvh

#endif // CVH_IMGPROC_DETAIL_CANNY_IMPL_HPP
