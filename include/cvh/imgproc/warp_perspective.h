#ifndef CVH_IMGPROC_WARP_PERSPECTIVE_H
#define CVH_IMGPROC_WARP_PERSPECTIVE_H

#include "../core/detail/dispatch_control.h"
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

// Retain lrint and its rounding mode. A power-of-two table lets us
// recover the nonnegative fraction even for negative source coordinates.
inline void perspective_fixed_coordinate(double value, int& integer, int& fraction)
{
    const long scaled = std::lrint(value * INTER_TAB_SIZE);
    fraction = static_cast<int>(static_cast<unsigned long>(scaled) & (INTER_TAB_SIZE - 1));
    integer = static_cast<int>((scaled - fraction) / INTER_TAB_SIZE);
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

template<bool UseUI>
inline void perspective_linear_c3_row(
    const Mat& src, uchar* output, int count, int row, const double m[9],
    int border_type, const Scalar& border_value)
{
    const size_t stride = src.step(0);
    const unsigned xmax = static_cast<unsigned>(src.size[1] - 1);
    const unsigned ymax = static_cast<unsigned>(src.size[0] - 1);
    for (int col = 0; col < count; ++col, output += 3)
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
            // returns INT_MIN for overflow, so retry that pair at long width.
            const auto xy = cv::v_round(cv::v_float64x2(
                sx * INTER_TAB_SIZE, sy * INTER_TAB_SIZE));
            int fixed[2];
            cv::v_store_low(fixed, xy);
            if (fixed[0] != (std::numeric_limits<int>::min)() &&
                fixed[1] != (std::numeric_limits<int>::min)())
            {
                fx = static_cast<unsigned>(fixed[0]) & (INTER_TAB_SIZE - 1);
                fy = static_cast<unsigned>(fixed[1]) & (INTER_TAB_SIZE - 1);
                x = (fixed[0] - fx) / INTER_TAB_SIZE;
                y = (fixed[1] - fy) / INTER_TAB_SIZE;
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
        const uchar* b = a + stride;
        // Nonnegative weights sum to INTER_TAB_SIZE2, bounding the result to U8.
        for (int c = 0; c < 3; ++c)
            output[c] = static_cast<uchar>(
                (a[c] * w.w00 + a[c + 3] * w.w01 +
                 b[c] * w.w10 + b[c + 3] * w.w11 + INTER_TAB_SIZE2 / 2) /
                INTER_TAB_SIZE2);
    }
}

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
