#include "opencv_contract_backend.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <type_traits>

namespace cvh_test_opencv_contract {
namespace {

std::uint32_t lcg_next(std::uint32_t state)
{
    return state * 1664525u + 1013904223u;
}

void fill_u8(cv::Mat& mat, std::uint32_t seed)
{
    std::uint32_t state = seed;
    const int scalars_per_row = mat.cols * mat.channels();
    for (int y = 0; y < mat.rows; ++y)
    {
        unsigned char* row = mat.ptr<unsigned char>(y);
        for (int x = 0; x < scalars_per_row; ++x)
        {
            state = lcg_next(state);
            row[x] = static_cast<unsigned char>((state >> 24) ^ static_cast<std::uint32_t>(x + y * 17));
        }
    }
}

void fill_f32(cv::Mat& mat, std::uint32_t seed)
{
    std::uint32_t state = seed;
    const int scalars_per_row = mat.cols * mat.channels();
    for (int y = 0; y < mat.rows; ++y)
    {
        float* row = mat.ptr<float>(y);
        for (int x = 0; x < scalars_per_row; ++x)
        {
            state = lcg_next(state);
            row[x] = static_cast<float>(static_cast<int>(state & 0xffffu) - 32768) / 4096.0f;
        }
    }
}

void fill_f64(cv::Mat& mat, std::uint32_t seed)
{
    std::uint32_t state = seed;
    const int scalars_per_row = mat.cols * mat.channels();
    for (int y = 0; y < mat.rows; ++y)
    {
        double* row = mat.ptr<double>(y);
        for (int x = 0; x < scalars_per_row; ++x)
        {
            state = lcg_next(state);
            row[x] = static_cast<double>(static_cast<int>(state & 0xffffu) - 32768) / 4096.0;
        }
    }
}

template<typename T>
void fill_integer(cv::Mat& mat, std::uint32_t seed)
{
    std::uint32_t state = seed;
    const int scalars_per_row = mat.cols * mat.channels();
    for (int y = 0; y < mat.rows; ++y)
    {
        T* row = mat.ptr<T>(y);
        for (int x = 0; x < scalars_per_row; ++x)
        {
            state = lcg_next(state);
            if constexpr (std::is_same<T, int>::value)
            {
                row[x] = static_cast<int>(state % 2000001u) - 1000000;
            }
            else
            {
                row[x] = static_cast<T>(state ^ (state >> 16));
            }
        }
    }
}

void fill_by_depth(cv::Mat& mat, CoreDepthId depth, std::uint32_t seed)
{
    switch (depth)
    {
        case CoreDepthId::U8: fill_u8(mat, seed); return;
        case CoreDepthId::S8: fill_integer<signed char>(mat, seed); return;
        case CoreDepthId::U16: fill_integer<unsigned short>(mat, seed); return;
        case CoreDepthId::S16: fill_integer<short>(mat, seed); return;
        case CoreDepthId::S32: fill_integer<int>(mat, seed); return;
        case CoreDepthId::F32: fill_f32(mat, seed); return;
        case CoreDepthId::F64: fill_f64(mat, seed); return;
    }
}

void fill_by_depth_contiguous(cv::Mat& mat,
                              CoreDepthId depth,
                              std::uint32_t seed)
{
    cv::Mat flat(
        1,
        static_cast<int>(mat.total()),
        CV_MAKETYPE(mat.depth(), mat.channels()),
        mat.data);
    fill_by_depth(flat, depth, seed);
}

int cv_depth(CoreDepthId depth)
{
    switch (depth)
    {
        case CoreDepthId::U8: return CV_8U;
        case CoreDepthId::S8: return CV_8S;
        case CoreDepthId::U16: return CV_16U;
        case CoreDepthId::S16: return CV_16S;
        case CoreDepthId::S32: return CV_32S;
        case CoreDepthId::F32: return CV_32F;
        case CoreDepthId::F64: return CV_64F;
    }
    return -1;
}

void run_core_array_op(CoreArrayOpId op,
                       const cv::Mat& a,
                       const cv::Mat& b,
                       cv::Mat& dst)
{
    switch (op)
    {
        case CoreArrayOpId::AbsDiff: cv::absdiff(a, b, dst); return;
        case CoreArrayOpId::BitwiseAnd: cv::bitwise_and(a, b, dst); return;
        case CoreArrayOpId::BitwiseNot: cv::bitwise_not(a, dst); return;
        case CoreArrayOpId::BitwiseOr: cv::bitwise_or(a, b, dst); return;
        case CoreArrayOpId::BitwiseXor: cv::bitwise_xor(a, b, dst); return;
        case CoreArrayOpId::InRange:
            cv::inRange(a, cv::Scalar::all(-2.5), cv::Scalar::all(3.5), dst);
            return;
        case CoreArrayOpId::Min: cv::min(a, b, dst); return;
        case CoreArrayOpId::Max: cv::max(a, b, dst); return;
    }
}

void fill_math_input(cv::Mat& mat, CoreMathOpId op, std::uint32_t seed)
{
    std::uint32_t state = seed;
    const int scalar_count = mat.cols * mat.channels();
    for (int y = 0; y < mat.rows; ++y)
    {
        for (int x = 0; x < scalar_count; ++x)
        {
            state = lcg_next(state);
            double value =
                static_cast<double>(static_cast<int>(state % 20001u) - 10000) / 2000.0;
            if (op == CoreMathOpId::Sqrt || op == CoreMathOpId::Log)
            {
                value = std::fabs(value) + 0.01;
            }
            if (mat.depth() == CV_32F)
            {
                mat.ptr<float>(y)[x] = static_cast<float>(value);
            }
            else
            {
                mat.ptr<double>(y)[x] = value;
            }
        }
    }
}

void run_core_math_op(CoreMathOpId op, const cv::Mat& src, cv::Mat& dst)
{
    switch (op)
    {
        case CoreMathOpId::Sqrt: cv::sqrt(src, dst); return;
        case CoreMathOpId::Pow: cv::pow(src, 1.75, dst); return;
        case CoreMathOpId::Exp: cv::exp(src, dst); return;
        case CoreMathOpId::Log: cv::log(src, dst); return;
    }
}

bool matches_bytes(const cv::Mat& expected,
                   const void* actual_data,
                   std::size_t actual_bytes,
                   int u8_tolerance)
{
    const std::size_t expected_bytes = expected.total() * expected.elemSize();
    if (!expected.isContinuous() || !actual_data || actual_bytes != expected_bytes)
    {
        return false;
    }

    if (expected.depth() != CV_8U)
    {
        if (std::memcmp(expected.data, actual_data, expected_bytes) == 0)
        {
            return true;
        }
        const unsigned char* actual = static_cast<const unsigned char*>(actual_data);
        for (std::size_t i = 0; i < expected_bytes; ++i)
        {
            if (expected.data[i] != actual[i])
            {
                std::cerr << "OpenCV byte mismatch at offset " << i
                          << ": expected=" << static_cast<int>(expected.data[i])
                          << " actual=" << static_cast<int>(actual[i]) << "\n";
                break;
            }
        }
        return false;
    }

    const unsigned char* actual = static_cast<const unsigned char*>(actual_data);
    for (std::size_t i = 0; i < expected_bytes; ++i)
    {
        if (std::abs(static_cast<int>(expected.data[i]) - static_cast<int>(actual[i])) > u8_tolerance)
        {
            std::cerr << "OpenCV U8 mismatch at offset " << i
                      << ": expected=" << static_cast<int>(expected.data[i])
                      << " actual=" << static_cast<int>(actual[i])
                      << " tolerance=" << u8_tolerance << "\n";
            return false;
        }
    }
    return true;
}

template<typename T>
void write_bits(T& value, const void* bits)
{
    std::memcpy(&value, bits, sizeof(T));
}

void fill_mask(cv::Mat& mask)
{
    for (int y = 0; y < mask.rows; ++y)
    {
        unsigned char* row = mask.ptr<unsigned char>(y);
        for (int x = 0; x < mask.cols; ++x)
        {
            row[x] = ((x + 2 * y) % 3) != 0 ? 255 : 0;
        }
    }
}

bool nearly_equal(double expected, double actual, double relative_tolerance)
{
    if (std::isnan(expected) || std::isnan(actual))
    {
        return std::isnan(expected) && std::isnan(actual);
    }
    if (std::isinf(expected) || std::isinf(actual))
    {
        return expected == actual;
    }
    const double tolerance =
        relative_tolerance * std::max(1.0, std::fabs(expected));
    return std::fabs(expected - actual) <= tolerance;
}

bool matches_f64_values(const cv::Mat& expected,
                        const void* actual_data,
                        std::size_t actual_bytes,
                        double relative_tolerance)
{
    const std::size_t expected_bytes = expected.total() * expected.elemSize();
    if (!expected.isContinuous() || expected.depth() != CV_64F ||
        actual_data == nullptr || actual_bytes != expected_bytes)
    {
        return false;
    }
    const std::size_t count =
        expected.total() * static_cast<std::size_t>(expected.channels());
    const double* expected_values = expected.ptr<double>();
    const double* actual_values = static_cast<const double*>(actual_data);
    for (std::size_t i = 0; i < count; ++i)
    {
        if (!nearly_equal(
                expected_values[i], actual_values[i], relative_tolerance))
        {
            std::cerr << "OpenCV f64 mismatch at scalar " << i
                      << ": expected=" << expected_values[i]
                      << " actual=" << actual_values[i] << "\n";
            return false;
        }
    }
    return true;
}

bool matches_float_values(const cv::Mat& expected,
                          const void* actual_data,
                          std::size_t actual_bytes,
                          double relative_tolerance)
{
    const std::size_t expected_bytes = expected.total() * expected.elemSize();
    if (!expected.isContinuous() || actual_data == nullptr ||
        actual_bytes != expected_bytes ||
        (expected.depth() != CV_32F && expected.depth() != CV_64F))
    {
        return false;
    }
    const std::size_t count =
        expected.total() * static_cast<std::size_t>(expected.channels());
    for (std::size_t i = 0; i < count; ++i)
    {
        const double expected_value =
            expected.depth() == CV_32F
                ? static_cast<double>(expected.ptr<float>()[i])
                : expected.ptr<double>()[i];
        const double actual_value =
            expected.depth() == CV_32F
                ? static_cast<double>(
                      static_cast<const float*>(actual_data)[i])
                : static_cast<const double*>(actual_data)[i];
        if (!nearly_equal(
                expected_value, actual_value, relative_tolerance))
        {
            std::cerr << "OpenCV floating output mismatch at scalar " << i
                      << ": expected=" << expected_value
                      << " actual=" << actual_value << "\n";
            return false;
        }
    }
    return true;
}

}  // namespace

bool validate_core_convert_u8_to_f64(int rows,
                                     int cols,
                                     int channels,
                                     std::uint32_t seed,
                                     const void* actual_data,
                                     std::size_t actual_bytes)
{
    cv::Mat src(rows, cols, CV_MAKETYPE(CV_8U, channels));
    fill_u8(src, seed);

    cv::Mat expected;
    src.convertTo(expected, CV_MAKETYPE(CV_64F, channels));
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_core_array_op(CoreArrayOpId op,
                            CoreDepthId depth,
                            int rows,
                            int cols,
                            int channels,
                            std::uint32_t seed_a,
                            std::uint32_t seed_b,
                            const void* actual_data,
                            std::size_t actual_bytes)
{
    const int type = CV_MAKETYPE(cv_depth(depth), channels);
    cv::Mat a(rows, cols, type);
    cv::Mat b(rows, cols, type);
    fill_by_depth(a, depth, seed_a);
    fill_by_depth(b, depth, seed_b);

    cv::Mat expected;
    run_core_array_op(op, a, b, expected);
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_core_float_edge_op(CoreArrayOpId op,
                                 const void* actual_data,
                                 std::size_t actual_bytes)
{
    cv::Mat a(1, 5, CV_32FC1);
    cv::Mat b(1, 5, CV_32FC1);
    const std::uint32_t a_bits[] = {
        0x7fc12345u, 0x3f800000u, 0x7f800000u, 0x80000000u, 0x00000000u,
    };
    const std::uint32_t b_bits[] = {
        0x40000000u, 0x7fc54321u, 0x7f800000u, 0x00000000u, 0x80000000u,
    };
    for (int x = 0; x < 5; ++x)
    {
        write_bits(a.at<float>(0, x), &a_bits[x]);
        write_bits(b.at<float>(0, x), &b_bits[x]);
    }

    cv::Mat expected;
    run_core_array_op(op, a, b, expected);
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_core_double_edge_op(CoreArrayOpId op,
                                  const void* actual_data,
                                  std::size_t actual_bytes)
{
    cv::Mat a(1, 5, CV_64FC1);
    cv::Mat b(1, 5, CV_64FC1);
    const std::uint64_t a_bits[] = {
        0x7ff8123456789abcULL,
        0x3ff0000000000000ULL,
        0x7ff0000000000000ULL,
        0x8000000000000000ULL,
        0x0000000000000000ULL,
    };
    const std::uint64_t b_bits[] = {
        0x4000000000000000ULL,
        0x7ff854321abcdef0ULL,
        0x7ff0000000000000ULL,
        0x0000000000000000ULL,
        0x8000000000000000ULL,
    };
    for (int x = 0; x < 5; ++x)
    {
        write_bits(a.at<double>(0, x), &a_bits[x]);
        write_bits(b.at<double>(0, x), &b_bits[x]);
    }

    cv::Mat expected;
    run_core_array_op(op, a, b, expected);
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_convert_scale_abs_u8(int rows, int cols, int channels,
                                   const unsigned char* data, std::size_t step,
                                   double alpha, double beta,
                                   const void* actual_data, std::size_t actual_bytes)
{
    const cv::Mat src(rows, cols, CV_MAKETYPE(CV_8U, channels),
                      const_cast<unsigned char*>(data), step);
    cv::Mat expected;
    cv::convertScaleAbs(src, expected, alpha, beta);
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_convert_scale_abs_edges(const void* actual_data,
                                      std::size_t actual_bytes)
{
    cv::Mat src(1, 9, CV_32FC1);
    const float values[] = {
        -300.0f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 254.5f, 300.0f,
    };
    std::memcpy(src.data, values, sizeof(values));

    cv::Mat expected;
    cv::convertScaleAbs(src, expected);
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_convert_fp16_edges(const void* actual_data,
                                 std::size_t actual_bytes)
{
    cv::Mat src(1, 11, CV_32FC1);
    const float denorm = std::ldexp(1.0f, -24);
    const float values[] = {
        0.0f,
        -0.0f,
        1.0f,
        -2.0f,
        65504.0f,
        std::ldexp(1.0f, -14),
        denorm,
        denorm * 0.25f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };
    std::memcpy(src.data, values, sizeof(values));

    cv::Mat expected;
    cv::convertFp16(src, expected);
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_core_math_op(CoreMathOpId op,
                           CoreDepthId depth,
                           int rows,
                           int cols,
                           int channels,
                           std::uint32_t seed,
                           const void* actual_data,
                           std::size_t actual_bytes)
{
    if (depth != CoreDepthId::F32 && depth != CoreDepthId::F64)
    {
        return false;
    }
    const int type = CV_MAKETYPE(cv_depth(depth), channels);
    cv::Mat src(rows, cols, type);
    fill_math_input(src, op, seed);

    cv::Mat expected;
    run_core_math_op(op, src, expected);
    const std::size_t expected_bytes = expected.total() * expected.elemSize();
    if (!actual_data || actual_bytes != expected_bytes)
    {
        return false;
    }

    const std::size_t count = expected.total() * static_cast<std::size_t>(channels);
    const double relative_tolerance =
        depth == CoreDepthId::F32
            ? (op == CoreMathOpId::Exp ? 7e-6 : 2e-6)
            : (op == CoreMathOpId::Exp ? 1e-10 : 2e-12);
    for (std::size_t i = 0; i < count; ++i)
    {
        const double expected_value =
            depth == CoreDepthId::F32
                ? static_cast<double>(expected.ptr<float>()[i])
                : expected.ptr<double>()[i];
        const double actual_value =
            depth == CoreDepthId::F32
                ? static_cast<double>(static_cast<const float*>(actual_data)[i])
                : static_cast<const double*>(actual_data)[i];
        if (std::isnan(expected_value) || std::isnan(actual_value))
        {
            if (!(std::isnan(expected_value) && std::isnan(actual_value)))
            {
                std::cerr << "OpenCV math NaN category mismatch at scalar " << i
                          << ": expected=" << expected_value
                          << " actual=" << actual_value << "\n";
                return false;
            }
            continue;
        }
        if (std::isinf(expected_value) || std::isinf(actual_value))
        {
            if (expected_value != actual_value)
            {
                std::cerr << "OpenCV math Inf category mismatch at scalar " << i
                          << ": expected=" << expected_value
                          << " actual=" << actual_value << "\n";
                return false;
            }
            continue;
        }
        const double tolerance =
            relative_tolerance * std::max(1.0, std::fabs(expected_value));
        if (std::fabs(expected_value - actual_value) > tolerance)
        {
            std::cerr << "OpenCV math mismatch at scalar " << i
                      << ": expected=" << expected_value
                      << " actual=" << actual_value
                      << " tolerance=" << tolerance << "\n";
            return false;
        }
    }
    return true;
}

bool validate_core_reduction_summary(CoreDepthId depth,
                                     int rows,
                                     int cols,
                                     int channels,
                                     std::uint32_t seed,
                                     bool use_mask,
                                     const CoreReductionSummary& actual)
{
    const int type = CV_MAKETYPE(cv_depth(depth), channels);
    cv::Mat src(rows, cols, type);
    fill_by_depth(src, depth, seed);
    cv::Mat mask;
    if (use_mask)
    {
        mask.create(rows, cols, CV_8UC1);
        fill_mask(mask);
    }

    const cv::Scalar expected_sums = cv::sum(src);
    const cv::Scalar expected_means = cv::mean(src, mask);
    cv::Scalar expected_stddev;
    cv::Scalar mean_from_stddev;
    cv::meanStdDev(src, mean_from_stddev, expected_stddev, mask);
    const double relative_tolerance =
        depth == CoreDepthId::F32 ? 2e-6 : 2e-12;
    for (int ch = 0; ch < channels; ++ch)
    {
        if (!nearly_equal(
                expected_sums[ch], actual.sums[ch], relative_tolerance) ||
            !nearly_equal(
                expected_means[ch], actual.means[ch], relative_tolerance) ||
            !nearly_equal(
                expected_stddev[ch], actual.stddevs[ch], relative_tolerance))
        {
            std::cerr << "OpenCV reduction summary mismatch at channel " << ch
                      << "\n";
            return false;
        }
    }

    if (!nearly_equal(
            cv::norm(src, cv::NORM_INF, mask),
            actual.norm_inf,
            relative_tolerance) ||
        !nearly_equal(
            cv::norm(src, cv::NORM_L1, mask),
            actual.norm_l1,
            relative_tolerance) ||
        !nearly_equal(
            cv::norm(src, cv::NORM_L2, mask),
            actual.norm_l2,
            relative_tolerance))
    {
        std::cerr << "OpenCV norm summary mismatch\n";
        return false;
    }

    if (channels == 1)
    {
        double expected_min = 0.0;
        double expected_max = 0.0;
        cv::Point expected_min_location;
        cv::Point expected_max_location;
        cv::minMaxLoc(
            src,
            &expected_min,
            &expected_max,
            &expected_min_location,
            &expected_max_location,
            mask);
        if (!nearly_equal(
                expected_min, actual.min_value, relative_tolerance) ||
            !nearly_equal(
                expected_max, actual.max_value, relative_tolerance) ||
            expected_min_location.x != actual.min_x ||
            expected_min_location.y != actual.min_y ||
            expected_max_location.x != actual.max_x ||
            expected_max_location.y != actual.max_y ||
            cv::countNonZero(src) != actual.count_non_zero)
        {
            std::cerr << "OpenCV single-channel reduction metadata mismatch\n";
            return false;
        }
    }
    return true;
}

static bool compare_nonzero_points(const cv::Mat& src, const int* actual_xy, std::size_t actual_count)
{
    cv::Mat expected;
    cv::findNonZero(src, expected);
    if (expected.total() != actual_count ||
        (actual_count != 0 && actual_xy == nullptr))
    {
        return false;
    }
    for (std::size_t i = 0; i < actual_count; ++i)
    {
        const cv::Point point = expected.at<cv::Point>(static_cast<int>(i), 0);
        if (point.x != actual_xy[2 * i] || point.y != actual_xy[2 * i + 1])
        {
            std::cerr << "OpenCV findNonZero mismatch at index " << i << "\n";
            return false;
        }
    }
    return true;
}

bool validate_f32_nonzero_view(int rows, int cols, const unsigned char* data, std::size_t stride,
                              const int* actual_xy, std::size_t actual_count)
{
    const cv::Mat src(rows, cols, CV_32FC1, const_cast<unsigned char*>(data), stride);
    return compare_nonzero_points(src, actual_xy, actual_count);
}

bool validate_u8_nonzero_view(int rows, int cols, const unsigned char* data, std::size_t stride,
                              const int* actual_xy, std::size_t actual_count)
{
    const cv::Mat src(rows, cols, CV_8UC1, const_cast<unsigned char*>(data), stride);
    return compare_nonzero_points(src, actual_xy, actual_count);
}

bool validate_core_nonzero_locations(CoreDepthId depth,
                                     int rows,
                                     int cols,
                                     std::uint32_t seed,
                                     const int* actual_xy,
                                     std::size_t actual_count)
{
    cv::Mat src(rows, cols, CV_MAKETYPE(cv_depth(depth), 1));
    fill_by_depth(src, depth, seed);
    return compare_nonzero_points(src, actual_xy, actual_count);
}

bool validate_core_reduce_f64(CoreDepthId depth,
                              int rows,
                              int cols,
                              int channels,
                              std::uint32_t seed,
                              int dim,
                              int reduce_type,
                              const void* actual_data,
                              std::size_t actual_bytes)
{
    cv::Mat src(rows, cols, CV_MAKETYPE(cv_depth(depth), channels));
    fill_by_depth(src, depth, seed);
    cv::Mat expected;
    if (depth == CoreDepthId::U8 && (reduce_type == cv::REDUCE_MIN || reduce_type == cv::REDUCE_MAX))
    {
        cv::Mat bytes;
        cv::reduce(src, bytes, dim, reduce_type, CV_8U);
        bytes.convertTo(expected, CV_64F);
    }
    else
        cv::reduce(src, expected, dim, reduce_type, CV_64F);
    const double tolerance =
        depth == CoreDepthId::F32 ? 2e-6 : 2e-12;
    return matches_f64_values(
        expected, actual_data, actual_bytes, tolerance);
}

bool validate_core_reduce_arg(CoreDepthId depth,
                              int rows,
                              int cols,
                              std::uint32_t seed,
                              int axis,
                              bool find_max,
                              bool last_index,
                              const void* actual_data,
                              std::size_t actual_bytes)
{
    cv::Mat src(rows, cols, CV_MAKETYPE(cv_depth(depth), 1));
    fill_by_depth(src, depth, seed);
    cv::Mat expected;
    if (find_max)
    {
        cv::reduceArgMax(src, expected, axis, last_index);
    }
    else
    {
        cv::reduceArgMin(src, expected, axis, last_index);
    }
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_normalize_u8(int rows, int cols, int channels, void* src, std::size_t step,
                           void* mask, std::size_t mask_step, int mode, double alpha, double beta,
                           const void* actual, std::size_t bytes)
{
    const cv::Mat input(rows, cols, CV_MAKETYPE(CV_8U, channels), src, step);
    cv::Mat selection;
    if (mask)
        selection = cv::Mat(rows, cols, CV_8UC1, mask, mask_step);
    cv::Mat expected(rows, cols, input.type(), cv::Scalar::all(73));
    cv::normalize(input, expected, alpha, beta, mode, -1, selection);
    return matches_bytes(expected, actual, bytes, 0);
}

bool validate_core_normalize_l2_f64(CoreDepthId depth,
                                    int rows,
                                    int cols,
                                    int channels,
                                    std::uint32_t seed,
                                    bool use_mask,
                                    const void* actual_data,
                                    std::size_t actual_bytes)
{
    cv::Mat src(rows, cols, CV_MAKETYPE(cv_depth(depth), channels));
    fill_by_depth(src, depth, seed);
    cv::Mat mask;
    if (use_mask)
    {
        mask.create(rows, cols, CV_8UC1);
        fill_mask(mask);
    }
    cv::Mat expected;
    cv::normalize(src, expected, 2.0, 0.0, cv::NORM_L2, CV_64F, mask);
    const double tolerance =
        depth == CoreDepthId::F32 ? 2e-6 : 2e-12;
    return matches_f64_values(
        expected, actual_data, actual_bytes, tolerance);
}

bool validate_core_border_interpolate(int p,
                                      int len,
                                      int border_type,
                                      int actual)
{
    return cv::borderInterpolate(p, len, border_type) == actual;
}

bool validate_core_layout_op(CoreLayoutOpId op,
                             CoreDepthId depth,
                             int rows,
                             int cols,
                             int channels,
                             std::uint32_t seed,
                             const void* actual_data,
                             std::size_t actual_bytes)
{
    const int type = CV_MAKETYPE(cv_depth(depth), channels);
    cv::Mat src(rows, cols, type);
    fill_by_depth(src, depth, seed);
    cv::Mat expected;
    switch (op)
    {
        case CoreLayoutOpId::CopyMask:
        {
            cv::Mat mask(rows, cols, CV_8UC1);
            fill_mask(mask);
            src.copyTo(expected, mask);
            break;
        }
        case CoreLayoutOpId::ExtractLastChannel:
            cv::extractChannel(src, expected, channels - 1);
            break;
        case CoreLayoutOpId::FlipHorizontal:
            cv::flip(src, expected, 1);
            break;
        case CoreLayoutOpId::FlipVertical:
            cv::flip(src, expected, 0);
            break;
        case CoreLayoutOpId::FlipBoth:
            cv::flip(src, expected, -1);
            break;
        case CoreLayoutOpId::RotateClockwise:
            cv::rotate(src, expected, cv::ROTATE_90_CLOCKWISE);
            break;
        case CoreLayoutOpId::Rotate180:
            cv::rotate(src, expected, cv::ROTATE_180);
            break;
        case CoreLayoutOpId::RotateCounterclockwise:
            cv::rotate(src, expected, cv::ROTATE_90_COUNTERCLOCKWISE);
            break;
        case CoreLayoutOpId::Repeat2x3:
            cv::repeat(src, 2, 3, expected);
            break;
        case CoreLayoutOpId::HConcat:
        {
            cv::Mat other(rows, cols, type);
            fill_by_depth(other, depth, seed ^ 0x9e3779b9u);
            cv::hconcat(src, other, expected);
            break;
        }
        case CoreLayoutOpId::VConcat:
        {
            cv::Mat other(rows, cols, type);
            fill_by_depth(other, depth, seed ^ 0x9e3779b9u);
            cv::vconcat(src, other, expected);
            break;
        }
    }
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_f32_scalar_min(int rows, int cols, void* source, std::size_t step,
                             const void* actual, std::size_t actual_bytes)
{
    cv::Mat src(rows, cols, CV_32FC1, source, step);
    cv::Mat result;
    cv::min(src, 0.375, result);
    return matches_bytes(result, actual, actual_bytes, 0);
}

bool validate_insert_channel(int rows, int cols, int channel,
                             void* source, std::size_t source_step,
                             void* reference, std::size_t destination_step,
                             const void* actual, std::size_t actual_bytes)
{
    cv::Mat plane(rows, cols, CV_8UC1, source, source_step);
    cv::Mat parent(rows + 2, cols + 4, CV_8UC3, reference, destination_step);
    cv::Mat roi = parent(cv::Rect(1, 1, cols, rows));
    cv::insertChannel(plane, roi, channel);
    return matches_bytes(parent, actual, actual_bytes, 0);
}

bool validate_core_mix_channels(CoreDepthId depth,
                                int rows,
                                int cols,
                                std::uint32_t seed,
                                const void* actual_bgr,
                                std::size_t actual_bgr_bytes,
                                const void* actual_alpha,
                                std::size_t actual_alpha_bytes)
{
    const int cv_depth_value = cv_depth(depth);
    cv::Mat src(rows, cols, CV_MAKETYPE(cv_depth_value, 4));
    fill_by_depth(src, depth, seed);
    cv::Mat bgr(rows, cols, CV_MAKETYPE(cv_depth_value, 3));
    cv::Mat alpha(rows, cols, CV_MAKETYPE(cv_depth_value, 1));
    cv::Mat outputs[] = {bgr, alpha};
    const int routes[] = {0, 2, 1, 1, 2, 0, 3, 3};
    cv::mixChannels(&src, 1, outputs, 2, routes, 4);
    return matches_bytes(
               outputs[0], actual_bgr, actual_bgr_bytes, 0) &&
           matches_bytes(
               outputs[1], actual_alpha, actual_alpha_bytes, 0);
}

bool validate_core_flip_nd(CoreDepthId depth,
                           std::uint32_t seed,
                           int axis,
                           const void* actual_data,
                           std::size_t actual_bytes)
{
    const int sizes[] = {2, 3, 4};
    cv::Mat src(3, sizes, CV_MAKETYPE(cv_depth(depth), 1));
    fill_by_depth_contiguous(src, depth, seed);
    cv::Mat expected;
    cv::flipND(src, expected, axis);
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_core_broadcast(CoreDepthId depth,
                             std::uint32_t seed,
                             const void* actual_data,
                             std::size_t actual_bytes)
{
    const int source_sizes[] = {2, 1, 3};
    cv::Mat src(3, source_sizes, CV_MAKETYPE(cv_depth(depth), 1));
    fill_by_depth_contiguous(src, depth, seed);
    const int target_values[] = {4, 2, 5, 3};
    cv::Mat target_shape(
        1, 4, CV_32SC1, const_cast<int*>(target_values));
    cv::Mat expected;
    cv::broadcast(src, target_shape, expected);
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_imgproc_structuring_element(int shape,
                                          int width,
                                          int height,
                                          int anchor_x,
                                          int anchor_y,
                                          const void* actual_data,
                                          std::size_t actual_bytes)
{
    const cv::Mat expected = cv::getStructuringElement(
        shape, cv::Size(width, height), cv::Point(anchor_x, anchor_y));
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_imgproc_gaussian_kernel(int ksize,
                                      double sigma,
                                      CoreDepthId depth,
                                      const void* actual_data,
                                      std::size_t actual_bytes)
{
    const cv::Mat expected =
        cv::getGaussianKernel(ksize, sigma, cv_depth(depth));
    return matches_float_values(
        expected,
        actual_data,
        actual_bytes,
        depth == CoreDepthId::F32 ? 2e-7 : 2e-14);
}

bool validate_imgproc_gaussian_blur_u8(int rows,
                                       int cols,
                                       int channels,
                                       int border_type,
                                       std::uint32_t seed,
                                       const void* actual_data,
                                       std::size_t actual_bytes)
{
    cv::Mat src(rows, cols, CV_MAKETYPE(CV_8U, channels));
    fill_u8(src, seed);
    cv::Mat expected;
    cv::GaussianBlur(
        src,
        expected,
        cv::Size(5, 5),
        0.0,
        0.0,
        border_type);
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_imgproc_gaussian_blur_f32(int rows,
                                        int cols,
                                        int channels,
                                        int border_type,
                                        std::uint32_t seed,
                                        const void* actual_data,
                                        std::size_t actual_bytes)
{
    cv::Mat src(rows, cols, CV_MAKETYPE(CV_32F, channels));
    fill_by_depth(src, CoreDepthId::F32, seed);
    cv::Mat expected;
    cv::GaussianBlur(
        src,
        expected,
        cv::Size(5, 5),
        0.0,
        0.0,
        border_type);
    return matches_float_values(
        expected, actual_data, actual_bytes, 2e-5);
}

bool validate_imgproc_box_filter(int rows,
                                 int cols,
                                 int channels,
                                 CoreDepthId depth,
                                 int border_type,
                                 std::uint32_t seed,
                                 const void* actual_data,
                                 std::size_t actual_bytes)
{
    cv::Mat src(
        rows,
        cols,
        CV_MAKETYPE(cv_depth(depth), channels));
    fill_by_depth(src, depth, seed);
    cv::Mat expected;
    cv::boxFilter(
        src,
        expected,
        -1,
        cv::Size(3, 3),
        cv::Point(-1, -1),
        true,
        border_type);
    if (depth == CoreDepthId::U8)
    {
        return matches_bytes(expected, actual_data, actual_bytes, 0);
    }
    return matches_float_values(
        expected, actual_data, actual_bytes, 2e-5);
}

bool validate_imgproc_sep_filter3(int rows,
                                  int cols,
                                  int channels,
                                  CoreDepthId depth,
                                  int border_type,
                                  std::uint32_t seed,
                                  const void* actual_data,
                                  std::size_t actual_bytes)
{
    cv::Mat src(
        rows,
        cols,
        CV_MAKETYPE(cv_depth(depth), channels));
    fill_by_depth(src, depth, seed);
    const float values[] = {0.25f, 0.5f, 0.25f};
    const cv::Mat kernel(3, 1, CV_32FC1, const_cast<float*>(values));
    cv::Mat expected;
    cv::sepFilter2D(
        src,
        expected,
        -1,
        kernel,
        kernel,
        cv::Point(-1, -1),
        0.0,
        border_type);
    if (depth == CoreDepthId::U8)
    {
        return matches_bytes(expected, actual_data, actual_bytes, 1);
    }
    return matches_float_values(
        expected, actual_data, actual_bytes, 2e-5);
}

bool validate_imgproc_filter2d_cross3(int rows,
                                      int cols,
                                      int channels,
                                      CoreDepthId depth,
                                      int border_type,
                                      std::uint32_t seed,
                                      const void* actual_data,
                                      std::size_t actual_bytes)
{
    cv::Mat src(
        rows,
        cols,
        CV_MAKETYPE(cv_depth(depth), channels));
    fill_by_depth(src, depth, seed);
    const float values[] = {
        0.0f, 0.25f, 0.0f,
        0.25f, 0.0f, 0.25f,
        0.0f, 0.25f, 0.0f};
    const cv::Mat kernel(3, 3, CV_32FC1, const_cast<float*>(values));
    cv::Mat expected;
    cv::filter2D(
        src,
        expected,
        -1,
        kernel,
        cv::Point(-1, -1),
        0.0,
        border_type);
    if (depth == CoreDepthId::U8)
    {
        return matches_bytes(expected, actual_data, actual_bytes, 1);
    }
    return matches_float_values(
        expected, actual_data, actual_bytes, 2e-5);
}

bool validate_imgproc_canny(int rows,
                            int cols,
                            double threshold1,
                            double threshold2,
                            int aperture_size,
                            bool l2_gradient,
                            std::uint32_t seed,
                            const void* actual_data,
                            std::size_t actual_bytes)
{
    cv::Mat src(rows, cols, CV_8UC1);
    fill_u8(src, seed);
    cv::Mat expected;
    cv::Canny(
        src,
        expected,
        threshold1,
        threshold2,
        aperture_size,
        l2_gradient);
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_imgproc_deriv_kernels(int dx,
                                    int dy,
                                    int ksize,
                                    bool normalize,
                                    CoreDepthId depth,
                                    const void* actual_kx,
                                    std::size_t actual_kx_bytes,
                                    const void* actual_ky,
                                    std::size_t actual_ky_bytes)
{
    cv::Mat expected_x;
    cv::Mat expected_y;
    cv::getDerivKernels(
        expected_x,
        expected_y,
        dx,
        dy,
        ksize,
        normalize,
        cv_depth(depth));
    const double tolerance = depth == CoreDepthId::F32 ? 1e-7 : 1e-15;
    return matches_float_values(
               expected_x, actual_kx, actual_kx_bytes, tolerance) &&
           matches_float_values(
               expected_y, actual_ky, actual_ky_bytes, tolerance);
}

bool validate_imgproc_gabor_kernel(int width,
                                   int height,
                                   CoreDepthId depth,
                                   const void* actual_data,
                                   std::size_t actual_bytes)
{
    const cv::Mat expected = cv::getGaborKernel(
        cv::Size(width, height),
        2.0,
        0.3,
        4.0,
        0.8,
        0.0,
        cv_depth(depth));
    return matches_float_values(
        expected,
        actual_data,
        actual_bytes,
        depth == CoreDepthId::F32 ? 2e-6 : 2e-13);
}

bool validate_imgproc_hanning_window(int width,
                                     int height,
                                     CoreDepthId depth,
                                     const void* actual_data,
                                     std::size_t actual_bytes)
{
    cv::Mat expected;
    cv::createHanningWindow(
        expected, cv::Size(width, height), cv_depth(depth));
    return matches_float_values(
        expected,
        actual_data,
        actual_bytes,
        depth == CoreDepthId::F32 ? 2e-6 : 2e-13);
}

bool validate_imgproc_integral_u8(int rows,
                                  int cols,
                                  int channels,
                                  std::uint32_t seed,
                                  CoreDepthId output_depth,
                                  const void* actual_data,
                                  std::size_t actual_bytes)
{
    cv::Mat src(rows, cols, CV_MAKETYPE(CV_8U, channels));
    fill_u8(src, seed);
    cv::Mat expected;
    cv::integral(src, expected, cv_depth(output_depth));
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_imgproc_derivative_filters_u8(int rows,
                                            int cols,
                                            int channels,
                                            std::uint32_t seed,
                                            const void* actual_scharr,
                                            std::size_t actual_scharr_bytes,
                                            const void* actual_laplacian,
                                            std::size_t actual_laplacian_bytes)
{
    cv::Mat src(rows, cols, CV_MAKETYPE(CV_8U, channels));
    fill_u8(src, seed);
    cv::Mat expected_scharr;
    cv::Mat expected_laplacian;
    cv::Scharr(
        src, expected_scharr, CV_16S, 1, 0, 1.0, 0.0, cv::BORDER_REFLECT_101);
    cv::Laplacian(
        src, expected_laplacian, CV_16S, 3, 1.0, 0.0, cv::BORDER_REFLECT_101);
    return matches_bytes(
               expected_scharr,
               actual_scharr,
               actual_scharr_bytes,
               0) &&
           matches_bytes(
               expected_laplacian,
               actual_laplacian,
               actual_laplacian_bytes,
               0);
}

bool validate_imgproc_spatial_gradient_u8(int rows,
                                          int cols,
                                          std::uint32_t seed,
                                          const void* actual_dx,
                                          std::size_t actual_dx_bytes,
                                          const void* actual_dy,
                                          std::size_t actual_dy_bytes)
{
    cv::Mat src(rows, cols, CV_8UC1);
    fill_u8(src, seed);
    cv::Mat expected_x;
    cv::Mat expected_y;
    cv::spatialGradient(
        src, expected_x, expected_y, 3, cv::BORDER_REFLECT_101);
    return matches_bytes(expected_x, actual_dx, actual_dx_bytes, 0) &&
           matches_bytes(expected_y, actual_dy, actual_dy_bytes, 0);
}

bool validate_imgproc_sqr_box_filter_u8(int rows,
                                        int cols,
                                        int channels,
                                        std::uint32_t seed,
                                        const void* actual_data,
                                        std::size_t actual_bytes)
{
    cv::Mat src(rows, cols, CV_MAKETYPE(CV_8U, channels));
    fill_u8(src, seed);
    cv::Mat expected;
    cv::sqrBoxFilter(
        src,
        expected,
        CV_64F,
        cv::Size(7, 5),
        cv::Point(-1, -1),
        true,
        cv::BORDER_REFLECT_101);
    return matches_float_values(
        expected, actual_data, actual_bytes, 2e-13);
}

bool validate_imgproc_intensity_u8(ImgprocIntensityOpId op,
                                   int rows,
                                   int cols,
                                   std::uint32_t seed,
                                   const void* actual_data,
                                   std::size_t actual_bytes)
{
    const bool color_source =
        op == ImgprocIntensityOpId::BilateralU8 ||
        op == ImgprocIntensityOpId::StackBlurU8;
    cv::Mat src(
        rows,
        cols,
        color_source ? CV_8UC3 : CV_8UC1);
    fill_u8(src, seed);
    cv::Mat expected;
    int tolerance = 0;
    switch (op)
    {
        case ImgprocIntensityOpId::MedianU8:
            cv::medianBlur(src, expected, 5);
            break;
        case ImgprocIntensityOpId::BilateralU8:
            cv::bilateralFilter(
                src,
                expected,
                5,
                35.0,
                2.0,
                cv::BORDER_REFLECT_101);
            tolerance = 1;
            break;
        case ImgprocIntensityOpId::StackBlurU8:
            cv::stackBlur(src, expected, cv::Size(5, 3));
            tolerance = 2;
            break;
        case ImgprocIntensityOpId::AdaptiveMeanU8:
        case ImgprocIntensityOpId::AdaptiveMean11U8:
            cv::adaptiveThreshold(
                src,
                expected,
                200.0,
                cv::ADAPTIVE_THRESH_MEAN_C,
                cv::THRESH_BINARY,
                op == ImgprocIntensityOpId::AdaptiveMean11U8 ? 11 : 5,
                2.25);
            tolerance = 1;
            break;
        case ImgprocIntensityOpId::AdaptiveGaussianU8:
            cv::adaptiveThreshold(
                src,
                expected,
                200.0,
                cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                cv::THRESH_BINARY_INV,
                5,
                -1.25);
            tolerance = 1;
            break;
        case ImgprocIntensityOpId::ThresholdMaskU8:
        {
            cv::Mat mask(rows, cols, CV_8UC1);
            fill_mask(mask);
            expected.create(src.size(), src.type());
            expected.setTo(cv::Scalar::all(17));
            cv::thresholdWithMask(
                src,
                expected,
                mask,
                110.0,
                200.0,
                cv::THRESH_BINARY);
            break;
        }
        case ImgprocIntensityOpId::EqualizeHistU8:
            cv::equalizeHist(src, expected);
            break;
        case ImgprocIntensityOpId::ColorMapJetU8:
            cv::applyColorMap(src, expected, cv::COLORMAP_JET);
            tolerance = 1;
            break;
        case ImgprocIntensityOpId::ColorMapUserU8:
        {
            cv::Mat lookup(256, 1, CV_8UC3);
            for (int i = 0; i < 256; ++i)
            {
                lookup.at<cv::Vec3b>(i, 0) =
                    cv::Vec3b(
                        static_cast<uchar>(i),
                        static_cast<uchar>(255 - i),
                        17);
            }
            cv::applyColorMap(src, expected, lookup);
            break;
        }
    }
    return matches_bytes(
        expected, actual_data, actual_bytes, tolerance);
}

bool validate_imgproc_pyramid_color_u8(ImgprocPyramidColorOpId op,
                                       int rows,
                                       int cols,
                                       std::uint32_t seed,
                                       const void* actual_data,
                                       std::size_t actual_bytes)
{
    const bool demosaic =
        op == ImgprocPyramidColorOpId::DemosaicBgU8 ||
        op == ImgprocPyramidColorOpId::DemosaicGbU8 ||
        op == ImgprocPyramidColorOpId::DemosaicRgU8 ||
        op == ImgprocPyramidColorOpId::DemosaicGrU8;
    cv::Mat src(
        rows, cols, demosaic ? CV_8UC1 : CV_8UC3);
    fill_u8(src, seed);
    cv::Mat expected;
    int tolerance = 0;
    switch (op)
    {
        case ImgprocPyramidColorOpId::AccumulateU8:
        case ImgprocPyramidColorOpId::AccumulateSquareU8:
        case ImgprocPyramidColorOpId::AccumulateProductU8:
        case ImgprocPyramidColorOpId::AccumulateWeightedU8:
        {
            cv::Mat mask(rows, cols, CV_8UC1);
            fill_mask(mask);
            expected = cv::Mat(rows, cols, CV_32FC3, cv::Scalar::all(1.0));
            if (op == ImgprocPyramidColorOpId::AccumulateU8)
            {
                cv::accumulate(src, expected);
            }
            else if (op == ImgprocPyramidColorOpId::AccumulateSquareU8)
            {
                cv::accumulateSquare(src, expected, mask);
            }
            else if (op == ImgprocPyramidColorOpId::AccumulateProductU8)
            {
                cv::Mat second(rows, cols, CV_8UC3);
                fill_u8(second, seed + 17u);
                cv::accumulateProduct(src, second, expected, mask);
            }
            else
            {
                cv::accumulateWeighted(src, expected, 0.375, mask);
            }
            return matches_float_values(
                expected, actual_data, actual_bytes, 1e-6);
        }
        case ImgprocPyramidColorOpId::BlendLinearU8:
        {
            cv::Mat second(rows, cols, CV_8UC3);
            fill_u8(second, seed + 17u);
            cv::Mat weight1(rows, cols, CV_32FC1);
            cv::Mat weight2(rows, cols, CV_32FC1);
            for (int y = 0; y < rows; ++y)
            {
                for (int x = 0; x < cols; ++x)
                {
                    weight1.at<float>(y, x) =
                        static_cast<float>((x + y) % 5) * 0.25f;
                    weight2.at<float>(y, x) =
                        static_cast<float>((2 * x + y + 1) % 7) * 0.2f;
                }
            }
            cv::blendLinear(src, second, weight1, weight2, expected);
            tolerance = 1;
            break;
        }
        case ImgprocPyramidColorOpId::PyrDownU8:
            cv::pyrDown(src, expected);
            tolerance = 1;
            break;
        case ImgprocPyramidColorOpId::PyrUpU8:
            cv::pyrUp(src, expected);
            tolerance = 1;
            break;
        case ImgprocPyramidColorOpId::TwoPlaneNv12U8:
        case ImgprocPyramidColorOpId::TwoPlaneNv21U8:
        {
            cv::Mat y_plane(rows, cols, CV_8UC1);
            cv::Mat uv_plane(rows / 2, cols / 2, CV_8UC2);
            fill_u8(y_plane, seed);
            fill_u8(uv_plane, seed + 17u);
            cv::cvtColorTwoPlane(
                y_plane,
                uv_plane,
                expected,
                op == ImgprocPyramidColorOpId::TwoPlaneNv12U8
                    ? cv::COLOR_YUV2BGR_NV12
                    : cv::COLOR_YUV2RGB_NV21);
            tolerance = 1;
            break;
        }
        case ImgprocPyramidColorOpId::DemosaicBgU8:
            cv::demosaicing(src, expected, cv::COLOR_BayerBG2BGR);
            tolerance = 1;
            break;
        case ImgprocPyramidColorOpId::DemosaicGbU8:
            cv::demosaicing(src, expected, cv::COLOR_BayerGB2BGR);
            tolerance = 1;
            break;
        case ImgprocPyramidColorOpId::DemosaicRgU8:
            cv::demosaicing(src, expected, cv::COLOR_BayerRG2BGR);
            tolerance = 1;
            break;
        case ImgprocPyramidColorOpId::DemosaicGrU8:
            cv::demosaicing(src, expected, cv::COLOR_BayerGR2BGR);
            tolerance = 1;
            break;
    }
    return matches_bytes(
        expected, actual_data, actual_bytes, tolerance);
}

bool validate_padded_image(PaddedOp op, const void* actual, std::size_t bytes)
{
    const bool yuv = op == PaddedOp::Nv12 || op == PaddedOp::Nv21;
    cv::Mat storage(yuv ? 12 : 9, 40, CV_8UC1);
    for (int i = 0; i < storage.rows * storage.cols; ++i)
        storage.data[i] = static_cast<unsigned char>(i * 37 + 11);
    const cv::Mat src = storage.colRange(1, yuv ? 35 : 36);
    cv::Mat expected;
    if (yuv)
        cv::cvtColor(src, expected, op == PaddedOp::Nv12 ? cv::COLOR_YUV2BGR_NV12 : cv::COLOR_YUV2BGR_NV21);
    else if (op == PaddedOp::Erode)
        cv::erode(src, expected, cv::Mat(), cv::Point(-1, -1), 1, cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
    else if (op == PaddedOp::Dilate)
        cv::dilate(src, expected, cv::Mat(), cv::Point(-1, -1), 1, cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
    else
    {
        const int method = op == PaddedOp::Gradient ? cv::MORPH_GRADIENT
                         : op == PaddedOp::TopHat ? cv::MORPH_TOPHAT : cv::MORPH_BLACKHAT;
        cv::morphologyEx(src, expected, method, cv::Mat(), cv::Point(-1, -1), 1,
                         cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
    }
    return matches_bytes(expected, actual, bytes, 0);
}

bool validate_roi_filter(RoiFilter op, int top, int left, int border,
                         const void* actual, std::size_t bytes)
{
    cv::Mat parent(5, 5, CV_8UC1);
    for (int i = 0; i < 25; ++i)
        parent.data[i] = static_cast<unsigned char>(i);
    if (op == RoiFilter::GaussianTie)
    {
        parent.setTo(0);
        parent.data[12] = 2;
    }
    const cv::Mat roi = parent(cv::Rect(left, top, 3, 3));
    cv::Mat expected;
    if (op == RoiFilter::Pad)
        cv::copyMakeBorder(roi, expected, 1, 1, 1, 1, border);
    else if (op == RoiFilter::Box)
        cv::boxFilter(roi, expected, -1, cv::Size(3, 3), cv::Point(-1, -1), true, border);
    else
        cv::GaussianBlur(roi, expected, cv::Size(3, 3), 0, 0, border);
    return matches_bytes(expected, actual, bytes, 0);
}

bool validate_resize_f32(int rows, int cols, int channels, void* src, std::size_t step,
                          int width, int height, double fx, double fy, int method,
                          int out_rows, int out_cols, const void* actual, std::size_t bytes)
{
    cv::Mat input(rows, cols, CV_MAKETYPE(CV_32F, channels), src, step);
    cv::Mat expected;
    cv::resize(input, expected, cv::Size(width, height), fx, fy, method);
    if (method == cv::INTER_LINEAR)
    {
        if (expected.rows != out_rows || expected.cols != out_cols ||
            bytes != expected.total() * expected.elemSize())
            return false;
        const cv::Mat output(out_rows, out_cols, expected.type(), const_cast<void*>(actual));
        return cv::checkRange(output) && cv::norm(expected, output, cv::NORM_INF) <= 1e-5;
    }
    return expected.rows == out_rows && expected.cols == out_cols &&
           matches_bytes(expected, actual, bytes, 0);
}

bool validate_resize_scale(double fx, double fy, int method, int rows, int cols,
                           const void* actual, std::size_t bytes)
{
    cv::Mat src(5, 5, CV_8UC1), expected;
    fill_u8(src, 123u);
    try
    {
        cv::resize(src, expected, cv::Size(), fx, fy, method);
    }
    catch (const cv::Exception&)
    {
        return actual == nullptr;
    }
    return expected.rows == rows && expected.cols == cols &&
           matches_bytes(expected, actual, bytes, method == cv::INTER_LINEAR ? 1 : 0);
}

bool validate_imgproc_resize_linear_u8(int src_rows,
                                       int src_cols,
                                       int dst_rows,
                                       int dst_cols,
                                       int channels,
                                       std::uint32_t seed,
                                       const void* actual_data,
                                       std::size_t actual_bytes)
{
    cv::Mat src(src_rows, src_cols, CV_MAKETYPE(CV_8U, channels));
    fill_u8(src, seed);

    cv::Mat expected;
    cv::resize(src, expected, cv::Size(dst_cols, dst_rows), 0.0, 0.0, cv::INTER_LINEAR);
    return matches_bytes(expected, actual_data, actual_bytes, 1);
}

bool validate_imgproc_resize_linear_u8_exact(int src_rows,
                                             int src_cols,
                                             int dst_rows,
                                             int dst_cols,
                                             int channels,
                                             std::uint32_t seed,
                                             const void* actual_data,
                                             std::size_t actual_bytes)
{
    cv::Mat src(src_rows, src_cols, CV_MAKETYPE(CV_8U, channels));
    fill_u8(src, seed);

    cv::Mat expected;
    cv::resize(
        src, expected, cv::Size(dst_cols, dst_rows),
        0.0, 0.0, cv::INTER_LINEAR);
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_bgr2rgb_f32(int rows, int cols, std::uint32_t seed,
                          const void* actual_data, std::size_t actual_bytes)
{
    cv::Mat src(rows, cols, CV_32FC3), expected;
    fill_f32(src, seed);
    cv::cvtColor(src, expected, cv::COLOR_BGR2RGB);
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_imgproc_hot_cvtcolor_u8(ImgprocHotColorOpId op,
                                      int rows,
                                      int cols,
                                      std::uint32_t seed,
                                      const void* actual_data,
                                      std::size_t actual_bytes)
{
    const bool input_has_alpha = op == ImgprocHotColorOpId::BgraToGray;
    cv::Mat src(
        rows,
        cols,
        input_has_alpha ? CV_8UC4 : CV_8UC3);
    fill_u8(src, seed);
    int code = cv::COLOR_BGR2RGB;
    int tolerance = 0;
    switch (op)
    {
        case ImgprocHotColorOpId::BgrToRgb:
            code = cv::COLOR_BGR2RGB;
            break;
        case ImgprocHotColorOpId::BgrToBgra:
            code = cv::COLOR_BGR2BGRA;
            break;
        case ImgprocHotColorOpId::BgraToGray:
            code = cv::COLOR_BGRA2GRAY;
            tolerance = 1;
            break;
        case ImgprocHotColorOpId::BgrToYuv:
            code = cv::COLOR_BGR2YUV;
            tolerance = 1;
            break;
        case ImgprocHotColorOpId::YuvToBgr:
            code = cv::COLOR_YUV2BGR;
            tolerance = 1;
            break;
    }
    cv::Mat expected;
    cv::cvtColor(src, expected, code);
    return matches_bytes(
        expected, actual_data, actual_bytes, tolerance);
}

bool validate_imgproc_sobel3_u8(int rows,
                                int cols,
                                int channels,
                                std::uint32_t seed,
                                int dx,
                                int dy,
                                const void* actual_data,
                                std::size_t actual_bytes)
{
    cv::Mat src(rows, cols, CV_MAKETYPE(CV_8U, channels));
    fill_u8(src, seed);
    cv::Mat expected;
    cv::Sobel(
        src,
        expected,
        CV_16S,
        dx,
        dy,
        3,
        1.0,
        0.0,
        cv::BORDER_REPLICATE);
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_imgproc_geometry_matrices(const double* actual_rotation,
                                        const double* actual_affine,
                                        const double* actual_perspective,
                                        const double* actual_inverse)
{
    const auto matches = [](const double* expected,
                            const double* actual,
                            std::size_t count,
                            double tolerance) {
        for (std::size_t index = 0; index < count; ++index)
        {
            if (std::abs(expected[index] - actual[index]) > tolerance)
            {
                std::cerr
                    << "geometry matrix mismatch at " << index
                    << ": expected=" << expected[index]
                    << ", actual=" << actual[index] << '\n';
                return false;
            }
        }
        return true;
    };

    const cv::Matx23d rotation =
        cv::getRotationMatrix2D_(
            cv::Point2f(12.5f, -7.25f),
            37.0,
            0.75);
    const cv::Point2f affine_source[] = {
        cv::Point2f(0.0f, 0.0f),
        cv::Point2f(4.0f, 0.0f),
        cv::Point2f(0.0f, 3.0f)};
    const cv::Point2f affine_target[] = {
        cv::Point2f(5.0f, -2.0f),
        cv::Point2f(13.0f, -6.0f),
        cv::Point2f(6.5f, 7.0f)};
    const cv::Mat affine =
        cv::getAffineTransform(affine_source, affine_target);

    const cv::Point2f perspective_source[] = {
        cv::Point2f(0.0f, 0.0f),
        cv::Point2f(8.0f, 0.0f),
        cv::Point2f(8.0f, 6.0f),
        cv::Point2f(0.0f, 6.0f)};
    const cv::Point2f perspective_target[] = {
        cv::Point2f(1.0f, 2.0f),
        cv::Point2f(9.0f, 1.0f),
        cv::Point2f(7.5f, 8.0f),
        cv::Point2f(-0.5f, 6.5f)};
    const cv::Mat perspective =
        cv::getPerspectiveTransform(
            perspective_source,
            perspective_target);

    cv::Mat inverse;
    cv::invertAffineTransform(affine, inverse);
    return matches(rotation.val, actual_rotation, 6, 1e-12) &&
        matches(affine.ptr<double>(), actual_affine, 6, 1e-12) &&
        matches(
            perspective.ptr<double>(),
            actual_perspective,
            9,
            1e-10) &&
        matches(inverse.ptr<double>(), actual_inverse, 6, 1e-12);
}

bool validate_imgproc_geometry_sampling(
    ImgprocGeometrySamplingOpId op,
    std::uint32_t seed,
    const void* actual_data,
    std::size_t actual_bytes)
{
    cv::Mat source(9, 11, CV_8UC3);
    fill_u8(source, seed);
    cv::Mat expected;
    switch (op)
    {
        case ImgprocGeometrySamplingOpId::RemapFloatU8:
        case ImgprocGeometrySamplingOpId::RemapFixedU8:
        {
            cv::Mat map_x(7, 9, CV_32FC1);
            cv::Mat map_y(7, 9, CV_32FC1);
            for (int row = 0; row < map_x.rows; ++row)
            {
                for (int col = 0; col < map_x.cols; ++col)
                {
                    map_x.at<float>(row, col) =
                        static_cast<float>(col) + 0.28125f;
                    map_y.at<float>(row, col) =
                        static_cast<float>(row) - 0.34375f;
                }
            }
            if (op == ImgprocGeometrySamplingOpId::RemapFloatU8)
            {
                cv::remap(
                    source,
                    expected,
                    map_x,
                    map_y,
                    cv::INTER_LINEAR,
                    cv::BORDER_REFLECT_101);
            }
            else
            {
                cv::Mat fixed_coordinates;
                cv::Mat fixed_fractions;
                cv::convertMaps(
                    map_x,
                    map_y,
                    fixed_coordinates,
                    fixed_fractions,
                    CV_16SC2);
                cv::remap(
                    source,
                    expected,
                    fixed_coordinates,
                    fixed_fractions,
                    cv::INTER_LINEAR,
                    cv::BORDER_REFLECT_101);
            }
            return matches_bytes(
                expected,
                actual_data,
                actual_bytes,
                1);
        }
        case ImgprocGeometrySamplingOpId::WarpAffineTranslationU8:
        {
            cv::Mat matrix(2, 3, CV_32FC1);
            const float matrix_values[] = {
                1.0f, 0.0f, -1.25f,
                0.0f, 1.0f, 0.75f};
            std::memcpy(
                matrix.data,
                matrix_values,
                sizeof(matrix_values));
            cv::warpAffine(
                source,
                expected,
                matrix,
                cv::Size(9, 7),
                cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                cv::BORDER_REPLICATE);
            return matches_bytes(
                expected,
                actual_data,
                actual_bytes,
                0);
        }
        case ImgprocGeometrySamplingOpId::WarpAffineTranslationF32:
        {
            cv::Mat source_f32(9, 11, CV_32FC4);
            fill_f32(source_f32, seed + 4u);
            cv::Mat matrix(2, 3, CV_32FC1);
            const float matrix_values[] = {
                1.0f, 0.0f, -1.25f,
                0.0f, 1.0f, 0.75f};
            std::memcpy(
                matrix.data,
                matrix_values,
                sizeof(matrix_values));
            cv::warpAffine(
                source_f32,
                expected,
                matrix,
                cv::Size(9, 7),
                cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                cv::BORDER_REPLICATE);
            return matches_float_values(
                expected,
                actual_data,
                actual_bytes,
                1e-5);
        }
        case ImgprocGeometrySamplingOpId::WarpPerspectiveExtremeU8:
        {
            cv::Mat matrix = cv::Mat::eye(3, 3, CV_64FC1);
            matrix.at<double>(0, 2) = 4294967296.;
            matrix.at<double>(1, 2) = -4294967296.;
            matrix.at<double>(2, 0) = 0.001;
            cv::warpPerspective(source, expected, matrix, cv::Size(9, 7),
                                cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_REFLECT_101);
            return matches_bytes(expected, actual_data, actual_bytes, 0);
        }
        case ImgprocGeometrySamplingOpId::WarpPerspectiveU8:
        {
            cv::Mat matrix = cv::Mat::eye(3, 3, CV_64FC1);
            matrix.at<double>(0, 1) = 0.1;
            matrix.at<double>(0, 2) = 0.25;
            matrix.at<double>(1, 0) = -0.05;
            matrix.at<double>(1, 2) = 0.5;
            matrix.at<double>(2, 0) = 0.002;
            matrix.at<double>(2, 1) = -0.003;
            cv::warpPerspective(
                source,
                expected,
                matrix,
                cv::Size(9, 7),
                cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                cv::BORDER_REFLECT_101);
            return matches_bytes(
                expected,
                actual_data,
                actual_bytes,
                1);
        }
        case ImgprocGeometrySamplingOpId::RectSubPixU8:
            cv::getRectSubPix(
                source,
                cv::Size(7, 5),
                cv::Point2f(0.25f, 0.75f),
                expected);
            return matches_bytes(
                expected,
                actual_data,
                actual_bytes,
                1);
        case ImgprocGeometrySamplingOpId::RectSubPixU8F32:
            cv::getRectSubPix(
                source,
                cv::Size(7, 5),
                cv::Point2f(4.25f, 3.75f),
                expected,
                CV_32F);
            return matches_float_values(
                expected,
                actual_data,
                actual_bytes,
                1e-4);
    }
    return false;
}

bool validate_phase2_random_zero_stddev(const void* actual_data,
                                        std::size_t actual_bytes)
{
    cv::Mat expected(3, 5, CV_8UC4);
    cv::randn(expected,
              cv::Scalar(-10.0, 12.6, 300.0, 42.0),
              cv::Scalar::all(0.0));
    return matches_bytes(expected, actual_data, actual_bytes, 0);
}

bool validate_affine_f32_c3_to_c4(int rows, int cols, void* src, std::size_t step,
                                  void* matrix, const void* actual, std::size_t bytes)
{
    cv::Mat input(rows, cols, CV_32FC3, src, step);
    cv::Mat coefficients(4, 4, CV_64FC1, matrix);
    cv::Mat expected;
    cv::transform(input, expected, coefficients);
    return matches_float_values(expected, actual, bytes, 1e-6);
}

bool validate_phase2_transform(const void* actual_data,
                               std::size_t actual_bytes)
{
    cv::Mat source(3, 4, CV_32FC2);
    for (int row = 0; row < source.rows; ++row)
    {
        for (int column = 0; column < source.cols; ++column)
        {
            source.at<cv::Vec2f>(row, column) = cv::Vec2f(
                static_cast<float>(column + row * 0.25),
                static_cast<float>(2 * column - row * 0.5));
        }
    }
    cv::Mat matrix = (cv::Mat_<double>(3, 3) <<
        2.0, -1.0, 3.0,
        0.5, 4.0, -2.0,
        -1.0, 0.25, 7.0);
    cv::Mat expected;
    cv::transform(source, expected, matrix);
    return matches_float_values(expected, actual_data, actual_bytes, 1e-6);
}

bool validate_phase2_perspective_transform(const void* actual_data,
                                           std::size_t actual_bytes)
{
    cv::Mat source(1, 4, CV_64FC2);
    source.at<cv::Vec2d>(0, 0) = cv::Vec2d(1.0, 2.0);
    source.at<cv::Vec2d>(0, 1) = cv::Vec2d(3.0, 4.0);
    source.at<cv::Vec2d>(0, 2) = cv::Vec2d(-2.0, 5.0);
    source.at<cv::Vec2d>(0, 3) = cv::Vec2d(
        std::numeric_limits<double>::quiet_NaN(), 1.0);
    cv::Mat matrix = (cv::Mat_<double>(3, 3) <<
        2.0, 0.5, 3.0,
        -1.0, 3.0, -2.0,
        1.0, 0.25, -1.0);
    cv::Mat expected;
    cv::perspectiveTransform(source, expected, matrix);
    return matches_float_values(expected, actual_data, actual_bytes, 1e-12);
}

bool validate_phase2_connected_components(int connectivity,
                                          const void* actual_labels,
                                          std::size_t labels_bytes,
                                          const void* actual_stats,
                                          std::size_t stats_bytes,
                                          const void* actual_centroids,
                                          std::size_t centroids_bytes,
                                          int actual_count)
{
    cv::Mat image(7, 9, CV_8UC1, cv::Scalar(0));
    for (int row = 0; row < image.rows; ++row)
    {
        for (int column = 0; column < image.cols; ++column)
        {
            if (((row * column + column + 2 * row) % 7) < 2)
                image.at<unsigned char>(row, column) = 255;
        }
    }
    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int count = cv::connectedComponentsWithStats(
        image, labels, stats, centroids, connectivity, CV_32S, cv::CCL_WU);
    return actual_count == count &&
           matches_bytes(labels, actual_labels, labels_bytes, 0) &&
           matches_bytes(stats, actual_stats, stats_bytes, 0) &&
           matches_f64_values(centroids, actual_centroids, centroids_bytes, 1e-12);
}

bool validate_patch_nans(int rows, int cols, void* source, std::size_t step,
                         const void* actual, std::size_t bytes)
{
    cv::Mat expected = cv::Mat(rows, cols, CV_32FC1, source, step).clone();
    cv::patchNaNs(expected, -3.5);
    return matches_bytes(expected, actual, bytes, 0);
}

bool validate_phase2_contours(int mode,
                              int method,
                              int offset_x,
                              int offset_y,
                              const int* actual_xy,
                              const std::size_t* actual_sizes,
                              std::size_t actual_contour_count)
{
    cv::Mat image(9, 11, CV_8UC1, cv::Scalar(0));
    cv::rectangle(image, cv::Rect(1, 1, 7, 6), cv::Scalar(255), cv::FILLED);
    cv::rectangle(image, cv::Rect(3, 2, 3, 3), cv::Scalar(0), cv::FILLED);
    image.at<unsigned char>(7, 9) = 255;
    image.at<unsigned char>(8, 10) = 255;
    return validate_contour_mask(image.rows, image.cols, image.data, image.step,
                                 mode, method, offset_x, offset_y, actual_xy,
                                 actual_sizes, actual_contour_count);
}

bool validate_contour_mask(int rows, int cols, void* source, std::size_t step,
                           int mode, int method, int offset_x, int offset_y,
                           const int* actual_xy, const std::size_t* actual_sizes,
                           std::size_t actual_contour_count)
{
    cv::Mat image(rows, cols, CV_8UC1, source, step);
    std::vector<std::vector<cv::Point>> expected;
    cv::findContours(image, expected, mode, method, cv::Point(offset_x, offset_y));
    if (expected.size() != actual_contour_count ||
        (actual_contour_count != 0 && (actual_xy == nullptr || actual_sizes == nullptr)))
    {
        std::cerr << "contour count expected=" << expected.size()
                  << " actual=" << actual_contour_count << "\n";
        return false;
    }
    std::size_t scalar_offset = 0;
    for (std::size_t contour = 0; contour < expected.size(); ++contour)
    {
        if (expected[contour].size() != actual_sizes[contour])
        {
            std::cerr << "contour " << contour << " size expected="
                      << expected[contour].size() << " actual="
                      << actual_sizes[contour] << "\n";
            return false;
        }
        for (const cv::Point& point : expected[contour])
        {
            const int actual_x = actual_xy[scalar_offset++];
            const int actual_y = actual_xy[scalar_offset++];
            if (actual_x != point.x || actual_y != point.y)
            {
                std::cerr << "contour " << contour << " point mismatch expected=("
                          << point.x << "," << point.y << ") actual=("
                          << actual_x << "," << actual_y << ")\n";
                return false;
            }
        }
    }
    return true;
}

bool validate_phase2_shapes(const int* actual_rect,
                            const double* actual_scalars,
                            const int* actual_approx_xy,
                            std::size_t actual_approx_count,
                            const int* actual_hull_xy,
                            std::size_t actual_hull_count,
                            bool actual_convex,
                            const double* actual_moments)
{
    const std::vector<cv::Point> points = {
        cv::Point(1, 1), cv::Point(6, 1), cv::Point(7, 3),
        cv::Point(5, 6), cv::Point(3, 5), cv::Point(1, 6), cv::Point(2, 3)};
    const cv::Rect rect = cv::boundingRect(points);
    const double scalars[] = {
        cv::contourArea(points, false), cv::contourArea(points, true),
        cv::arcLength(points, false), cv::arcLength(points, true)};
    std::vector<cv::Point> approximate;
    cv::approxPolyDP(points, approximate, 0.75, true);
    std::vector<cv::Point> hull;
    cv::convexHull(points, hull, false, true);
    const bool convex = cv::isContourConvex(points);
    const cv::Moments moments = cv::moments(points);
    const double moment_values[] = {
        moments.m00, moments.m10, moments.m01, moments.m20, moments.m11, moments.m02,
        moments.m30, moments.m21, moments.m12, moments.m03,
        moments.mu20, moments.mu11, moments.mu02, moments.mu30, moments.mu21,
        moments.mu12, moments.mu03, moments.nu20, moments.nu11, moments.nu02,
        moments.nu30, moments.nu21, moments.nu12, moments.nu03};
    const int rect_values[] = {rect.x, rect.y, rect.width, rect.height};
    if (actual_rect == nullptr || actual_scalars == nullptr ||
        actual_moments == nullptr || actual_approx_count != approximate.size() ||
        actual_hull_count != hull.size() || actual_convex != convex)
    {
        std::cerr << "shape metadata mismatch approx=" << approximate.size()
                  << "/" << actual_approx_count << " hull=" << hull.size()
                  << "/" << actual_hull_count << " convex=" << convex
                  << "/" << actual_convex << "\n";
        return false;
    }
    for (int index = 0; index < 4; ++index)
    {
        if (actual_rect[index] != rect_values[index] ||
            !nearly_equal(scalars[index], actual_scalars[index], 1e-7))
        {
            std::cerr << "shape rect/scalar mismatch index=" << index
                      << " expected rect=" << rect_values[index]
                      << " actual=" << actual_rect[index]
                      << " expected scalar=" << scalars[index]
                      << " actual=" << actual_scalars[index] << "\n";
            return false;
        }
    }
    for (std::size_t index = 0; index < approximate.size(); ++index)
    {
        if (actual_approx_xy[index * 2] != approximate[index].x ||
            actual_approx_xy[index * 2 + 1] != approximate[index].y)
        {
            std::cerr << "approx point mismatch index=" << index << " expected=("
                      << approximate[index].x << "," << approximate[index].y
                      << ") actual=(" << actual_approx_xy[index * 2] << ","
                      << actual_approx_xy[index * 2 + 1] << ")\n";
            return false;
        }
    }
    for (std::size_t index = 0; index < hull.size(); ++index)
    {
        if (actual_hull_xy[index * 2] != hull[index].x ||
            actual_hull_xy[index * 2 + 1] != hull[index].y)
        {
            std::cerr << "hull point mismatch index=" << index << " expected=("
                      << hull[index].x << "," << hull[index].y << ") actual=("
                      << actual_hull_xy[index * 2] << ","
                      << actual_hull_xy[index * 2 + 1] << ")\n";
            return false;
        }
    }
    for (int index = 0; index < 24; ++index)
    {
        if (!nearly_equal(moment_values[index], actual_moments[index], 1e-12))
        {
            std::cerr << "moment mismatch index=" << index << " expected="
                      << moment_values[index] << " actual="
                      << actual_moments[index] << "\n";
            return false;
        }
    }
    return true;
}

bool validate_phase2_histogram(const void* actual_histogram,
                               std::size_t histogram_bytes,
                               const double* actual_comparisons)
{
    cv::Mat image(5, 7, CV_32FC3);
    cv::Mat mask(5, 7, CV_8UC1);
    for (int row = 0; row < image.rows; ++row)
    {
        for (int column = 0; column < image.cols; ++column)
        {
            image.at<cv::Vec3f>(row, column) = cv::Vec3f(
                static_cast<float>(column - row),
                static_cast<float>(column * 0.75 + row * 1.25),
                static_cast<float>(100 + column));
            mask.at<unsigned char>(row, column) =
                (row + 2 * column) % 3 != 0 ? 255 : 0;
        }
    }
    const int channel = 1;
    const int bins = 8;
    const float range_data[] = {0.0f, 12.0f};
    const float* ranges[] = {range_data};
    cv::Mat expected;
    cv::calcHist(&image, 1, &channel, mask, expected, 1, &bins, ranges, true, false);
    cv::Mat other(8, 1, CV_32FC1);
    for (int index = 0; index < 8; ++index)
        other.at<float>(index, 0) = static_cast<float>(index + 1);
    const double comparisons[] = {
        cv::compareHist(expected, other, cv::HISTCMP_CORREL),
        cv::compareHist(expected, other, cv::HISTCMP_CHISQR),
        cv::compareHist(expected, other, cv::HISTCMP_INTERSECT),
        cv::compareHist(expected, other, cv::HISTCMP_BHATTACHARYYA)};
    if (!matches_float_values(expected, actual_histogram, histogram_bytes, 0.0) ||
        actual_comparisons == nullptr)
        return false;
    for (int index = 0; index < 4; ++index)
        if (!nearly_equal(comparisons[index], actual_comparisons[index], 1e-12))
            return false;
    return true;
}

bool validate_phase2_template_match(int method,
                                    const void* actual_data,
                                    std::size_t actual_bytes)
{
    cv::Mat image(8, 10, CV_32FC1);
    for (int row = 0; row < image.rows; ++row)
        for (int column = 0; column < image.cols; ++column)
            image.at<float>(row, column) =
                static_cast<float>(std::sin(row * 0.3) + std::cos(column * 0.2) + row * column * 0.01);
    cv::Mat templ = image(cv::Rect(3, 2, 4, 3));
    cv::Mat expected;
    cv::matchTemplate(image, templ, expected, method);
    return matches_float_values(expected, actual_data, actual_bytes, 2e-5);
}

bool validate_phase2_template_match_u8_roi(int method,
                                           const void* actual_data,
                                           std::size_t actual_bytes)
{
    cv::Mat storage(9, 79, CV_8UC1);
    for (int row = 0; row < storage.rows; ++row)
        for (int column = 0; column < storage.cols; ++column)
            storage.at<unsigned char>(row, column) =
                static_cast<unsigned char>(
                    (row * 31 + column * 17 + row * column * 3) & 255);
    cv::Mat image = storage(cv::Range(1, 9), cv::Range(1, 79));
    cv::Mat templ = image(cv::Range(2, 7), cv::Range(3, 70));
    cv::Mat expected;
    cv::matchTemplate(image, templ, expected, method);
    return matches_float_values(expected, actual_data, actual_bytes, 2e-5);
}

}  // namespace cvh_test_opencv_contract
