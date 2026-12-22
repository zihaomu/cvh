#pragma once

#include "cvh.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace cvh;

namespace
{

int max_abs_diff_u8(const Mat& a, const Mat& b)
{
    if (a.type() != b.type() || a.size[0] != b.size[0] || a.size[1] != b.size[1])
    {
        return 255;
    }

    const size_t count = static_cast<size_t>(a.size[1]) * a.channels();
    int max_diff = 0;
    for (int y = 0; y < a.size[0]; ++y)
    {
        const auto* pa = reinterpret_cast<const uchar*>(a.data + y * a.step(0));
        const auto* pb = reinterpret_cast<const uchar*>(b.data + y * b.step(0));
        for (size_t i = 0; i < count; ++i)
            max_diff = std::max(max_diff, std::abs(pa[i] - pb[i]));
    }
    return max_diff;
}

float max_abs_diff_f32(const Mat& a, const Mat& b)
{
    if (a.type() != b.type() || a.size[0] != b.size[0] || a.size[1] != b.size[1])
    {
        return 1e9f;
    }
    CV_Assert(a.depth() == CV_32F);
    const size_t count = static_cast<size_t>(a.size[1]) * a.channels();
    float max_diff = 0;
    for (int y = 0; y < a.size[0]; ++y)
    {
        const auto* pa = reinterpret_cast<const float*>(a.data + y * a.step(0));
        const auto* pb = reinterpret_cast<const float*>(b.data + y * b.step(0));
        for (size_t i = 0; i < count; ++i)
            max_diff = std::max(max_diff, std::abs(pa[i] - pb[i]));
    }
    return max_diff;
}

double l2_norm_diff_f32(const Mat& a, const Mat& b)
{
    if (a.type() != b.type() || a.size[0] != b.size[0] || a.size[1] != b.size[1])
    {
        return 1e12;
    }
    CV_Assert(a.depth() == CV_32F);
    const size_t count = a.total() * static_cast<size_t>(a.channels());
    const float* pa = reinterpret_cast<const float*>(a.data);
    const float* pb = reinterpret_cast<const float*>(b.data);

    double sum_sq = 0.0;
    for (size_t i = 0; i < count; ++i)
    {
        const double diff = static_cast<double>(pa[i]) - static_cast<double>(pb[i]);
        sum_sq += diff * diff;
    }
    return std::sqrt(sum_sq);
}

int normalize_border_type(int borderType)
{
    return borderType & (~BORDER_ISOLATED);
}

int border_interpolate(int p, int len, int borderType)
{
    if (static_cast<unsigned>(p) < static_cast<unsigned>(len))
    {
        return p;
    }

    if (borderType == BORDER_CONSTANT)
    {
        return -1;
    }

    if (borderType == BORDER_REPLICATE)
    {
        return p < 0 ? 0 : (len - 1);
    }

    if (borderType == BORDER_REFLECT || borderType == BORDER_REFLECT_101)
    {
        if (len == 1)
        {
            return 0;
        }

        const int delta = borderType == BORDER_REFLECT_101 ? 1 : 0;
        while (p < 0 || p >= len)
        {
            if (p < 0)
            {
                p = -p - 1 + delta;
            }
            else
            {
                p = len - 1 - (p - len) - delta;
            }
        }
        return p;
    }

    return -1;
}

Mat box_filter_reference_u8(const Mat& src, Size ksize, Point anchor, bool normalize, int borderType)
{
    CV_Assert(src.depth() == CV_8U);
    CV_Assert(src.dims == 2);
    CV_Assert(ksize.width > 0 && ksize.height > 0);

    const int rows = src.size[0];
    const int cols = src.size[1];
    const int channels = src.channels();
    const size_t src_step = src.step(0);

    const int ax = anchor.x >= 0 ? anchor.x : (ksize.width / 2);
    const int ay = anchor.y >= 0 ? anchor.y : (ksize.height / 2);
    CV_Assert(ax >= 0 && ax < ksize.width);
    CV_Assert(ay >= 0 && ay < ksize.height);

    const int border = normalize_border_type(borderType);
    CV_Assert(border == BORDER_CONSTANT ||
              border == BORDER_REPLICATE ||
              border == BORDER_REFLECT ||
              border == BORDER_REFLECT_101);

    Mat dst({rows, cols}, src.type());
    const size_t dst_step = dst.step(0);

    const int kernel_area = ksize.width * ksize.height;
    const float inv_kernel_area = 1.0f / static_cast<float>(kernel_area);

    for (int y = 0; y < rows; ++y)
    {
        uchar* out_row = dst.data + static_cast<size_t>(y) * dst_step;
        for (int x = 0; x < cols; ++x)
        {
            uchar* out_px = out_row + static_cast<size_t>(x) * channels;
            for (int c = 0; c < channels; ++c)
            {
                int64_t sum = 0;
                for (int ky = 0; ky < ksize.height; ++ky)
                {
                    const int sy = y + ky - ay;
                    const int src_y = border_interpolate(sy, rows, border);
                    if (src_y < 0)
                    {
                        continue;
                    }

                    const uchar* src_row = src.data + static_cast<size_t>(src_y) * src_step;
                    for (int kx = 0; kx < ksize.width; ++kx)
                    {
                        const int sx = x + kx - ax;
                        const int src_x = border_interpolate(sx, cols, border);
                        if (src_x < 0)
                        {
                            continue;
                        }
                        sum += static_cast<int64_t>(src_row[static_cast<size_t>(src_x) * channels + c]);
                    }
                }

                if (normalize)
                {
                    out_px[c] = saturate_cast<uchar>(static_cast<float>(sum) * inv_kernel_area);
                }
                else
                {
                    out_px[c] = saturate_cast<uchar>(sum);
                }
            }
        }
    }

    return dst;
}

Mat box_filter_reference_f32(const Mat& src, Size ksize, Point anchor, bool normalize, int borderType)
{
    CV_Assert(src.depth() == CV_32F);
    CV_Assert(src.dims == 2);
    CV_Assert(ksize.width > 0 && ksize.height > 0);

    const int rows = src.size[0];
    const int cols = src.size[1];
    const int channels = src.channels();
    const size_t src_step = src.step(0);

    const int ax = anchor.x >= 0 ? anchor.x : (ksize.width / 2);
    const int ay = anchor.y >= 0 ? anchor.y : (ksize.height / 2);
    CV_Assert(ax >= 0 && ax < ksize.width);
    CV_Assert(ay >= 0 && ay < ksize.height);

    const int border = normalize_border_type(borderType);
    CV_Assert(border == BORDER_CONSTANT ||
              border == BORDER_REPLICATE ||
              border == BORDER_REFLECT ||
              border == BORDER_REFLECT_101);

    Mat dst({rows, cols}, src.type());
    const size_t dst_step = dst.step(0);

    const int kernel_area = ksize.width * ksize.height;
    const double inv_kernel_area = 1.0 / static_cast<double>(kernel_area);

    for (int y = 0; y < rows; ++y)
    {
        float* out_row = reinterpret_cast<float*>(dst.data + static_cast<size_t>(y) * dst_step);
        for (int x = 0; x < cols; ++x)
        {
            float* out_px = out_row + static_cast<size_t>(x) * channels;
            for (int c = 0; c < channels; ++c)
            {
                double sum = 0.0;
                for (int ky = 0; ky < ksize.height; ++ky)
                {
                    const int sy = y + ky - ay;
                    const int src_y = border_interpolate(sy, rows, border);
                    if (src_y < 0)
                    {
                        continue;
                    }

                    const float* src_row = reinterpret_cast<const float*>(src.data + static_cast<size_t>(src_y) * src_step);
                    for (int kx = 0; kx < ksize.width; ++kx)
                    {
                        const int sx = x + kx - ax;
                        const int src_x = border_interpolate(sx, cols, border);
                        if (src_x < 0)
                        {
                            continue;
                        }
                        sum += static_cast<double>(src_row[static_cast<size_t>(src_x) * channels + c]);
                    }
                }

                out_px[c] = normalize ? static_cast<float>(sum * inv_kernel_area) : static_cast<float>(sum);
            }
        }
    }

    return dst;
}

double default_sigma_for_ksize(int ksize)
{
    return ((static_cast<double>(ksize) - 1.0) * 0.5 - 1.0) * 0.3 + 0.8;
}

std::vector<float> gaussian_kernel_1d(int ksize, double sigma)
{
    CV_Assert(ksize > 0 && (ksize & 1));
    CV_Assert(sigma > 0.0);

    const int radius = ksize / 2;
    const double scale = -0.5 / (sigma * sigma);

    std::vector<float> kernel(static_cast<size_t>(ksize), 0.0f);
    double sum = 0.0;
    for (int i = 0; i < ksize; ++i)
    {
        const double x = static_cast<double>(i - radius);
        const double w = std::exp(x * x * scale);
        kernel[static_cast<size_t>(i)] = static_cast<float>(w);
        sum += w;
    }

    const float inv_sum = static_cast<float>(1.0 / sum);
    for (float& w : kernel)
    {
        w *= inv_sum;
    }

    return kernel;
}

Mat gaussian_blur_reference_u8(const Mat& src, Size ksize, double sigmaX, double sigmaY, int borderType)
{
    CV_Assert(src.depth() == CV_8U);
    CV_Assert(src.dims == 2);
    CV_Assert(ksize.width > 0 && ksize.height > 0);
    CV_Assert((ksize.width & 1) && (ksize.height & 1));

    const bool fixed5x5 =
        ksize.width == 5 && ksize.height == 5 &&
        sigmaX <= 0.0 && sigmaY <= 0.0;
    const bool binomial = ksize.width == 3 && ksize.height == 3 && sigmaX <= 0 && sigmaY <= 0;
    if (sigmaX <= 0.0)
    {
        sigmaX = default_sigma_for_ksize(ksize.width);
    }
    if (sigmaY <= 0.0)
    {
        sigmaY = sigmaX;
    }

    const int border = normalize_border_type(borderType);
    CV_Assert(border == BORDER_CONSTANT ||
              border == BORDER_REPLICATE ||
              border == BORDER_REFLECT ||
              border == BORDER_REFLECT_101);

    const int rows = src.size[0];
    const int cols = src.size[1];
    const int channels = src.channels();
    const size_t src_step = src.step(0);

    const int rx = ksize.width / 2;
    const int ry = ksize.height / 2;
    const std::vector<float> fixed_kernel =
        {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    const std::vector<float> kx =
        fixed5x5 ? fixed_kernel
                 : binomial ? std::vector<float>{1.f / 4, 2.f / 4, 1.f / 4} : gaussian_kernel_1d(ksize.width, sigmaX);
    const std::vector<float> ky =
        fixed5x5 ? fixed_kernel
                 : binomial ? std::vector<float>{1.f / 4, 2.f / 4, 1.f / 4} : gaussian_kernel_1d(ksize.height, sigmaY);

    std::vector<float> tmp(static_cast<size_t>(rows) * cols * channels, 0.0f);

    for (int y = 0; y < rows; ++y)
    {
        const uchar* src_row = src.data + static_cast<size_t>(y) * src_step;
        for (int x = 0; x < cols; ++x)
        {
            const size_t tmp_base = (static_cast<size_t>(y) * cols + x) * channels;
            for (int c = 0; c < channels; ++c)
            {
                double acc = 0.0;
                for (int i = 0; i < ksize.width; ++i)
                {
                    const int sx = x + i - rx;
                    const int src_x = border_interpolate(sx, cols, border);
                    if (src_x < 0)
                    {
                        continue;
                    }
                    acc += static_cast<double>(kx[static_cast<size_t>(i)]) *
                           static_cast<double>(src_row[static_cast<size_t>(src_x) * channels + c]);
                }
                tmp[tmp_base + c] = static_cast<float>(acc);
            }
        }
    }

    Mat dst({rows, cols}, src.type());
    const size_t dst_step = dst.step(0);
    for (int y = 0; y < rows; ++y)
    {
        uchar* dst_row = dst.data + static_cast<size_t>(y) * dst_step;
        for (int x = 0; x < cols; ++x)
        {
            uchar* out_px = dst_row + static_cast<size_t>(x) * channels;
            for (int c = 0; c < channels; ++c)
            {
                double acc = 0.0;
                for (int i = 0; i < ksize.height; ++i)
                {
                    const int sy = y + i - ry;
                    const int src_y = border_interpolate(sy, rows, border);
                    if (src_y < 0)
                    {
                        continue;
                    }
                    const size_t tmp_idx = (static_cast<size_t>(src_y) * cols + x) * channels + c;
                    acc += static_cast<double>(ky[static_cast<size_t>(i)]) * static_cast<double>(tmp[tmp_idx]);
                }
                out_px[c] = saturate_cast<uchar>(acc);
            }
        }
    }

    return dst;
}

Mat gaussian_blur_reference_f32(const Mat& src, Size ksize, double sigmaX, double sigmaY, int borderType)
{
    CV_Assert(src.depth() == CV_32F);
    CV_Assert(src.dims == 2);
    CV_Assert(ksize.width > 0 && ksize.height > 0);
    CV_Assert((ksize.width & 1) && (ksize.height & 1));

    const bool binomial = ksize.width == 3 && ksize.height == 3 && sigmaX <= 0 && sigmaY <= 0;
    if (sigmaX <= 0.0)
    {
        sigmaX = default_sigma_for_ksize(ksize.width);
    }
    if (sigmaY <= 0.0)
    {
        sigmaY = sigmaX;
    }

    const int border = normalize_border_type(borderType);
    CV_Assert(border == BORDER_CONSTANT ||
              border == BORDER_REPLICATE ||
              border == BORDER_REFLECT ||
              border == BORDER_REFLECT_101);

    const int rows = src.size[0];
    const int cols = src.size[1];
    const int channels = src.channels();
    const size_t src_step = src.step(0);

    const int rx = ksize.width / 2;
    const int ry = ksize.height / 2;
    const std::vector<float> kx = binomial ? std::vector<float>{1.f / 4, 2.f / 4, 1.f / 4} : gaussian_kernel_1d(ksize.width, sigmaX);
    const std::vector<float> ky = binomial ? std::vector<float>{1.f / 4, 2.f / 4, 1.f / 4} : gaussian_kernel_1d(ksize.height, sigmaY);

    std::vector<float> tmp(static_cast<size_t>(rows) * cols * channels, 0.0f);

    for (int y = 0; y < rows; ++y)
    {
        const float* src_row = reinterpret_cast<const float*>(src.data + static_cast<size_t>(y) * src_step);
        for (int x = 0; x < cols; ++x)
        {
            const size_t tmp_base = (static_cast<size_t>(y) * cols + x) * channels;
            for (int c = 0; c < channels; ++c)
            {
                double acc = 0.0;
                for (int i = 0; i < ksize.width; ++i)
                {
                    const int sx = x + i - rx;
                    const int src_x = border_interpolate(sx, cols, border);
                    if (src_x < 0)
                    {
                        continue;
                    }
                    acc += static_cast<double>(kx[static_cast<size_t>(i)]) *
                           static_cast<double>(src_row[static_cast<size_t>(src_x) * channels + c]);
                }
                tmp[tmp_base + c] = static_cast<float>(acc);
            }
        }
    }

    Mat dst({rows, cols}, src.type());
    const size_t dst_step = dst.step(0);
    for (int y = 0; y < rows; ++y)
    {
        float* dst_row = reinterpret_cast<float*>(dst.data + static_cast<size_t>(y) * dst_step);
        for (int x = 0; x < cols; ++x)
        {
            float* out_px = dst_row + static_cast<size_t>(x) * channels;
            for (int c = 0; c < channels; ++c)
            {
                double acc = 0.0;
                for (int i = 0; i < ksize.height; ++i)
                {
                    const int sy = y + i - ry;
                    const int src_y = border_interpolate(sy, rows, border);
                    if (src_y < 0)
                    {
                        continue;
                    }
                    const size_t tmp_idx = (static_cast<size_t>(src_y) * cols + x) * channels + c;
                    acc += static_cast<double>(ky[static_cast<size_t>(i)]) * static_cast<double>(tmp[tmp_idx]);
                }
                out_px[c] = static_cast<float>(acc);
            }
        }
    }

    return dst;
}

}  // namespace
