#ifndef CVH_IMGPROC_DETAIL_BOX_FILTER_IMPL_HPP
#define CVH_IMGPROC_DETAIL_BOX_FILTER_IMPL_HPP

#include "fastpath_common.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <functional>

namespace cvh
{
namespace detail
{

namespace box_filter_fastpath
{
inline thread_local const char* g_last_boxfilter_dispatch_path = "fallback";

inline void set_last_boxfilter_dispatch_path(const char* path)
{
    g_last_boxfilter_dispatch_path = path ? path : "fallback";
}

// Rolling sums and threshold writeback can read a source row after output
// has already been written. External Mat views need a byte range check too.
inline bool overlaps_input(const Mat& src, const Mat& dst)
{
    if (src.data == dst.data || array_detail::shares_storage(src, dst))
        return true;
    if ((src.u && dst.u) || dst.empty() || dst.dims != 2)
        return false;
    const auto end = [](const Mat& m) {
        return m.data + static_cast<size_t>(m.size[0] - 1) * m.step(0) +
               static_cast<size_t>(m.size[1]) * m.elemSize();
    };
    const std::less<const uchar*> before;
    return before(src.data, end(dst)) && before(dst.data, end(src));
}

#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SSE2
// Shared by boxFilter and the isolated local mean in adaptiveThreshold.
// A single padded row holds vertical sums, including replicated edge pixels.
inline void box_mean_u8c1(const Mat& src, Mat& dst, int width)
{
    const int cols = src.size[1], radius = width / 2, area = width * width;
    const auto row = [&](std::int64_t y) {
        return src.data + static_cast<size_t>(std::clamp<std::int64_t>(y, 0, src.size[0] - 1)) * src.step(0);
    };
    std::vector<std::uint16_t> storage(static_cast<size_t>(cols) + 2 * radius);
    auto* sums = storage.data() + radius;
    for (int k = -radius; k <= radius; ++k)
    {
        const uchar* input = row(k);
        for (int x = 0; x < cols; ++x)
            sums[x] += input[x];
    }

    // ceil(2^(16+shift) / area) rounds up by less than one unit.
    // For odd widths through 11 the biased sum is <= 30915 < 2^(16+shift)/area,
    // so the approximation cannot cross the next integer quotient.
    int shift = 0;
    while ((2 << shift) <= area)
        ++shift;
    const int scale = 1 << (16 + shift);
    const auto reciprocal = cv::v_setall_u16(static_cast<std::uint16_t>((scale + area - 1) / area));
    const auto bias = cv::v_setall_u16(static_cast<std::uint16_t>(area / 2));
    for (std::int64_t y = 0; y < src.size[0]; ++y)
    {
        if (y != 0)
        {
            const uchar* remove = row(y - radius - 1);
            const uchar* add = row(y + radius);
            int x = 0;
            for (; x <= cols - 8; x += 8)
            {
                const auto kept = cv::v_sub_wrap(cv::v_load(sums + x), cv::v_load_expand(remove + x));
                cv::v_store(sums + x, cv::v_add_wrap(kept, cv::v_load_expand(add + x)));
            }
            for (; x < cols; ++x)
                sums[x] = static_cast<std::uint16_t>(sums[x] + add[x] - remove[x]);
        }
        std::fill_n(storage.data(), radius, sums[0]);
        std::fill_n(sums + cols, radius, sums[cols - 1]);
        uchar* output = dst.data + static_cast<size_t>(y) * dst.step(0);
        int x = 0;
        for (; x <= cols - 16; x += 16)
        {
            auto lo = bias, hi = bias;
            for (int k = -radius; k <= radius; ++k)
            {
                lo = cv::v_add_wrap(lo, cv::v_load(sums + x + k));
                hi = cv::v_add_wrap(hi, cv::v_load(sums + x + k + 8));
            }
            cv::v_store(output + x, cv::v_pack(
                cv::v_shr(cv::v_mul_hi(lo, reciprocal), shift),
                cv::v_shr(cv::v_mul_hi(hi, reciprocal), shift)));
        }
        for (; x < cols; ++x)
        {
            const auto* center = sums + x;
            int sum = area / 2;
            for (int k = -radius; k <= radius; ++k)
                sum += center[k];
            output[x] = static_cast<uchar>(sum / area);
        }
    }
    cpu::set_last_dispatch_tag(cpu::DispatchTag::OpenCVUI);
    cpu::set_last_kernel_route("box_mean:vertical=rolling_u16;horizontal=opencv_ui;tail=scalar");
}
#endif

inline bool try_box3x3_u8(const Mat& src,
                          Mat& dst,
                          int border_type)
{
    const int rows = src.size[0];
    const int cols = src.size[1];
    const int channels = src.channels();
    if (rows <= 0 || cols <= 0)
    {
        return false;
    }

    const int row_stride = cols * channels;
    const std::size_t src_step = src.step(0);
    dst.create(src.shape(), src.type());
    const std::size_t dst_step = dst.step(0);

    std::vector<std::uint16_t> row_ring(
        static_cast<std::size_t>(row_stride) * 3u);
    std::vector<std::uint16_t> zero_row;
    if (border_type == BORDER_CONSTANT)
    {
        zero_row.resize(static_cast<std::size_t>(row_stride), 0u);
    }
    std::array<int, 3> ring_keys;
    ring_keys.fill(std::numeric_limits<int>::min());

#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SIMD128 && \
    (CV_NEON || CV_SSE2 || CV_AVX2 || CV_AVX512_SKX)
    const bool use_ui = cpu::opencv_ui_allowed();
#else
    const bool use_ui = false;
#endif

    const auto horizontal = [&](int sy, std::uint16_t* output) {
        const uchar* input =
            src.data + static_cast<std::size_t>(sy) * src_step;
        for (int c = 0; c < channels; ++c)
        {
            unsigned sum = 0;
            for (int k = 0; k < 3; ++k)
            {
                const int sx = border_interpolate(k - 1, cols, border_type);
                if (sx >= 0)
                {
                    sum += input[sx * channels + c];
                }
            }
            output[c] = static_cast<std::uint16_t>(sum);
        }

        int offset = channels;
        const int byte_end = std::max(channels, row_stride - channels);
#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SIMD128 && \
    (CV_NEON || CV_SSE2 || CV_AVX2 || CV_AVX512_SKX)
        if (use_ui)
        {
            for (; offset + 16 <= byte_end; offset += 16)
            {
                cv::v_store(
                    output + offset,
                    cv::v_add(
                        cv::v_add(
                            cv::v_load_expand(input + offset - channels),
                            cv::v_load_expand(input + offset)),
                        cv::v_load_expand(input + offset + channels)));
                cv::v_store(
                    output + offset + 8,
                    cv::v_add(
                        cv::v_add(
                            cv::v_load_expand(
                                input + offset + 8 - channels),
                            cv::v_load_expand(input + offset + 8)),
                        cv::v_load_expand(
                            input + offset + 8 + channels)));
            }
            for (; offset + 8 <= byte_end; offset += 8)
            {
                cv::v_store(
                    output + offset,
                    cv::v_add(
                        cv::v_add(
                            cv::v_load_expand(input + offset - channels),
                            cv::v_load_expand(input + offset)),
                        cv::v_load_expand(input + offset + channels)));
            }
        }
#endif
        for (; offset < byte_end; ++offset)
        {
            output[offset] = static_cast<std::uint16_t>(
                input[offset - channels] + input[offset] +
                input[offset + channels]);
        }

        if (cols > 1)
        {
            const int x = cols - 1;
            for (int c = 0; c < channels; ++c)
            {
                unsigned sum = 0;
                for (int k = 0; k < 3; ++k)
                {
                    const int sx = border_interpolate(
                        x + k - 1, cols, border_type);
                    if (sx >= 0)
                    {
                        sum += input[sx * channels + c];
                    }
                }
                output[x * channels + c] =
                    static_cast<std::uint16_t>(sum);
            }
        }
    };

    for (int y = 0; y < rows; ++y)
    {
        std::array<int, 3> requested;
        for (int k = 0; k < 3; ++k)
        {
            requested[static_cast<std::size_t>(k)] =
                border_interpolate(y + k - 1, rows, border_type);
        }
        for (const int sy : requested)
        {
            if (sy < 0 ||
                std::find(ring_keys.begin(), ring_keys.end(), sy) !=
                    ring_keys.end())
            {
                continue;
            }
            int slot = -1;
            for (int candidate = 0; candidate < 3; ++candidate)
            {
                if (std::find(
                        requested.begin(),
                        requested.end(),
                        ring_keys[static_cast<std::size_t>(candidate)]) ==
                    requested.end())
                {
                    slot = candidate;
                    break;
                }
            }
            CV_Assert(slot >= 0);
            horizontal(
                sy,
                row_ring.data() +
                    static_cast<std::size_t>(slot) *
                        static_cast<std::size_t>(row_stride));
            ring_keys[static_cast<std::size_t>(slot)] = sy;
        }

        std::array<const std::uint16_t*, 3> source_rows;
        for (int k = 0; k < 3; ++k)
        {
            const int sy = requested[static_cast<std::size_t>(k)];
            if (sy < 0)
            {
                source_rows[static_cast<std::size_t>(k)] = zero_row.data();
                continue;
            }
            const auto it =
                std::find(ring_keys.begin(), ring_keys.end(), sy);
            CV_Assert(it != ring_keys.end());
            const int slot = static_cast<int>(it - ring_keys.begin());
            source_rows[static_cast<std::size_t>(k)] =
                row_ring.data() +
                static_cast<std::size_t>(slot) *
                    static_cast<std::size_t>(row_stride);
        }

        uchar* output =
            dst.data + static_cast<std::size_t>(y) * dst_step;
        int offset = 0;
#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SIMD128 && \
    (CV_NEON || CV_SSE2 || CV_AVX2 || CV_AVX512_SKX)
        if (use_ui)
        {
            const cv::v_uint16x8 rounding = cv::v_setall_u16(4);
            const cv::v_uint32x4 reciprocal = cv::v_setall_u32(7282u);
            const auto normalize_sum = [&](int lane_offset) {
                const cv::v_uint16x8 sum = cv::v_add(
                    cv::v_add(
                        cv::v_load(source_rows[0] + offset + lane_offset),
                        cv::v_load(source_rows[1] + offset + lane_offset)),
                    cv::v_load(source_rows[2] + offset + lane_offset));
                cv::v_uint32x4 low;
                cv::v_uint32x4 high;
                cv::v_expand(cv::v_add(sum, rounding), low, high);
                return cv::v_pack(
                    cv::v_shr<16>(cv::v_mul(low, reciprocal)),
                    cv::v_shr<16>(cv::v_mul(high, reciprocal)));
            };
            for (; offset + 16 <= row_stride; offset += 16)
            {
                cv::v_store(
                    output + offset,
                    cv::v_pack(normalize_sum(0), normalize_sum(8)));
            }
        }
#endif
        for (; offset < row_stride; ++offset)
        {
            const unsigned sum =
                source_rows[0][offset] + source_rows[1][offset] +
                source_rows[2][offset];
            output[offset] = static_cast<uchar>((sum + 4u) / 9u);
        }
    }

    cpu::set_last_dispatch_tag(
        use_ui && row_stride >= 16
            ? cpu::DispatchTag::OpenCVUI
            : cpu::DispatchTag::Scalar);
    return true;
}

inline bool try_box3x3_f32(const Mat& src,
                           Mat& dst,
                           int border_type)
{
    const int rows = src.size[0];
    const int cols = src.size[1];
    const int channels = src.channels();
    if (rows <= 0 || cols <= 0)
    {
        return false;
    }

    const int row_stride = cols * channels;
    const std::size_t src_step = src.step(0);
    dst.create(src.shape(), src.type());
    const std::size_t dst_step = dst.step(0);

    std::vector<float> row_ring(
        static_cast<std::size_t>(row_stride) * 3u);
    std::vector<float> zero_row;
    if (border_type == BORDER_CONSTANT)
    {
        zero_row.resize(static_cast<std::size_t>(row_stride), 0.0f);
    }
    std::array<int, 3> ring_keys;
    ring_keys.fill(std::numeric_limits<int>::min());

#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SIMD128 && \
    (CV_NEON || CV_SSE2 || CV_AVX2 || CV_AVX512_SKX)
    const bool use_ui = cpu::opencv_ui_allowed();
#else
    const bool use_ui = false;
#endif

    const auto horizontal = [&](int sy, float* output) {
        const float* input = reinterpret_cast<const float*>(
            src.data + static_cast<std::size_t>(sy) * src_step);
        for (int c = 0; c < channels; ++c)
        {
            float sum = 0.0f;
            for (int k = 0; k < 3; ++k)
            {
                const int sx = border_interpolate(k - 1, cols, border_type);
                if (sx >= 0)
                {
                    sum += input[sx * channels + c];
                }
            }
            output[c] = sum;
        }

        int offset = channels;
        const int scalar_end = std::max(channels, row_stride - channels);
#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SIMD128 && \
    (CV_NEON || CV_SSE2 || CV_AVX2 || CV_AVX512_SKX)
        if (use_ui)
        {
            for (; offset + 8 <= scalar_end; offset += 8)
            {
                cv::v_store(
                    output + offset,
                    cv::v_add(
                        cv::v_add(
                            cv::v_load(input + offset - channels),
                            cv::v_load(input + offset)),
                        cv::v_load(input + offset + channels)));
                cv::v_store(
                    output + offset + 4,
                    cv::v_add(
                        cv::v_add(
                            cv::v_load(input + offset + 4 - channels),
                            cv::v_load(input + offset + 4)),
                        cv::v_load(input + offset + 4 + channels)));
            }
            for (; offset + 4 <= scalar_end; offset += 4)
            {
                cv::v_store(
                    output + offset,
                    cv::v_add(
                        cv::v_add(
                            cv::v_load(input + offset - channels),
                            cv::v_load(input + offset)),
                        cv::v_load(input + offset + channels)));
            }
        }
#endif
        for (; offset < scalar_end; ++offset)
        {
            output[offset] = input[offset - channels] + input[offset] +
                             input[offset + channels];
        }

        if (cols > 1)
        {
            const int x = cols - 1;
            for (int c = 0; c < channels; ++c)
            {
                float sum = 0.0f;
                for (int k = 0; k < 3; ++k)
                {
                    const int sx = border_interpolate(
                        x + k - 1, cols, border_type);
                    if (sx >= 0)
                    {
                        sum += input[sx * channels + c];
                    }
                }
                output[x * channels + c] = sum;
            }
        }
    };

    for (int y = 0; y < rows; ++y)
    {
        std::array<int, 3> requested;
        for (int k = 0; k < 3; ++k)
        {
            requested[static_cast<std::size_t>(k)] =
                border_interpolate(y + k - 1, rows, border_type);
        }
        for (const int sy : requested)
        {
            if (sy < 0 ||
                std::find(ring_keys.begin(), ring_keys.end(), sy) !=
                    ring_keys.end())
            {
                continue;
            }
            int slot = -1;
            for (int candidate = 0; candidate < 3; ++candidate)
            {
                if (std::find(
                        requested.begin(),
                        requested.end(),
                        ring_keys[static_cast<std::size_t>(candidate)]) ==
                    requested.end())
                {
                    slot = candidate;
                    break;
                }
            }
            CV_Assert(slot >= 0);
            horizontal(
                sy,
                row_ring.data() +
                    static_cast<std::size_t>(slot) *
                        static_cast<std::size_t>(row_stride));
            ring_keys[static_cast<std::size_t>(slot)] = sy;
        }

        std::array<const float*, 3> source_rows;
        for (int k = 0; k < 3; ++k)
        {
            const int sy = requested[static_cast<std::size_t>(k)];
            if (sy < 0)
            {
                source_rows[static_cast<std::size_t>(k)] = zero_row.data();
                continue;
            }
            const auto it =
                std::find(ring_keys.begin(), ring_keys.end(), sy);
            CV_Assert(it != ring_keys.end());
            const int slot = static_cast<int>(it - ring_keys.begin());
            source_rows[static_cast<std::size_t>(k)] =
                row_ring.data() +
                static_cast<std::size_t>(slot) *
                    static_cast<std::size_t>(row_stride);
        }

        float* output = reinterpret_cast<float*>(
            dst.data + static_cast<std::size_t>(y) * dst_step);
        int offset = 0;
#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SIMD128 && \
    (CV_NEON || CV_SSE2 || CV_AVX2 || CV_AVX512_SKX)
        if (use_ui)
        {
            const cv::v_float32x4 scale =
                cv::v_setall_f32(1.0f / 9.0f);
            for (; offset + 8 <= row_stride; offset += 8)
            {
                cv::v_store(
                    output + offset,
                    cv::v_mul(
                        cv::v_add(
                            cv::v_add(
                                cv::v_load(source_rows[0] + offset),
                                cv::v_load(source_rows[1] + offset)),
                            cv::v_load(source_rows[2] + offset)),
                        scale));
                cv::v_store(
                    output + offset + 4,
                    cv::v_mul(
                        cv::v_add(
                            cv::v_add(
                                cv::v_load(source_rows[0] + offset + 4),
                                cv::v_load(source_rows[1] + offset + 4)),
                            cv::v_load(source_rows[2] + offset + 4)),
                        scale));
            }
            for (; offset + 4 <= row_stride; offset += 4)
            {
                cv::v_store(
                    output + offset,
                    cv::v_mul(
                        cv::v_add(
                            cv::v_add(
                                cv::v_load(source_rows[0] + offset),
                                cv::v_load(source_rows[1] + offset)),
                            cv::v_load(source_rows[2] + offset)),
                        scale));
            }
        }
#endif
        for (; offset < row_stride; ++offset)
        {
            output[offset] =
                (source_rows[0][offset] + source_rows[1][offset] +
                 source_rows[2][offset]) *
                (1.0f / 9.0f);
        }
    }

    cpu::set_last_dispatch_tag(
        use_ui && row_stride >= 4
            ? cpu::DispatchTag::OpenCVUI
            : cpu::DispatchTag::Scalar);
    return true;
}

inline bool try_boxfilter_fastpath_u8(const Mat& src,
                               Mat& dst,
                               int ddepth,
                               Size ksize,
                               Point anchor,
                               bool normalize,
                               int borderType)
{
    if (src.empty() || src.dims != 2 || src.depth() != CV_8U)
    {
        return false;
    }

    if (!is_u8_fastpath_channels(src.channels()))
    {
        return false;
    }

    if (ddepth != -1 && ddepth != CV_8U)
    {
        return false;
    }

    if (ksize.width <= 0 || ksize.height <= 0)
    {
        return false;
    }

    const int anchor_x = anchor.x >= 0 ? anchor.x : (ksize.width / 2);
    const int anchor_y = anchor.y >= 0 ? anchor.y : (ksize.height / 2);
    if (anchor_x < 0 || anchor_x >= ksize.width || anchor_y < 0 || anchor_y >= ksize.height)
    {
        return false;
    }

    const int border_type = normalize_border_type(borderType);
    if (!is_supported_filter_border(border_type))
    {
        return false;
    }

    Mat src_local;
    const Mat* src_ref = &src;
    if (overlaps_input(src, dst))
    {
        src_local = src.clone();
        src_ref = &src_local;
    }

    const int rows = src_ref->size[0];
    const int cols = src_ref->size[1];
    const int channels = src_ref->channels();
    const std::size_t src_step = src_ref->step(0);
    const std::size_t dst_row_stride = static_cast<std::size_t>(cols) * static_cast<std::size_t>(channels);
    const int row_stride = cols * channels;

    dst.create(std::vector<int>{rows, cols}, src_ref->type());
    const std::size_t dst_step = dst.step(0);

    const int kx = ksize.width;
    const int ky = ksize.height;
    const int kernel_area = kx * ky;
    const float inv_kernel_area = kernel_area > 0 ? (1.0f / static_cast<float>(kernel_area)) : 0.0f;

#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SSE2
    if (channels == 1 && cols >= 16 && normalize && border_type == BORDER_REPLICATE &&
        kx == ky && kx >= 3 && kx <= 11 && (kx & 1) &&
        anchor_x == kx / 2 && anchor_y == ky / 2 && cpu::opencv_ui_allowed())
    {
        box_mean_u8c1(*src_ref, dst, kx);
        return true;
    }
#endif

    if (normalize && kx == 3 && ky == 3 &&
        anchor_x == 1 && anchor_y == 1 &&
        try_box3x3_u8(*src_ref, dst, border_type))
    {
        return true;
    }

    const int right = kx - anchor_x - 1;
    const int bottom = ky - anchor_y - 1;
    const std::vector<int> x_map = build_extended_index_map(cols, anchor_x, right, border_type);
    const std::vector<int> y_map = build_extended_index_map(rows, anchor_y, bottom, border_type);

    std::vector<std::int32_t> row_sums(static_cast<std::size_t>(rows) * static_cast<std::size_t>(row_stride), 0);
    const bool do_parallel_h = should_parallelize_filter_rows(rows, cols, channels, kx);
    parallel_for_index_if(do_parallel_h, rows, [&](int y) {
        const uchar* src_row = src_ref->data + static_cast<std::size_t>(y) * src_step;
        std::int32_t* sum_row = row_sums.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(row_stride);

        if (channels == 1)
        {
            std::int64_t s0 = 0;
            for (int i = 0; i < kx; ++i)
            {
                const int sx = x_map[static_cast<std::size_t>(i)];
                if (sx >= 0)
                {
                    s0 += static_cast<std::int64_t>(src_row[sx]);
                }
            }
            sum_row[0] = static_cast<std::int32_t>(s0);

            for (int x = 1; x < cols; ++x)
            {
                const int sx_add = x_map[static_cast<std::size_t>(x + kx - 1)];
                if (sx_add >= 0)
                {
                    s0 += static_cast<std::int64_t>(src_row[sx_add]);
                }

                const int sx_sub = x_map[static_cast<std::size_t>(x - 1)];
                if (sx_sub >= 0)
                {
                    s0 -= static_cast<std::int64_t>(src_row[sx_sub]);
                }

                sum_row[x] = static_cast<std::int32_t>(s0);
            }
            return;
        }

        if (channels == 3)
        {
            std::int64_t s0 = 0;
            std::int64_t s1 = 0;
            std::int64_t s2 = 0;
            for (int i = 0; i < kx; ++i)
            {
                const int sx = x_map[static_cast<std::size_t>(i)];
                if (sx < 0)
                {
                    continue;
                }
                const uchar* px = src_row + static_cast<std::size_t>(sx) * 3;
                s0 += static_cast<std::int64_t>(px[0]);
                s1 += static_cast<std::int64_t>(px[1]);
                s2 += static_cast<std::int64_t>(px[2]);
            }
            sum_row[0] = static_cast<std::int32_t>(s0);
            sum_row[1] = static_cast<std::int32_t>(s1);
            sum_row[2] = static_cast<std::int32_t>(s2);

            for (int x = 1; x < cols; ++x)
            {
                const int sx_add = x_map[static_cast<std::size_t>(x + kx - 1)];
                if (sx_add >= 0)
                {
                    const uchar* px = src_row + static_cast<std::size_t>(sx_add) * 3;
                    s0 += static_cast<std::int64_t>(px[0]);
                    s1 += static_cast<std::int64_t>(px[1]);
                    s2 += static_cast<std::int64_t>(px[2]);
                }

                const int sx_sub = x_map[static_cast<std::size_t>(x - 1)];
                if (sx_sub >= 0)
                {
                    const uchar* px = src_row + static_cast<std::size_t>(sx_sub) * 3;
                    s0 -= static_cast<std::int64_t>(px[0]);
                    s1 -= static_cast<std::int64_t>(px[1]);
                    s2 -= static_cast<std::int64_t>(px[2]);
                }

                const int dx = x * 3;
                sum_row[dx + 0] = static_cast<std::int32_t>(s0);
                sum_row[dx + 1] = static_cast<std::int32_t>(s1);
                sum_row[dx + 2] = static_cast<std::int32_t>(s2);
            }
            return;
        }

        if (channels == 4)
        {
            std::int64_t s0 = 0;
            std::int64_t s1 = 0;
            std::int64_t s2 = 0;
            std::int64_t s3 = 0;
            for (int i = 0; i < kx; ++i)
            {
                const int sx = x_map[static_cast<std::size_t>(i)];
                if (sx < 0)
                {
                    continue;
                }
                const uchar* px = src_row + static_cast<std::size_t>(sx) * 4;
                s0 += static_cast<std::int64_t>(px[0]);
                s1 += static_cast<std::int64_t>(px[1]);
                s2 += static_cast<std::int64_t>(px[2]);
                s3 += static_cast<std::int64_t>(px[3]);
            }
            sum_row[0] = static_cast<std::int32_t>(s0);
            sum_row[1] = static_cast<std::int32_t>(s1);
            sum_row[2] = static_cast<std::int32_t>(s2);
            sum_row[3] = static_cast<std::int32_t>(s3);

            for (int x = 1; x < cols; ++x)
            {
                const int sx_add = x_map[static_cast<std::size_t>(x + kx - 1)];
                if (sx_add >= 0)
                {
                    const uchar* px = src_row + static_cast<std::size_t>(sx_add) * 4;
                    s0 += static_cast<std::int64_t>(px[0]);
                    s1 += static_cast<std::int64_t>(px[1]);
                    s2 += static_cast<std::int64_t>(px[2]);
                    s3 += static_cast<std::int64_t>(px[3]);
                }

                const int sx_sub = x_map[static_cast<std::size_t>(x - 1)];
                if (sx_sub >= 0)
                {
                    const uchar* px = src_row + static_cast<std::size_t>(sx_sub) * 4;
                    s0 -= static_cast<std::int64_t>(px[0]);
                    s1 -= static_cast<std::int64_t>(px[1]);
                    s2 -= static_cast<std::int64_t>(px[2]);
                    s3 -= static_cast<std::int64_t>(px[3]);
                }

                const int dx = x * 4;
                sum_row[dx + 0] = static_cast<std::int32_t>(s0);
                sum_row[dx + 1] = static_cast<std::int32_t>(s1);
                sum_row[dx + 2] = static_cast<std::int32_t>(s2);
                sum_row[dx + 3] = static_cast<std::int32_t>(s3);
            }
            return;
        }

        std::vector<std::int64_t> sums(static_cast<std::size_t>(channels), 0);
        for (int i = 0; i < kx; ++i)
        {
            const int sx = x_map[static_cast<std::size_t>(i)];
            if (sx < 0)
            {
                continue;
            }
            const uchar* px = src_row + static_cast<std::size_t>(sx) * channels;
            for (int c = 0; c < channels; ++c)
            {
                sums[static_cast<std::size_t>(c)] += static_cast<std::int64_t>(px[c]);
            }
        }
        for (int c = 0; c < channels; ++c)
        {
            sum_row[c] = static_cast<std::int32_t>(sums[static_cast<std::size_t>(c)]);
        }

        for (int x = 1; x < cols; ++x)
        {
            const int sx_add = x_map[static_cast<std::size_t>(x + kx - 1)];
            if (sx_add >= 0)
            {
                const uchar* px_add = src_row + static_cast<std::size_t>(sx_add) * channels;
                for (int c = 0; c < channels; ++c)
                {
                    sums[static_cast<std::size_t>(c)] += static_cast<std::int64_t>(px_add[c]);
                }
            }

            const int sx_sub = x_map[static_cast<std::size_t>(x - 1)];
            if (sx_sub >= 0)
            {
                const uchar* px_sub = src_row + static_cast<std::size_t>(sx_sub) * channels;
                for (int c = 0; c < channels; ++c)
                {
                    sums[static_cast<std::size_t>(c)] -= static_cast<std::int64_t>(px_sub[c]);
                }
            }

            std::int32_t* out_px = sum_row + static_cast<std::size_t>(x) * channels;
            for (int c = 0; c < channels; ++c)
            {
                out_px[c] = static_cast<std::int32_t>(sums[static_cast<std::size_t>(c)]);
            }
        }
    });

    std::vector<std::int64_t> accum(dst_row_stride, 0);
    for (int i = 0; i < ky; ++i)
    {
        const int sy = y_map[static_cast<std::size_t>(i)];
        if (sy < 0)
        {
            continue;
        }
        const std::int32_t* row_ptr = row_sums.data() + static_cast<std::size_t>(sy) * static_cast<std::size_t>(row_stride);
        for (std::size_t idx = 0; idx < dst_row_stride; ++idx)
        {
            accum[idx] += static_cast<std::int64_t>(row_ptr[idx]);
        }
    }

    for (int y = 0; y < rows; ++y)
    {
        uchar* dst_row = dst.data + static_cast<std::size_t>(y) * dst_step;
        if (normalize)
        {
            for (std::size_t idx = 0; idx < dst_row_stride; ++idx)
            {
                dst_row[idx] = saturate_cast<uchar>(static_cast<float>(accum[idx]) * inv_kernel_area);
            }
        }
        else
        {
            for (std::size_t idx = 0; idx < dst_row_stride; ++idx)
            {
                dst_row[idx] = saturate_cast<uchar>(accum[idx]);
            }
        }

        if (y + 1 >= rows)
        {
            continue;
        }

        const int sy_sub = y_map[static_cast<std::size_t>(y)];
        if (sy_sub >= 0)
        {
            const std::int32_t* row_ptr = row_sums.data() + static_cast<std::size_t>(sy_sub) * static_cast<std::size_t>(row_stride);
            for (std::size_t idx = 0; idx < dst_row_stride; ++idx)
            {
                accum[idx] -= static_cast<std::int64_t>(row_ptr[idx]);
            }
        }

        const int sy_add = y_map[static_cast<std::size_t>(y + ky)];
        if (sy_add >= 0)
        {
            const std::int32_t* row_ptr = row_sums.data() + static_cast<std::size_t>(sy_add) * static_cast<std::size_t>(row_stride);
            for (std::size_t idx = 0; idx < dst_row_stride; ++idx)
            {
                accum[idx] += static_cast<std::int64_t>(row_ptr[idx]);
            }
        }
    }

    return true;
}

inline bool try_boxfilter_fastpath_f32(const Mat& src,
                                Mat& dst,
                                int ddepth,
                                Size ksize,
                                Point anchor,
                                bool normalize,
                                int borderType)
{
    if (src.empty() || src.dims != 2 || src.depth() != CV_32F)
    {
        return false;
    }

    if (!is_u8_fastpath_channels(src.channels()))
    {
        return false;
    }

    if (ddepth != -1 && ddepth != CV_32F)
    {
        return false;
    }

    if (ksize.width <= 0 || ksize.height <= 0)
    {
        return false;
    }

    const int anchor_x = anchor.x >= 0 ? anchor.x : (ksize.width / 2);
    const int anchor_y = anchor.y >= 0 ? anchor.y : (ksize.height / 2);
    if (anchor_x < 0 || anchor_x >= ksize.width || anchor_y < 0 || anchor_y >= ksize.height)
    {
        return false;
    }

    const int border_type = normalize_border_type(borderType);
    if (!is_supported_filter_border(border_type))
    {
        return false;
    }

    Mat src_local;
    const Mat* src_ref = &src;
    if (src.data == dst.data)
    {
        src_local = src.clone();
        src_ref = &src_local;
    }

    const int rows = src_ref->size[0];
    const int cols = src_ref->size[1];
    const int channels = src_ref->channels();
    const std::size_t src_step = src_ref->step(0);
    const std::size_t dst_row_stride = static_cast<std::size_t>(cols) * static_cast<std::size_t>(channels);
    const int row_stride = cols * channels;

    dst.create(std::vector<int>{rows, cols}, src_ref->type());
    const std::size_t dst_step = dst.step(0);

    const int kx = ksize.width;
    const int ky = ksize.height;
    const int kernel_area = kx * ky;
    const float inv_kernel_area = kernel_area > 0 ? (1.0f / static_cast<float>(kernel_area)) : 0.0f;

    if (normalize && kx == 3 && ky == 3 &&
        anchor_x == 1 && anchor_y == 1 &&
        try_box3x3_f32(*src_ref, dst, border_type))
    {
        return true;
    }

    const int right = kx - anchor_x - 1;
    const int bottom = ky - anchor_y - 1;
    const std::vector<int> x_map = build_extended_index_map(cols, anchor_x, right, border_type);
    const std::vector<int> y_map = build_extended_index_map(rows, anchor_y, bottom, border_type);

    std::vector<float> row_sums(static_cast<std::size_t>(rows) * static_cast<std::size_t>(row_stride), 0.0f);
    const bool do_parallel_h = should_parallelize_filter_rows(rows, cols, channels, kx);
    parallel_for_index_if(do_parallel_h, rows, [&](int y) {
        const float* src_row = reinterpret_cast<const float*>(src_ref->data + static_cast<std::size_t>(y) * src_step);
        float* sum_row = row_sums.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(row_stride);

        if (channels == 1)
        {
            float s0 = 0.0f;
            for (int i = 0; i < kx; ++i)
            {
                const int sx = x_map[static_cast<std::size_t>(i)];
                if (sx >= 0)
                {
                    s0 += src_row[sx];
                }
            }
            sum_row[0] = s0;

            for (int x = 1; x < cols; ++x)
            {
                const int sx_add = x_map[static_cast<std::size_t>(x + kx - 1)];
                if (sx_add >= 0)
                {
                    s0 += src_row[sx_add];
                }

                const int sx_sub = x_map[static_cast<std::size_t>(x - 1)];
                if (sx_sub >= 0)
                {
                    s0 -= src_row[sx_sub];
                }

                sum_row[x] = s0;
            }
            return;
        }

        if (channels == 3)
        {
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            for (int i = 0; i < kx; ++i)
            {
                const int sx = x_map[static_cast<std::size_t>(i)];
                if (sx < 0)
                {
                    continue;
                }
                const float* px = src_row + static_cast<std::size_t>(sx) * 3;
                s0 += px[0];
                s1 += px[1];
                s2 += px[2];
            }
            sum_row[0] = s0;
            sum_row[1] = s1;
            sum_row[2] = s2;

            for (int x = 1; x < cols; ++x)
            {
                const int sx_add = x_map[static_cast<std::size_t>(x + kx - 1)];
                if (sx_add >= 0)
                {
                    const float* px = src_row + static_cast<std::size_t>(sx_add) * 3;
                    s0 += px[0];
                    s1 += px[1];
                    s2 += px[2];
                }

                const int sx_sub = x_map[static_cast<std::size_t>(x - 1)];
                if (sx_sub >= 0)
                {
                    const float* px = src_row + static_cast<std::size_t>(sx_sub) * 3;
                    s0 -= px[0];
                    s1 -= px[1];
                    s2 -= px[2];
                }

                const int dx = x * 3;
                sum_row[dx + 0] = s0;
                sum_row[dx + 1] = s1;
                sum_row[dx + 2] = s2;
            }
            return;
        }

        if (channels == 4)
        {
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (int i = 0; i < kx; ++i)
            {
                const int sx = x_map[static_cast<std::size_t>(i)];
                if (sx < 0)
                {
                    continue;
                }
                const float* px = src_row + static_cast<std::size_t>(sx) * 4;
                s0 += px[0];
                s1 += px[1];
                s2 += px[2];
                s3 += px[3];
            }
            sum_row[0] = s0;
            sum_row[1] = s1;
            sum_row[2] = s2;
            sum_row[3] = s3;

            for (int x = 1; x < cols; ++x)
            {
                const int sx_add = x_map[static_cast<std::size_t>(x + kx - 1)];
                if (sx_add >= 0)
                {
                    const float* px = src_row + static_cast<std::size_t>(sx_add) * 4;
                    s0 += px[0];
                    s1 += px[1];
                    s2 += px[2];
                    s3 += px[3];
                }

                const int sx_sub = x_map[static_cast<std::size_t>(x - 1)];
                if (sx_sub >= 0)
                {
                    const float* px = src_row + static_cast<std::size_t>(sx_sub) * 4;
                    s0 -= px[0];
                    s1 -= px[1];
                    s2 -= px[2];
                    s3 -= px[3];
                }

                const int dx = x * 4;
                sum_row[dx + 0] = s0;
                sum_row[dx + 1] = s1;
                sum_row[dx + 2] = s2;
                sum_row[dx + 3] = s3;
            }
        }
    });

    std::vector<float> accum(dst_row_stride, 0.0f);
    for (int i = 0; i < ky; ++i)
    {
        const int sy = y_map[static_cast<std::size_t>(i)];
        if (sy < 0)
        {
            continue;
        }
        const float* row_ptr = row_sums.data() + static_cast<std::size_t>(sy) * static_cast<std::size_t>(row_stride);
        for (std::size_t idx = 0; idx < dst_row_stride; ++idx)
        {
            accum[idx] += row_ptr[idx];
        }
    }

    for (int y = 0; y < rows; ++y)
    {
        float* dst_row = reinterpret_cast<float*>(dst.data + static_cast<std::size_t>(y) * dst_step);
        if (normalize)
        {
            for (std::size_t idx = 0; idx < dst_row_stride; ++idx)
            {
                dst_row[idx] = accum[idx] * inv_kernel_area;
            }
        }
        else
        {
            std::memcpy(dst_row, accum.data(), dst_row_stride * sizeof(float));
        }

        if (y + 1 >= rows)
        {
            continue;
        }

        const int sy_sub = y_map[static_cast<std::size_t>(y)];
        if (sy_sub >= 0)
        {
            const float* row_ptr = row_sums.data() + static_cast<std::size_t>(sy_sub) * static_cast<std::size_t>(row_stride);
            for (std::size_t idx = 0; idx < dst_row_stride; ++idx)
            {
                accum[idx] -= row_ptr[idx];
            }
        }

        const int sy_add = y_map[static_cast<std::size_t>(y + ky)];
        if (sy_add >= 0)
        {
            const float* row_ptr = row_sums.data() + static_cast<std::size_t>(sy_add) * static_cast<std::size_t>(row_stride);
            for (std::size_t idx = 0; idx < dst_row_stride; ++idx)
            {
                accum[idx] += row_ptr[idx];
            }
        }
    }

    return true;
}


} // namespace box_filter_fastpath

inline const char* last_boxfilter_dispatch_path()
{
    return box_filter_fastpath::g_last_boxfilter_dispatch_path;
}

inline void boxFilter_fast_impl(const Mat& src,
                            Mat& dst,
                            int ddepth,
                            Size ksize,
                            Point anchor,
                            bool normalize,
                            int borderType)
{
    using namespace box_filter_fastpath;
    cpu::set_last_dispatch_tag(cpu::DispatchTag::Scalar);
    cpu::set_last_kernel_route("unknown");
    set_last_boxfilter_dispatch_path("fallback");

    if (try_boxfilter_fastpath_u8(src, dst, ddepth, ksize, anchor, normalize, borderType))
    {
        if (is_boxfilter_3x3_candidate(ksize, anchor, normalize))
        {
            set_last_boxfilter_dispatch_path("box3x3");
        }
        else
        {
            set_last_boxfilter_dispatch_path("box_generic");
        }
        return;
    }

    if (try_boxfilter_fastpath_f32(src, dst, ddepth, ksize, anchor, normalize, borderType))
    {
        if (is_boxfilter_3x3_candidate(ksize, anchor, normalize))
        {
            set_last_boxfilter_dispatch_path("box3x3");
        }
        else
        {
            set_last_boxfilter_dispatch_path("box_generic");
        }
        return;
    }

    boxFilter_fallback(src, dst, ddepth, ksize, anchor, normalize, borderType);
}

} // namespace detail
} // namespace cvh

#endif // CVH_IMGPROC_DETAIL_BOX_FILTER_IMPL_HPP
