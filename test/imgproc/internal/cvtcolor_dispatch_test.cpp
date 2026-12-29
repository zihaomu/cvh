#include "test/imgproc/support/kernel_family_test_utils.hpp"
#include "test/support/dispatch_mode_guard.hpp"

#include "cvh/core/detail/cpu_features.hpp"

#include <cstring>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

void fill_color_pattern(Mat& mat)
{
    for (int y = 0; y < mat.size[0]; ++y)
    {
        uchar* row = mat.data + static_cast<std::size_t>(y) * mat.step(0);
        for (std::size_t x = 0; x <
             static_cast<std::size_t>(mat.size[1]) * mat.elemSize(); ++x)
        {
            row[x] = static_cast<uchar>((y * 37 + x * 19 + 11) & 255);
        }
    }
}

void expect_u8_mat_equal(const Mat& expected, const Mat& actual)
{
    ASSERT_EQ(expected.type(), actual.type());
    ASSERT_EQ(expected.shape(), actual.shape());
    const std::size_t row_bytes =
        static_cast<std::size_t>(expected.size[1]) * expected.elemSize();
    for (int y = 0; y < expected.size[0]; ++y)
    {
        const uchar* expected_row = expected.data +
            static_cast<std::size_t>(y) * expected.step(0);
        const uchar* actual_row = actual.data +
            static_cast<std::size_t>(y) * actual.step(0);
        if (std::memcmp(expected_row, actual_row, row_bytes) != 0)
        {
            for (std::size_t x = 0; x < row_bytes; ++x)
            {
                ASSERT_EQ(expected_row[x], actual_row[x])
                    << "row=" << y << ", byte=" << x;
            }
        }
    }
}

}  // namespace

TEST(CvtColorDispatchInternalTest,
     packed_u8_auto_matches_scalar_for_roi_and_tail)
{
    const cvh::test::DispatchModeGuard dispatch_mode_guard;
    const std::vector<std::tuple<int, int>> cases = {
        {CV_8UC3, COLOR_BGR2RGB},
        {CV_8UC3, COLOR_BGR2BGRA},
        {CV_8UC3, COLOR_BGR2RGBA},
        {CV_8UC4, COLOR_BGRA2BGR},
        {CV_8UC4, COLOR_BGRA2RGB},
        {CV_8UC4, COLOR_BGRA2RGBA},
        {CV_8UC4, COLOR_BGRA2GRAY},
        {CV_8UC4, COLOR_RGBA2GRAY},
        {CV_8UC1, COLOR_GRAY2BGR},
        {CV_8UC1, COLOR_GRAY2BGRA},
    };

    for (const auto& [type, code] : cases)
    {
        Mat parent({13, 44}, type);
        fill_color_pattern(parent);
        const Mat source = parent(Range(1, 12), Range(3, 40));
        ASSERT_FALSE(source.isContinuous());

        cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
        cpu::reset_last_dispatch_tag();
        Mat scalar;
        cvtColor(source, scalar, code);
        EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::Scalar);

        cpu::set_dispatch_mode(cpu::DispatchMode::Auto);
        cpu::reset_last_dispatch_tag();
        Mat accelerated;
        cvtColor(source, accelerated, code);

        if (cpu::neon_runtime_available())
        {
            EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::NEON);
            EXPECT_NE(
                std::string(cpu::last_kernel_route()).find("cvtcolor_packed"),
                std::string::npos);
        }
        else if (cpu::avx2_fma_runtime_available() &&
                 (code == COLOR_BGR2RGB || code == COLOR_BGR2BGRA || code == COLOR_BGR2RGBA))
        {
            EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::AVX2);
        }
        else
        {
            EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::Scalar);
        }
        expect_u8_mat_equal(scalar, accelerated);
        if (code == COLOR_BGR2RGB || code == COLOR_BGR2BGRA || code == COLOR_BGR2RGBA)
        {
            cpu::set_dispatch_mode(cpu::DispatchMode::Avx2Only);
            Mat forced = source.clone();
            if (code == COLOR_BGR2RGB)
                cvtColor(forced, forced, code);
            else
                cvtColor(source, forced, code);
            EXPECT_EQ(cpu::last_dispatch_tag(), cpu::avx2_fma_runtime_available()
                          ? cpu::DispatchTag::AVX2 : cpu::DispatchTag::Scalar);
            expect_u8_mat_equal(scalar, forced);
        }
    }
    for (int type : {CV_8UC3, CV_32FC3})
        for (int code : {COLOR_BGR2BGRA, COLOR_BGR2RGBA})
        {
            Mat original({3, 37}, type);
            original.setTo(Scalar(11, 42, 93));
            cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
            Mat reference;
            cvtColor(original, reference, code);
            for (auto mode : {cpu::DispatchMode::ScalarOnly, cpu::DispatchMode::Auto,
                              cpu::DispatchMode::Avx2Only})
            {
                cpu::set_dispatch_mode(mode);
                Mat aliased = original.clone();
                cvtColor(aliased, aliased, code);
                ASSERT_EQ(aliased.type(), reference.type());
                ASSERT_EQ(aliased.shape(), reference.shape());
                EXPECT_EQ(std::memcmp(aliased.data, reference.data,
                                      reference.total() * reference.elemSize()), 0);
            }
        }
}

TEST(CvtColorDispatchInternalTest, constant_codes_match_runtime_dispatch_in_place)
{
    const cvh::test::DispatchModeGuard dispatch_mode_guard;
    for (int type : {CV_8UC3, CV_32FC3})
    {
        Mat parent({7, 41}, type);
        if (type == CV_8UC3)
            fill_color_pattern(parent);
        else
            parent.setTo(Scalar(11.5, 42.25, 93.75));
        const Mat roi = parent.colRange(2, 39);
        for (auto mode : {cpu::DispatchMode::Auto, cpu::DispatchMode::ScalarOnly})
        {
            cpu::set_dispatch_mode(mode);
            const auto check = [&](int code, auto convert) {
                SCOPED_TRACE(code);
                volatile int runtime_code = code;
                Mat expected;
                cvtColor(roi, expected, runtime_code);
                const auto tag = cpu::last_dispatch_tag();
                const std::string route = cpu::last_kernel_route();

                Mat storage = parent.clone();
                Mat actual = storage.colRange(2, 39);
                convert(actual);
                EXPECT_EQ(cpu::last_dispatch_tag(), tag);
                EXPECT_EQ(cpu::last_kernel_route(), route);
                ASSERT_EQ(actual.type(), expected.type());
                ASSERT_EQ(actual.shape(), expected.shape());
                const auto bytes = actual.size[1] * actual.elemSize();
                for (int y = 0; y < actual.size[0]; ++y)
                    EXPECT_EQ(std::memcmp(actual.data + y * actual.step(0),
                                          expected.data + y * expected.step(0), bytes), 0);
            };
            check(COLOR_BGR2RGB, [](Mat& m) { cvtColor(m, m, COLOR_BGR2RGB); });
            check(COLOR_RGB2BGR, [](Mat& m) { cvtColor(m, m, COLOR_RGB2BGR); });
            check(COLOR_BGR2GRAY, [](Mat& m) { cvtColor(m, m, COLOR_BGR2GRAY); });
            check(COLOR_RGB2GRAY, [](Mat& m) { cvtColor(m, m, COLOR_RGB2GRAY); });
        }
    }
}

TEST(CvtColorDispatchInternalTest, f32_swap_dispatch_and_tails_preserve_bits)
{
    const cvh::test::DispatchModeGuard guard;
    using Mode = cpu::DispatchMode;
    for (int width : {1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 37, 641})
    {
        SCOPED_TRACE(width);
        Mat source({3, width + 3}, CV_32FC3);
        fill_color_pattern(source);
        const Mat input = source.colRange(1, width + 1);
        Mat expected({3, width + 5}, CV_32FC3);
        expected.setTo(Scalar::all(-1));
        Mat target = expected.colRange(2, width + 2);
        cpu::set_dispatch_mode(Mode::ScalarOnly);
        cvtColor(input, target, COLOR_BGR2RGB);

        for (auto mode : {Mode::Auto, Mode::ScalarOnly, Mode::Avx2Only, Mode::OpenCVUIOnly, Mode::NeonOnly})
        {
            SCOPED_TRACE(static_cast<int>(mode));
            cpu::set_dispatch_mode(mode);
            const bool avx = (mode == Mode::Auto || mode == Mode::Avx2Only) &&
                width >= 8 && cpu::avx2_fma_runtime_available();
            const bool ui = CVH_DETAIL_HAVE_OPENCV_UI && cpu::opencv_ui_allowed() && width >= 4;
            const auto tag = avx ? cpu::DispatchTag::AVX2
                           : ui ? cpu::DispatchTag::OpenCVUI : cpu::DispatchTag::Scalar;
            Mat actual(expected.shape(), CV_32FC3);
            actual.setTo(Scalar::all(-1));
            Mat output = actual.colRange(2, width + 2);
            cpu::reset_last_dispatch_tag();
            cvtColor(input, output, COLOR_RGB2BGR);
            EXPECT_EQ(cpu::last_dispatch_tag(), tag);
            EXPECT_STREQ(cpu::last_kernel_route(), avx ? "cvtcolor_packed:reorder=avx2;tail=scalar"
                : ui ? "cvtcolor_packed:reorder=opencv_ui;tail=scalar" : "unknown");
            EXPECT_EQ(std::memcmp(actual.data, expected.data, actual.total() * actual.elemSize()), 0);
        }
    }
}

TEST(CvtColorDispatchInternalTest, f32_swap_in_place_preserves_roi_boundaries)
{
    const cvh::test::DispatchModeGuard guard;
    Mat source({3, 40}, CV_32FC3);
    for (int y = 0; y < source.size[0]; ++y)
        for (int x = 0; x < source.size[1]; ++x)
            for (int c = 0; c < 3; ++c)
                source.at<float>(y, x, c) = static_cast<float>(y * 200 + x * 3 + c) - 0.5f;

    Mat expected = source.clone();
    for (int y = 0; y < expected.size[0]; ++y)
        for (int x = 1; x < 38; ++x)
            std::swap(expected.at<float>(y, x, 0), expected.at<float>(y, x, 2));

    const auto bytes = source.total() * source.elemSize();
    for (auto mode : {cpu::DispatchMode::ScalarOnly, cpu::DispatchMode::Auto,
                      cpu::DispatchMode::Avx2Only, cpu::DispatchMode::OpenCVUIOnly})
    {
        cpu::set_dispatch_mode(mode);
        Mat parent = source.clone();
        Mat roi = parent.colRange(1, 38);
        ASSERT_FALSE(roi.isContinuous());
        cvtColor(roi, roi, COLOR_BGR2RGB);
        EXPECT_EQ(std::memcmp(parent.data, expected.data, bytes), 0);
        cvtColor(roi, roi, COLOR_RGB2BGR);
        EXPECT_EQ(std::memcmp(parent.data, source.data, bytes), 0);
    }
}

TEST(CvtColorDispatchInternalTest,
     forced_modes_and_small_workload_do_not_misreport_neon)
{
    const cvh::test::DispatchModeGuard dispatch_mode_guard;
    Mat source({9, 37}, CV_8UC3);
    fill_color_pattern(source);
    Mat output;

    cpu::set_dispatch_mode(cpu::DispatchMode::OpenCVUIOnly);
    cpu::reset_last_dispatch_tag();
    cvtColor(source, output, COLOR_BGR2RGB);
    EXPECT_NE(cpu::last_dispatch_tag(), cpu::DispatchTag::NEON);

    cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
    cpu::reset_last_dispatch_tag();
    cvtColor(source, output, COLOR_BGR2RGB);
    EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::Scalar);

    cpu::set_dispatch_mode(cpu::DispatchMode::NeonOnly);
    cpu::reset_last_dispatch_tag();
    cvtColor(source, output, COLOR_BGR2RGB);
    EXPECT_EQ(
        cpu::last_dispatch_tag(),
        cpu::neon_runtime_available()
            ? cpu::DispatchTag::NEON
            : cpu::DispatchTag::Scalar);

    Mat short_source({3, 17}, CV_8UC3);
    fill_color_pattern(short_source);
    cpu::set_dispatch_mode(cpu::DispatchMode::Auto);
    cpu::reset_last_dispatch_tag();
    cvtColor(short_source, output, COLOR_BGR2RGB);
    EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::Scalar);
}

TEST(CvtColorDispatchInternalTest,
     existing_bgr_gray_ui_route_is_not_replaced)
{
    const cvh::test::DispatchModeGuard dispatch_mode_guard(
        cpu::DispatchMode::Auto);
    Mat source({17, 37}, CV_8UC3);
    fill_color_pattern(source);
    Mat output;
    cpu::reset_last_dispatch_tag();
    cvtColor(source, output, COLOR_BGR2GRAY);
    EXPECT_NE(cpu::last_dispatch_tag(), cpu::DispatchTag::NEON);
}

TEST(CvtColorDispatchInternalTest,
     yuv_decode_neon_matches_scalar_for_non_contiguous_step)
{
    const cvh::test::DispatchModeGuard dispatch_mode_guard;
    Mat color({18, 34}, CV_8UC3);
    fill_color_pattern(color);

    const std::vector<std::tuple<int, int, int>> cases = {
        {COLOR_BGR2YUV_NV12, COLOR_YUV2BGR_NV12, CV_8UC1},
        {COLOR_BGR2YUV_I420, COLOR_YUV2BGR_I420, CV_8UC1},
        {COLOR_BGR2YUV_YUY2, COLOR_YUV2BGR_YUY2, CV_8UC2},
    };

    for (const auto& [encode_code, decode_code, encoded_type] : cases)
    {
        cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
        Mat encoded;
        cvtColor(color, encoded, encode_code);

        Mat parent(
            {encoded.size[0], encoded.size[1] + 5}, encoded_type);
        fill_color_pattern(parent);
        Mat encoded_roi = parent(
            Range::all(), Range(2, 2 + encoded.size[1]));
        ASSERT_FALSE(encoded_roi.isContinuous());
        const std::size_t row_bytes =
            static_cast<std::size_t>(encoded.size[1]) * encoded.elemSize();
        for (int y = 0; y < encoded.size[0]; ++y)
        {
            std::memcpy(
                encoded_roi.data + static_cast<std::size_t>(y) * encoded_roi.step(0),
                encoded.data + static_cast<std::size_t>(y) * encoded.step(0),
                row_bytes);
        }

        cpu::reset_last_dispatch_tag();
        Mat scalar;
        cvtColor(encoded_roi, scalar, decode_code);
        EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::Scalar);

        cpu::set_dispatch_mode(cpu::DispatchMode::Auto);
        cpu::reset_last_dispatch_tag();
        Mat accelerated;
        cvtColor(encoded_roi, accelerated, decode_code);
        EXPECT_EQ(
            cpu::last_dispatch_tag(),
            cpu::neon_runtime_available()
                ? cpu::DispatchTag::NEON
                : cpu::avx2_fma_runtime_available() ? cpu::DispatchTag::AVX2
                : detail::yuv_ui::enabled(34) ? cpu::DispatchTag::OpenCVUI
                                              : cpu::DispatchTag::Scalar);
        if (cpu::neon_runtime_available())
        {
            EXPECT_NE(
                std::string(cpu::last_kernel_route()).find("decode"),
                std::string::npos);
        }
        expect_u8_mat_equal(scalar, accelerated);
    }
}

TEST(CvtColorDispatchInternalTest,
     yuv_encode_neon_matches_scalar_for_roi_and_tail)
{
    const cvh::test::DispatchModeGuard dispatch_mode_guard;
    Mat parent({18, 41}, CV_8UC3);
    fill_color_pattern(parent);
    const Mat color = parent(Range::all(), Range(2, 36));
    ASSERT_FALSE(color.isContinuous());

    for (const int code : {
             COLOR_BGR2YUV_NV12,
             COLOR_BGR2YUV_I420,
             COLOR_BGR2YUV_YUY2})
    {
        cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
        cpu::reset_last_dispatch_tag();
        Mat scalar;
        cvtColor(color, scalar, code);
        EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::Scalar);

        cpu::set_dispatch_mode(cpu::DispatchMode::Auto);
        cpu::reset_last_dispatch_tag();
        Mat accelerated;
        cvtColor(color, accelerated, code);
        EXPECT_EQ(
            cpu::last_dispatch_tag(),
            cpu::neon_runtime_available()
                ? cpu::DispatchTag::NEON
                : cpu::DispatchTag::Scalar);
        if (cpu::neon_runtime_available())
        {
            EXPECT_NE(
                std::string(cpu::last_kernel_route()).find("encode"),
                std::string::npos);
        }
        expect_u8_mat_equal(scalar, accelerated);
    }
}

TEST(CvtColorDispatchInternalTest,
     interleaved_yuv444_neon_preserves_float_rounding_contract)
{
    const cvh::test::DispatchModeGuard dispatch_mode_guard;
    Mat parent({67, 263}, CV_8UC3);
    unsigned state = 0x13579bdfu;
    for (int y = 0; y < parent.size[0]; ++y)
    {
        uchar* row = parent.data + static_cast<std::size_t>(y) * parent.step(0);
        for (std::size_t x = 0;
             x < static_cast<std::size_t>(parent.size[1]) * parent.elemSize();
             ++x)
        {
            state = state * 1664525u + 1013904223u;
            row[x] = static_cast<uchar>(state >> 24);
        }
    }
    // Include the same half-way inputs in both the vector span and scalar tail.
    for (int x : {3, 259})
    {
        parent.at<uchar>(0, x, 0) = 1;
        parent.at<uchar>(0, x, 1) = 5;
        parent.at<uchar>(0, x, 2) = 249;
    }
    const Mat color = parent(Range::all(), Range(3, 260));
    ASSERT_FALSE(color.isContinuous());

    cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
    Mat scalar_yuv;
    cvtColor(color, scalar_yuv, COLOR_BGR2YUV);
    Mat scalar_bgr;
    cvtColor(scalar_yuv, scalar_bgr, COLOR_YUV2BGR);

    cpu::set_dispatch_mode(cpu::DispatchMode::Auto);
    cpu::reset_last_dispatch_tag();
    Mat neon_yuv;
    cvtColor(color, neon_yuv, COLOR_BGR2YUV);
    EXPECT_EQ(
        cpu::last_dispatch_tag(),
        cpu::neon_runtime_available()
            ? cpu::DispatchTag::NEON
            : (detail::yuv_ui::enabled(257)
                  ? cpu::DispatchTag::OpenCVUI : cpu::DispatchTag::Scalar));
    {
        SCOPED_TRACE("BGR2YUV");
        expect_u8_mat_equal(scalar_yuv, neon_yuv);
    }

    cpu::reset_last_dispatch_tag();
    Mat neon_bgr;
    cvtColor(scalar_yuv, neon_bgr, COLOR_YUV2BGR);
    EXPECT_EQ(
        cpu::last_dispatch_tag(),
        cpu::neon_runtime_available()
            ? cpu::DispatchTag::NEON
            : (detail::yuv_ui::enabled(257)
                  ? cpu::DispatchTag::OpenCVUI : cpu::DispatchTag::Scalar));
    {
        SCOPED_TRACE("YUV2BGR");
        expect_u8_mat_equal(scalar_bgr, neon_bgr);
    }
}

TEST(CvtColorDispatchInternalTest, yuv_decode_ui_plane_offsets_channel_order_and_tail)
{
    const cvh::test::DispatchModeGuard guard;
    for (const int width : {14, 16, 34, 66})
    {
        for (const int code : {COLOR_BGR2YUV, COLOR_RGB2YUV,
                               COLOR_YUV2BGR_NV12, COLOR_YUV2RGB_NV12,
                               COLOR_YUV2BGR_NV21, COLOR_YUV2RGB_NV21,
                               COLOR_YUV2BGR_I420, COLOR_YUV2RGB_I420,
                               COLOR_YUV2BGR_YV12, COLOR_YUV2RGB_YV12,
                               COLOR_YUV2BGR, COLOR_YUV2RGB})
        {
            const bool packed = code == COLOR_YUV2BGR || code == COLOR_YUV2RGB ||
                                code == COLOR_BGR2YUV || code == COLOR_RGB2YUV;
            Mat parent({packed ? 18 : 27, width + 7}, packed ? CV_8UC3 : CV_8UC1);
            fill_color_pattern(parent);
            Mat src = parent(Range::all(), Range(1, width + 1));
            Mat ref;
            cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
            cvtColor(src, ref, code);
            for (auto mode : {cpu::DispatchMode::OpenCVUIOnly, cpu::DispatchMode::Avx2Only})
            {
                cpu::set_dispatch_mode(mode);
                Mat actual;
                cvtColor(src, actual, code);
                const bool avx2 = !packed && width >= 16 && cpu::avx2_fma_runtime_available() &&
                                  mode == cpu::DispatchMode::Avx2Only;
                EXPECT_EQ(cpu::last_dispatch_tag(),
                          avx2 ? cpu::DispatchTag::AVX2
                               : detail::yuv_ui::enabled(width) ? cpu::DispatchTag::OpenCVUI
                                                               : cpu::DispatchTag::Scalar);
                expect_u8_mat_equal(ref, actual);
            }
        }
    }
}

TEST(CvtColorDispatchTest, packed_422_decode_matches_scalar_for_both_orders_and_tails)
{
    for (int width : {2, 14, 16, 18, 32, 34, 642})
    {
        Mat storage({7, width + 5}, CV_8UC2);
        for (std::size_t i = 0; i < storage.total() * 2; ++i)
            storage.data[i] = static_cast<uchar>((i * 97 + i / 5) & 255);
        Mat input = storage(Range(1, 6), Range(1, width + 1));
        for (int code : {COLOR_YUV2BGR_YUY2, COLOR_YUV2RGB_YUY2,
                         COLOR_YUV2BGR_UYVY, COLOR_YUV2RGB_UYVY})
        {
            Mat scalar;
            {
                cvh::test::DispatchModeGuard guard(cpu::DispatchMode::ScalarOnly);
                cvtColor(input, scalar, code);
            }
            for (auto mode : {cpu::DispatchMode::Auto, cpu::DispatchMode::OpenCVUIOnly,
                              cpu::DispatchMode::Avx2Only})
            {
                cvh::test::DispatchModeGuard guard(mode);
                Mat output;
                cvtColor(input, output, code);
                expect_u8_mat_equal(scalar, output);
                const bool avx = width >= 16 && mode != cpu::DispatchMode::OpenCVUIOnly &&
                                 cpu::avx2_fma_runtime_available();
                EXPECT_EQ(cpu::last_dispatch_tag() == cpu::DispatchTag::AVX2, avx);
            }
        }
    }
}
