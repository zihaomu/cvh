#include "test/imgproc/support/morphology_derivatives_test_utils.hpp"
#include "test/support/dispatch_mode_guard.hpp"

#include <algorithm>
#include <string>

TEST(MorphologyTest, erode_dilate_u8_c1_matches_reference)
{
    Mat src({7, 9}, CV_8UC1);
    fill_u8_pattern(src);

    Mat erode_actual;
    Mat dilate_actual;
    erode(src, erode_actual, Mat(), Point(-1, -1), 1, BORDER_REPLICATE);
    dilate(src, dilate_actual, Mat(), Point(-1, -1), 1, BORDER_REPLICATE);

    const Mat erode_expected = morph_reference_u8(src, true, BORDER_REPLICATE, Scalar::all(255.0));
    const Mat dilate_expected = morph_reference_u8(src, false, BORDER_REPLICATE, Scalar::all(0.0));

    EXPECT_EQ(max_abs_diff_u8(erode_actual, erode_expected), 0);
    EXPECT_EQ(max_abs_diff_u8(dilate_actual, dilate_expected), 0);
}

TEST(MorphologyTest, erode_dilate_u8_c3_roi_matches_reference)
{
    Mat src_full({8, 10}, CV_8UC3);
    fill_u8_pattern(src_full);
    Mat roi = src_full(Range(1, 7), Range(2, 9));

    Mat erode_actual;
    Mat dilate_actual;
    erode(roi, erode_actual, Mat(), Point(-1, -1), 1, BORDER_REPLICATE);
    dilate(roi, dilate_actual, Mat(), Point(-1, -1), 1, BORDER_REPLICATE);

    const Mat erode_expected = morph_reference_u8(roi, true, BORDER_REPLICATE, Scalar::all(255.0));
    const Mat dilate_expected = morph_reference_u8(roi, false, BORDER_REPLICATE, Scalar::all(0.0));

    EXPECT_EQ(max_abs_diff_u8(erode_actual, erode_expected), 0);
    EXPECT_EQ(max_abs_diff_u8(dilate_actual, dilate_expected), 0);
}

TEST(MorphologyTest, rect3x3_c3_c4_odd_roi_matches_in_forced_scalar_and_ui)
{
    const Scalar border_value(17.0, 53.0, 101.0, 211.0);
    for (const int channels : {3, 4})
    {
        Mat parent({23, 45}, CV_MAKETYPE(CV_8U, channels));
        fill_u8_pattern(parent);
        const Mat roi = parent(Range(1, 22), Range(2, 41));

        for (const int border_type : {BORDER_REPLICATE, BORDER_CONSTANT})
        {
            SCOPED_TRACE(
                std::string("channels=") + std::to_string(channels) +
                ", border=" + std::to_string(border_type));
            for (const bool is_erode : {true, false})
            {
                SCOPED_TRACE(is_erode ? "erode" : "dilate");
                const Mat expected = morph_reference_u8(
                    roi, is_erode, border_type, border_value);
                Mat scalar_actual;
                {
                    cvh::test::DispatchModeGuard guard(
                        cpu::DispatchMode::ScalarOnly);
                    if (is_erode)
                    {
                        erode(
                            roi,
                            scalar_actual,
                            Mat(),
                            Point(-1, -1),
                            1,
                            border_type,
                            border_value);
                    }
                    else
                    {
                        dilate(
                            roi,
                            scalar_actual,
                            Mat(),
                            Point(-1, -1),
                            1,
                            border_type,
                            border_value);
                    }
                    EXPECT_EQ(
                        cpu::last_dispatch_tag(),
                        cpu::DispatchTag::Scalar);
                }

                Mat ui_actual;
                {
                    cvh::test::DispatchModeGuard guard(
                        cpu::DispatchMode::OpenCVUIOnly);
                    if (is_erode)
                    {
                        erode(
                            roi,
                            ui_actual,
                            Mat(),
                            Point(-1, -1),
                            1,
                            border_type,
                            border_value);
                    }
                    else
                    {
                        dilate(
                            roi,
                            ui_actual,
                            Mat(),
                            Point(-1, -1),
                            1,
                            border_type,
                            border_value);
                    }
                    EXPECT_EQ(
                        cpu::last_dispatch_tag(),
                        cvh::test::expected_fixed_width_dispatch_tag());
                }

                EXPECT_EQ(max_abs_diff_u8(scalar_actual, expected), 0);
                EXPECT_EQ(max_abs_diff_u8(ui_actual, expected), 0);
            }
        }
    }
}

TEST(MorphologyTest, gradient_and_hats_respect_padded_input_and_output)
{
    for (int channels : {1, 3, 4})
    for (int width : {1, 17, 35})
    for (int operation : {MORPH_GRADIENT, MORPH_TOPHAT, MORPH_BLACKHAT})
    for (auto mode : {cpu::DispatchMode::Auto, cpu::DispatchMode::OpenCVUIOnly,
                      cpu::DispatchMode::ScalarOnly})
    {
        cvh::test::DispatchModeGuard guard(mode);
        SCOPED_TRACE(::testing::Message() << channels << " channels, width " << width
                     << ", op " << operation << ", mode " << int(mode));
        const int type = CV_MAKETYPE(CV_8U, channels);
        Mat storage({7, width + 5}, type);
        fill_u8_pattern(storage);
        Mat src = storage.colRange(1, width + 1);
        Mat reference;
        const int border = BORDER_REPLICATE | BORDER_ISOLATED;
        morphologyEx(src.clone(), reference, operation, Mat(), Point(-1, -1), 1, border);
        Mat padded({7, width + 7}, type);
        padded.setTo(Scalar::all(173));
        Mat dst = padded.colRange(2, width + 2);
        Mat in_place = src.clone();
        morphologyEx(in_place, in_place, operation, Mat(), Point(-1, -1), 1, border);
        EXPECT_EQ(max_abs_diff_u8(in_place, reference), 0);
        const uchar* start = dst.data;
        morphologyEx(src, dst, operation, Mat(), Point(-1, -1), 1, border);
        ASSERT_EQ(dst.data, start);
        for (int y = 0; y < 7; ++y)
        {
            const uchar* row = padded.data + y * padded.step(0);
            const uchar* expected = reference.data + y * reference.step(0);
            ASSERT_TRUE(std::equal(expected, expected + width * channels, row + 2 * channels));
            for (int x = 0; x < (width + 7) * channels; ++x)
                if (x < 2 * channels || x >= (width + 2) * channels)
                    ASSERT_EQ(row[x], 173);
        }
    }
}

TEST(MorphologyTest, morphologyEx_open_close_gradient_match_reference)
{
    Mat src({9, 11}, CV_8UC3);
    fill_u8_pattern(src);

    Mat expected_erode = morph_reference_u8(src, true, BORDER_REPLICATE, Scalar::all(255.0));
    Mat expected_dilate = morph_reference_u8(src, false, BORDER_REPLICATE, Scalar::all(0.0));

    Mat expected_open;
    dilate(expected_erode, expected_open, Mat(), Point(-1, -1), 1, BORDER_REPLICATE);
    Mat expected_close;
    erode(expected_dilate, expected_close, Mat(), Point(-1, -1), 1, BORDER_REPLICATE);

    Mat expected_gradient({src.size[0], src.size[1]}, src.type());
    const size_t count = src.total() * static_cast<size_t>(src.channels());
    for (size_t i = 0; i < count; ++i)
    {
        expected_gradient.data[i] =
            static_cast<uchar>(static_cast<int>(expected_dilate.data[i]) - static_cast<int>(expected_erode.data[i]));
    }

    Mat actual_open;
    Mat actual_close;
    Mat actual_gradient;
    morphologyEx(src, actual_open, MORPH_OPEN, Mat(), Point(-1, -1), 1, BORDER_REPLICATE);
    morphologyEx(src, actual_close, MORPH_CLOSE, Mat(), Point(-1, -1), 1, BORDER_REPLICATE);
    morphologyEx(src, actual_gradient, MORPH_GRADIENT, Mat(), Point(-1, -1), 1, BORDER_REPLICATE);

    EXPECT_EQ(max_abs_diff_u8(actual_open, expected_open), 0);
    EXPECT_EQ(max_abs_diff_u8(actual_close, expected_close), 0);
    EXPECT_EQ(max_abs_diff_u8(actual_gradient, expected_gradient), 0);
}

TEST(MorphologyTest, morphologyEx_tophat_blackhat_match_reference)
{
    Mat src({9, 12}, CV_8UC4);
    fill_u8_pattern(src);

    const Mat expected_erode = morph_reference_u8(src, true, BORDER_REPLICATE, Scalar::all(255.0));
    const Mat expected_dilate = morph_reference_u8(src, false, BORDER_REPLICATE, Scalar::all(0.0));
    const Mat expected_open = morph_reference_u8(expected_erode, false, BORDER_REPLICATE, Scalar::all(0.0));
    const Mat expected_close = morph_reference_u8(expected_dilate, true, BORDER_REPLICATE, Scalar::all(255.0));

    Mat expected_tophat({src.size[0], src.size[1]}, src.type());
    Mat expected_blackhat({src.size[0], src.size[1]}, src.type());
    const size_t count = src.total() * static_cast<size_t>(src.channels());
    for (size_t i = 0; i < count; ++i)
    {
        const int tophat = static_cast<int>(src.data[i]) - static_cast<int>(expected_open.data[i]);
        const int blackhat = static_cast<int>(expected_close.data[i]) - static_cast<int>(src.data[i]);
        expected_tophat.data[i] = static_cast<uchar>(tophat < 0 ? 0 : tophat);
        expected_blackhat.data[i] = static_cast<uchar>(blackhat < 0 ? 0 : blackhat);
    }

    Mat actual_tophat;
    Mat actual_blackhat;
    morphologyEx(src, actual_tophat, MORPH_TOPHAT, Mat(), Point(-1, -1), 1, BORDER_REPLICATE);
    morphologyEx(src, actual_blackhat, MORPH_BLACKHAT, Mat(), Point(-1, -1), 1, BORDER_REPLICATE);

    EXPECT_EQ(max_abs_diff_u8(actual_tophat, expected_tophat), 0);
    EXPECT_EQ(max_abs_diff_u8(actual_blackhat, expected_blackhat), 0);
}

TEST(MorphologyTest, morphologyEx_hitmiss_signed_kernel_semantics)
{
    Mat src({3, 3}, CV_8UC1);
    src = 0;
    src.at<uchar>(1, 1) = 255;

    Mat kernel({3, 3}, CV_8SC1);
    kernel = 0;
    kernel.at<schar>(0, 1) = -1;
    kernel.at<schar>(1, 0) = -1;
    kernel.at<schar>(1, 1) = 1;
    kernel.at<schar>(1, 2) = -1;
    kernel.at<schar>(2, 1) = -1;

    Mat dst;
    morphologyEx(src, dst, MORPH_HITMISS, kernel);

    Mat expected({3, 3}, CV_8UC1);
    expected = 0;
    expected.at<uchar>(1, 1) = 255;
    EXPECT_EQ(max_abs_diff_u8(dst, expected), 0);

    src.at<uchar>(0, 1) = 255;
    morphologyEx(src, dst, MORPH_HITMISS, kernel);

    expected = 0;
    EXPECT_EQ(max_abs_diff_u8(dst, expected), 0);
}

TEST(MorphologyTest, rejects_unsupported_depth_and_iteration_count)
{
    Mat src_u8({5, 6}, CV_8UC1);
    fill_u8_pattern(src_u8);
    Mat src_u16({5, 6}, CV_16UC1);
    src_u16 = 7;
    Mat dst;

    EXPECT_THROW(erode(src_u16, dst), Exception);
    EXPECT_THROW(dilate(src_u16, dst), Exception);
    EXPECT_THROW(erode(src_u8, dst, Mat(), Point(-1, -1), 0, BORDER_REPLICATE), Exception);
}
