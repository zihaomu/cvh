#include "test/imgproc/support/filter_test_utils.hpp"
#include "test/support/dispatch_mode_guard.hpp"

#include <cstring>

TEST(BoxFilterTest, boxfilter_non_contiguous_roi_custom_anchor_and_normalize_off_matches_reference)
{
    Mat parent({9, 13}, CV_8UC4);
    for (int y = 0; y < parent.size[0]; ++y)
    {
        for (int x = 0; x < parent.size[1]; ++x)
        {
            parent.at<uchar>(y, x, 0) = static_cast<uchar>((y * 17 + x * 3 + 11) % 256);
            parent.at<uchar>(y, x, 1) = static_cast<uchar>((y * 5 + x * 29 + 7) % 256);
            parent.at<uchar>(y, x, 2) = static_cast<uchar>((y * 13 + x * 19 + 3) % 256);
            parent.at<uchar>(y, x, 3) = static_cast<uchar>((y * 23 + x * 11 + 1) % 256);
        }
    }

    Mat roi = parent(Range(1, 8), Range(2, 12));
    ASSERT_FALSE(roi.isContinuous());

    const Size ksize(5, 3);
    const Point anchor(1, 0);

    Mat actual;
    boxFilter(roi, actual, -1, ksize, anchor, false, BORDER_REFLECT_101);

    const Mat expected = box_filter_reference_u8(parent, ksize, anchor, false, BORDER_REFLECT_101)(Range(1, 8), Range(2, 12));
    EXPECT_EQ(max_abs_diff_u8(actual, expected), 0);
}

TEST(BoxFilterTest, boxfilter_inplace_matches_reference_with_constant_border)
{
    Mat src({17, 19}, CV_8UC3);
    for (int y = 0; y < src.size[0]; ++y)
    {
        for (int x = 0; x < src.size[1]; ++x)
        {
            src.at<uchar>(y, x, 0) = static_cast<uchar>((y * 31 + x * 7 + 3) % 256);
            src.at<uchar>(y, x, 1) = static_cast<uchar>((y * 11 + x * 5 + 9) % 256);
            src.at<uchar>(y, x, 2) = static_cast<uchar>((y * 13 + x * 17 + 15) % 256);
        }
    }

    const Size ksize(7, 5);
    const Point anchor(-1, -1);
    const Mat expected = box_filter_reference_u8(src, ksize, anchor, true, BORDER_CONSTANT);

    Mat in_place = src.clone();
    boxFilter(in_place, in_place, -1, ksize, anchor, true, BORDER_CONSTANT);

    EXPECT_EQ(max_abs_diff_u8(in_place, expected), 0);
}

TEST(BoxFilterTest, supports_cv32f_boxfilter_roi_and_inplace)
{
    Mat base({9, 12}, CV_32FC4);
    for (int y = 0; y < base.size[0]; ++y)
    {
        for (int x = 0; x < base.size[1]; ++x)
        {
            for (int c = 0; c < 4; ++c)
            {
                base.at<float>(y, x, c) = static_cast<float>(y * 0.8 - x * 0.35 + c * 1.2);
            }
        }
    }
    Mat roi = base(Range(1, 8), Range(2, 11));
    ASSERT_FALSE(roi.isContinuous());

    Mat actual;
    boxFilter(roi, actual, -1, Size(5, 3), Point(1, 0), true, BORDER_REFLECT_101);
    const Mat expected = box_filter_reference_f32(base, Size(5, 3), Point(1, 0), true, BORDER_REFLECT_101)(Range(1, 8), Range(2, 11));
    EXPECT_LE(max_abs_diff_f32(actual, expected), 1e-5f);

    Mat in_place = roi.clone();
    const Mat in_place_ref = box_filter_reference_f32(in_place, Size(3, 3), Point(-1, -1), false, BORDER_CONSTANT);
    boxFilter(in_place, in_place, -1, Size(3, 3), Point(-1, -1), false, BORDER_CONSTANT);
    EXPECT_LE(max_abs_diff_f32(in_place, in_place_ref), 1e-5f);
}

TEST(BoxFilterTest, replicated_u8_means_preserve_exact_rounding_on_padded_rows)
{
    const cvh::test::DispatchModeGuard guard;
    for (int width : {15, 16, 17, 47, 64})
        for (int height : {1, 3, 19})
        {
            Mat parent({height + 2, width + 5}, CV_8UC1);
            Mat src = parent(Range(1, height + 1), Range(1, width + 1));
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x)
                    src.at<uchar>(y, x) = height == 1 ? 255 : static_cast<uchar>(y * 89 + x * 71);
            for (int k : {3, 5, 7, 9, 11, 13})
            {
                const auto apply = [&](Mat& dst) {
                    boxFilter(src, dst, -1, Size(k, k), Point(-1, -1), true,
                              BORDER_REPLICATE | BORDER_ISOLATED);
                };
                cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
                Mat expected;
                apply(expected);
                EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::Scalar);
                for (auto mode : {cpu::DispatchMode::Auto, cpu::DispatchMode::OpenCVUIOnly})
                {
                    cpu::set_dispatch_mode(mode);
                    Mat output({height, width + 2}, CV_8UC1);
                    output.setTo(Scalar::all(42));
                    Mat dst = output(Range::all(), Range(1, width + 1));
                    apply(dst);
#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SSE2
                    if (width >= 16 && k <= 11)
                    {
                        EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::OpenCVUI);
                        EXPECT_NE(std::strstr(cpu::last_kernel_route(), "rolling_u16"), nullptr);
                    }
#endif
                    for (int y = 0; y < height; ++y)
                    {
                        EXPECT_EQ(output.at<uchar>(y, 0), 42);
                        EXPECT_EQ(output.at<uchar>(y, width + 1), 42);
                        EXPECT_EQ(std::memcmp(dst.data + y * dst.step(0),
                                              expected.data + y * expected.step(0), width), 0);
                    }
                }
            }
        }

    // The rolling update still needs the original first row after producing
    // output. A one-column shift shares storage without sharing data pointers.
    for (auto mode : {cpu::DispatchMode::ScalarOnly, cpu::DispatchMode::Auto,
                      cpu::DispatchMode::OpenCVUIOnly})
    {
        cpu::set_dispatch_mode(mode);
        for (bool external : {false, true})
        {
            std::vector<uchar> bytes(3 * 17);
            Mat parent = external ? Mat({3, 17}, CV_8UC1, bytes.data()) : Mat({3, 17}, CV_8UC1);
            for (int y = 0; y < 3; ++y)
                for (int x = 0; x < 17; ++x)
                    parent.at<uchar>(y, x) = static_cast<uchar>(100 * y);
            Mat src = parent(Range::all(), Range(0, 16));
            Mat dst = parent(Range::all(), Range(1, 17));
            boxFilter(src, dst, -1, Size(5, 5), Point(-1, -1), true,
                      BORDER_REPLICATE | BORDER_ISOLATED);
            for (int y = 0; y < 3; ++y)
                for (int x = 0; x < 16; ++x)
                    EXPECT_EQ(dst.at<uchar>(y, x), 60 + y * 40);
        }
    }
}
