#include "test/imgproc/support/canny_test_utils.hpp"

TEST(CannyTest, canny_u8_matches_reference_for_aperture3_modes)
{
    Mat src({63, 97}, CV_8UC1);
    fill_u8_pattern(src, 0x12345678u);

    for (bool l2 : {false, true})
    {
        Mat actual;
        Canny(src, actual, 50.0, 130.0, 3, l2);
        const Mat expected = canny_reference(src, 50.0, 130.0, 3, l2);
        EXPECT_EQ(max_abs_diff_u8(actual, expected), 0);
    }
}

TEST(CannyTest, canny_u8_matches_reference_for_aperture5_modes)
{
    Mat src({65, 89}, CV_8UC1);
    fill_u8_pattern(src, 0x89abcdefu);

    for (bool l2 : {false, true})
    {
        Mat actual;
        Canny(src, actual, 120.0, 340.0, 5, l2);
        const Mat expected = canny_reference(src, 120.0, 340.0, 5, l2);
        EXPECT_EQ(max_abs_diff_u8(actual, expected), 0);
    }
}

TEST(CannyTest, canny_derivative_overload_matches_reference)
{
    Mat src({57, 91}, CV_8UC1);
    fill_u8_pattern(src, 0xfeedbeefu);

    Mat dx;
    Mat dy;
    sobel_reference_u8_to_s16(src, dx, dy, 3);

    Mat actual;
    Canny(dx, dy, actual, 40.0, 110.0, false);
    const Mat expected = canny_reference_from_derivatives(dx, dy, 40.0, 110.0, false);
    EXPECT_EQ(max_abs_diff_u8(actual, expected), 0);
}

TEST(CannyTest, non_contiguous_roi_matches_reference)
{
    Mat src_full({80, 120}, CV_8UC1);
    fill_u8_pattern(src_full, 0x11223344u);
    Mat roi = src_full(Range(7, 71), Range(11, 109));

    Mat actual;
    Canny(roi, actual, 70.0, 160.0, 3, true);
    const Mat expected = canny_reference(roi, 70.0, 160.0, 3, true);
    EXPECT_EQ(max_abs_diff_u8(actual, expected), 0);
}

TEST(CannyTest, invalid_arguments_throw)
{
    Mat src_u8({8, 9}, CV_8UC1);
    fill_u8_pattern(src_u8, 0x42u);
    Mat src_u8c3({8, 9}, CV_8UC3);
    Mat src_u16({8, 9}, CV_16UC1);
    Mat empty;
    Mat out;

    EXPECT_THROW(Canny(empty, out, 10.0, 20.0, 3, false), Exception);
    EXPECT_THROW(Canny(src_u8c3, out, 10.0, 20.0, 3, false), Exception);
    EXPECT_THROW(Canny(src_u16, out, 10.0, 20.0, 3, false), Exception);
    EXPECT_THROW(Canny(src_u8, out, 10.0, 20.0, 7, false), Exception);

    Mat dx({8, 9}, CV_16SC1);
    Mat dy_bad_type({8, 9}, CV_8UC1);
    Mat dy_bad_size({9, 8}, CV_16SC1);
    Mat dx_c3({8, 9}, CV_16SC3);

    EXPECT_THROW(Canny(dx, dy_bad_type, out, 10.0, 20.0, false), Exception);
    EXPECT_THROW(Canny(dx, dy_bad_size, out, 10.0, 20.0, false), Exception);
    EXPECT_THROW(Canny(dx_c3, dx, out, 10.0, 20.0, false), Exception);
}

TEST(CannyTest, direction_boundaries_and_weak_components_match_reference)
{
    for (int x = 0; x <= 32768; ++x)
    {
        const double boundary = std::tan(CV_PI / 8.0) * x;
        for (int y = static_cast<int>(boundary); y <= static_cast<int>(boundary) + 1; ++y)
            ASSERT_EQ(y * 33461 < x * 13860, y < boundary);
    }
    for (int width : {1, 3, 17, 67})
    {
        Mat xs({7, width + 3}, CV_16SC1);
        Mat ys({7, width + 3}, CV_16SC1);
        std::fill_n(reinterpret_cast<short*>(xs.data), xs.total(), 0);
        std::fill_n(reinterpret_cast<short*>(ys.data), ys.total(), 0);
        Mat dx = xs(Range(1, 6), Range(1, width + 1));
        Mat dy = ys(Range(1, 6), Range(1, width + 1));
        for (int x = 0; x < width; ++x)
        {
            dy.at<short>(0, x) = x == width - 1 ? 200 : 80;
            dy.at<short>(2, x) = 80;
            dx.at<short>(4, x) = x % 2 ? -32768 : 32767;
            dy.at<short>(4, x) = x % 3 ? 13573 : -13574;
        }
        for (bool l2 : {false, true})
        {
            Mat actual;
            Canny(dx, dy, actual, 120, 40, l2);
            const auto expected = canny_reference_from_derivatives(dx, dy, 120, 40, l2);
            EXPECT_EQ(max_abs_diff_u8(actual, expected), 0);
            EXPECT_EQ(actual.at<uchar>(0, 0), 255);
            EXPECT_EQ(actual.at<uchar>(2, 0), 0);
        }
    }
}
