#include "test/imgproc/support/intensity_filter_test_utils.hpp"
#include "test/support/dispatch_mode_guard.hpp"

#include <cstring>

TEST(AdaptiveThresholdTest, adaptive_threshold_covers_mean_gaussian_and_in_place)
{
    Mat ramp({7, 9}, CV_8UC1);
    for (int y = 0; y < ramp.size.p[0]; ++y)
    {
        for (int x = 0; x < ramp.size.p[1]; ++x)
        {
            ramp.at<uchar>(y, x) =
                static_cast<uchar>(10 * x + y);
        }
    }
    Mat mean_binary;
    adaptiveThreshold(
        ramp,
        mean_binary,
        200,
        ADAPTIVE_THRESH_MEAN_C,
        THRESH_BINARY,
        3,
        2.0);
    EXPECT_EQ(mean_binary.type(), CV_8UC1);
    EXPECT_TRUE(
        mean_binary.at<uchar>(3, 4) == 0 ||
        mean_binary.at<uchar>(3, 4) == 200);

    Mat gaussian_inverse = ramp.clone();
    adaptiveThreshold(
        gaussian_inverse,
        gaussian_inverse,
        255,
        ADAPTIVE_THRESH_GAUSSIAN_C,
        THRESH_BINARY_INV,
        5,
        -1.25);
    EXPECT_EQ(gaussian_inverse.shape(), ramp.shape());
    EXPECT_THROW(
        adaptiveThreshold(
            ramp,
            mean_binary,
            255,
            ADAPTIVE_THRESH_MEAN_C,
            THRESH_BINARY,
            4,
            1.0),
        Exception);
    EXPECT_THROW(
        adaptiveThreshold(
            ramp,
            mean_binary,
            255,
            ADAPTIVE_THRESH_MEAN_C,
            THRESH_BINARY,
            3,
            std::numeric_limits<double>::infinity()),
        Exception);
    EXPECT_THROW(
        adaptiveThreshold(
            ramp,
            mean_binary,
            255,
            99,
            THRESH_BINARY,
            3,
            1.0),
        Exception);
}

TEST(AdaptiveThresholdTest, mean_threshold_matches_scalar_with_odd_width_and_in_place)
{
    const cvh::test::DispatchModeGuard guard;
    Mat parent({21, 71}, CV_8UC1);
    Mat src = parent(Range(1, 20), Range(1, 68));
    for (int y = 0; y < 19; ++y)
        for (int x = 0; x < 67; ++x)
            src.at<uchar>(y, x) = static_cast<uchar>(13 * x + 37 * y + x * y);
    for (int mode : {THRESH_BINARY, THRESH_BINARY_INV})
    {
        cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
        Mat ref;
        adaptiveThreshold(src, ref, 213, ADAPTIVE_THRESH_MEAN_C, mode, 11, -1.75);
        cpu::set_dispatch_mode(cpu::DispatchMode::Auto);
        Mat actual = src.clone();
        adaptiveThreshold(actual, actual, 213, ADAPTIVE_THRESH_MEAN_C, mode, 11, -1.75);
        for (int y = 0; y < 19; ++y)
            EXPECT_EQ(std::memcmp(actual.data + y * actual.step(0), ref.data + y * ref.step(0), 67), 0);

        Mat shifted = parent.clone();
        Mat left = shifted(Range(1, 20), Range(1, 68));
        Mat right = shifted(Range(1, 20), Range(2, 69));
        adaptiveThreshold(left, right, 213, ADAPTIVE_THRESH_MEAN_C, mode, 11, -1.75);
        for (int y = 0; y < 19; ++y)
            EXPECT_EQ(std::memcmp(right.data + y * right.step(0), ref.data + y * ref.step(0), 67), 0);
    }
}
