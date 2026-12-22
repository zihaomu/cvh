#include "test/support/dispatch_mode_guard.hpp"
#include "test/imgproc/support/intensity_filter_test_utils.hpp"

TEST(ColormapTest, apply_color_map_uses_bgr_and_user_lut)
{
    Mat values({1, 3}, CV_8UC1);
    values.at<uchar>(0, 0) = 0;
    values.at<uchar>(0, 1) = 128;
    values.at<uchar>(0, 2) = 255;
    Mat colored;
    applyColorMap(values, colored, COLORMAP_AUTUMN);
    EXPECT_EQ(colored.type(), CV_8UC3);
    EXPECT_EQ(colored.at<uchar>(0, 0, 0), 0);
    EXPECT_EQ(colored.at<uchar>(0, 0, 2), 255);
    EXPECT_EQ(colored.at<uchar>(0, 2, 1), 255);

    Mat lookup_parent({258, 3}, CV_8UC3);
    Mat lookup = lookup_parent(Range(1, 257), Range(1, 2));
    for (int i = 0; i < 256; ++i)
    {
        lookup.at<uchar>(i, 0, 0) = static_cast<uchar>(i);
        lookup.at<uchar>(i, 0, 1) = static_cast<uchar>(255 - i);
        lookup.at<uchar>(i, 0, 2) = 17;
    }
    applyColorMap(values, colored, lookup);
    EXPECT_EQ(colored.at<uchar>(0, 1, 0), 128);
    EXPECT_EQ(colored.at<uchar>(0, 1, 1), 127);
    EXPECT_EQ(colored.at<uchar>(0, 1, 2), 17);
    EXPECT_THROW(
        applyColorMap(values, colored, COLORMAP_VIRIDIS),
        Exception);
}

TEST(ColormapTest, builtin_table_matches_all_values_with_strides_and_in_place)
{
    for (int cols : {255, 256, 259})
    {
        Mat storage({4, cols + 5}, CV_8UC1);
        Mat src = storage(Range(1, 3), Range(1, cols + 1));
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < cols; ++x)
                src.at<uchar>(y, x) = static_cast<uchar>(x + 23 * y);
        for (int id : {COLORMAP_AUTUMN, COLORMAP_JET, COLORMAP_WINTER, COLORMAP_COOL, COLORMAP_HOT})
        {
            Mat expected;
            {
                cvh::test::DispatchModeGuard mode(cpu::DispatchMode::ScalarOnly);
                applyColorMap(src, expected, id);
                EXPECT_STREQ(cpu::last_kernel_route(), "colormap_direct");
            }
            cvh::test::DispatchModeGuard mode(cpu::DispatchMode::Auto);
            Mat parent({2, cols + 3}, CV_8UC3);
            parent.setTo(Scalar::all(47));
            Mat actual = parent(Range::all(), Range(1, cols + 1));
            applyColorMap(src, actual, id);
            EXPECT_STREQ(cpu::last_kernel_route(), CVH_ENABLE_OPTIMIZATION && cols >= 256
                ? "colormap_lut256" : "colormap_direct");
            Mat alias = src.clone();
            applyColorMap(alias, alias, id);
            for (int y = 0; y < 2; ++y)
            {
                EXPECT_EQ(parent.at<uchar>(y, 0, 2), 47);
                EXPECT_EQ(parent.at<uchar>(y, cols + 1, 0), 47);
                for (int x = 0; x < cols; ++x)
                    for (int c = 0; c < 3; ++c)
                    {
                        EXPECT_EQ(expected.at<uchar>(y, x, c), actual.at<uchar>(y, x, c));
                        EXPECT_EQ(expected.at<uchar>(y, x, c), alias.at<uchar>(y, x, c));
                    }
            }
        }
    }
}
