#include "test/support/dispatch_mode_guard.hpp"
#include "test/imgproc/support/intensity_filter_test_utils.hpp"

TEST(BilateralFilterTest, bilateral_filter_preserves_constants_and_rejects_alias)
{
    Mat constant({1, 7}, CV_8UC3);
    constant.setTo(Scalar(11, 37, 201));
    Mat filtered;
    bilateralFilter(
        constant, filtered, 5, 30.0, 2.0, BORDER_REFLECT_101);
    for (int x = 0; x < 7; ++x)
    {
        EXPECT_EQ(filtered.at<uchar>(0, x, 0), 11);
        EXPECT_EQ(filtered.at<uchar>(0, x, 1), 37);
        EXPECT_EQ(filtered.at<uchar>(0, x, 2), 201);
    }

    Mat edge({5, 5}, CV_32FC1);
    for (int y = 0; y < 5; ++y)
    {
        for (int x = 0; x < 5; ++x)
        {
            edge.at<float>(y, x) = x < 2 ? 0.0f : 100.0f;
        }
    }
    bilateralFilter(edge, filtered, 3, 1.0, 2.0);
    EXPECT_LT(filtered.at<float>(2, 1), 1.0f);
    EXPECT_GT(filtered.at<float>(2, 2), 99.0f);
    EXPECT_THROW(
        bilateralFilter(edge, edge, 3, 1.0, 2.0),
        Exception);
    EXPECT_THROW(
        bilateralFilter(edge, filtered, 3, 1.0, 2.0, BORDER_WRAP),
        Exception);
    EXPECT_THROW(
        bilateralFilter(
            edge,
            filtered,
            3,
            std::numeric_limits<double>::quiet_NaN(),
            2.0),
        Exception);
}

TEST(BilateralFilterTest, radius_two_gray_tables_preserve_order_and_rounding)
{
    for (int cols : {15, 16, 17, 65, 257})
    {
        Mat parent({66, cols + 7}, CV_8UC1);
        for (size_t i = 0; i < parent.total(); ++i)
            parent.data[i] = static_cast<uchar>(i * 167 + (i >> 2) + i / 13);
        const Mat src = parent(Range(1, 65), Range(3, cols + 3));
        for (int border : {BORDER_CONSTANT, BORDER_REFLECT, BORDER_REFLECT_101, BORDER_REPLICATE})
            for (double sigma : {0.0001, 7.75, 35.0, 250.0, 1e12})
            {
                Mat ref;
                {
                    cvh::test::DispatchModeGuard guard(cpu::DispatchMode::ScalarOnly);
                    bilateralFilter(src, ref, 5, sigma, 2.0, border);
                }
                cvh::test::DispatchModeGuard guard(cpu::DispatchMode::Auto);
                Mat storage({64, cols + 3}, CV_8UC1);
                Mat result = storage(Range::all(), Range(1, cols + 1));
                bilateralFilter(src, result, 5, sigma, 2.0, border);
                EXPECT_STREQ(bilateral_filter_detail::last_bilateral_algorithm_path(),
                    CVH_ENABLE_OPTIMIZATION && cols >= 16 ? "bilateral_gray_d5_lut" : "bilateral_u8_c1_padded");
                for (int r = 0; r < 64; ++r)
                    EXPECT_EQ(std::memcmp(result.data + r * result.step(0),
                                          ref.data + r * ref.step(0), cols), 0);
            }
    }
}
