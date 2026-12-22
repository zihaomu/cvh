#include "test/support/dispatch_mode_guard.hpp"
#include "test/imgproc/support/kernel_family_test_utils.hpp"

TEST(SqrBoxFilterTest, squared_box_filter_uses_wide_accumulation)
{
    Mat large({35, 35}, CV_8UC1);
    large.setTo(Scalar::all(255));
    Mat normalized;
    sqrBoxFilter(
        large,
        normalized,
        CV_64F,
        Size(31, 31),
        Point(-1, -1),
        true,
        BORDER_REPLICATE);
    EXPECT_DOUBLE_EQ(normalized.at<double>(17, 17), 65025.0);

    Mat unnormalized;
    sqrBoxFilter(
        large,
        unnormalized,
        CV_64F,
        Size(31, 31),
        Point(-1, -1),
        false,
        BORDER_REPLICATE);
    EXPECT_DOUBLE_EQ(
        unnormalized.at<double>(17, 17), 65025.0 * 31.0 * 31.0);

    Mat color_parent({5, 7}, CV_32FC3);
    color_parent.setTo(Scalar(1.0, 2.0, 3.0));
    Mat color_roi = color_parent(Range(1, 5), Range(1, 6));
    Mat color_result;
    sqrBoxFilter(
        color_roi,
        color_result,
        CV_32F,
        Size(3, 3),
        Point(-1, -1),
        true,
        BORDER_REPLICATE | BORDER_ISOLATED);
    EXPECT_FLOAT_EQ(color_result.at<float>(2, 2, 0), 1.0f);
    EXPECT_FLOAT_EQ(color_result.at<float>(2, 2, 2), 9.0f);
}

TEST(SqrBoxFilterTest, rejects_unsupported_output_depth)
{
    Mat source({3, 3}, CV_32FC1);
    Mat output;

    EXPECT_THROW(
        sqrBoxFilter(source, output, CV_16S, Size(3, 3)),
        Exception);
}

TEST(SqrBoxFilterTest, centered_f64_ring_matches_wide_sum_with_roi_and_alias)
{
    for (int cols : {1, 2, 17, 640})
        for (int rows : {1, 7})
        {
            Mat storage({rows + 2, cols + 3}, CV_8UC1);
            for (std::size_t i = 0; i < storage.total(); ++i)
                storage.data[i] = static_cast<uchar>(i % 4 ? 255 : i * 17);
            const Mat image = storage(Range(1, rows + 1), Range(1, cols + 1));
            for (int border : {BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_REFLECT_101})
                for (bool normalize : {false, true})
                {
                    Mat expected;
                    {
                        cvh::test::DispatchModeGuard guard(cpu::DispatchMode::ScalarOnly);
                        sqrBoxFilter(image, expected, CV_64F, Size(3, 3), Point(-1, -1), normalize, border);
                    }
                    cvh::test::DispatchModeGuard guard(cpu::DispatchMode::Auto);
                    Mat result_parent({rows, cols + 2}, CV_64FC1);
                    Mat result = result_parent(Range::all(), Range(1, cols + 1));
                    sqrBoxFilter(image, result, CV_64F, Size(3, 3), Point(1, 1), normalize, border);
                    EXPECT_STREQ(cpu::last_kernel_route(), CVH_ENABLE_OPTIMIZATION && cols >= 2
                        ? "squared_box_3x3_ring_s32" : "sliding_wide_sum");
                    Mat alias = image.clone();
                    sqrBoxFilter(alias, alias, CV_64F, Size(3, 3), Point(-1, -1), normalize, border);
                    for (int y = 0; y < rows; ++y)
                        for (int x = 0; x < cols; ++x)
                        {
                            EXPECT_EQ(result.at<double>(y, x), expected.at<double>(y, x));
                            EXPECT_EQ(alias.at<double>(y, x), expected.at<double>(y, x));
                        }
                }
        }

    // Same storage, different start addresses. The first output row would
    // otherwise overwrite input rows before the three-row loop sees them.
    std::vector<double> shared(7 * 17);
    Mat overlapping_src({7, 17}, CV_8UC1, reinterpret_cast<uchar*>(shared.data()) + 1);
    Mat overlapping_dst({7, 17}, CV_64FC1, shared.data());
    for (int i = 0; i < 7 * 17; ++i)
        overlapping_src.data[i] = static_cast<uchar>(i * 37);
    cvh::test::DispatchModeGuard guard(cpu::DispatchMode::Auto);
    Mat reference;
    sqrBoxFilter(overlapping_src, reference, CV_64F, Size(3, 3));
    sqrBoxFilter(overlapping_src, overlapping_dst, CV_64F, Size(3, 3));
    EXPECT_STREQ(cpu::last_kernel_route(), "sliding_wide_sum");
    for (int y = 0; y < 7; ++y)
        for (int x = 0; x < 17; ++x)
            EXPECT_EQ(overlapping_dst.at<double>(y, x), reference.at<double>(y, x));
    Mat floating({7, 17}, CV_32FC1);
    floating.setTo(Scalar::all(1));
    sqrBoxFilter(floating, reference, CV_64F, Size(3, 3));
    EXPECT_STREQ(cpu::last_kernel_route(), "squared_box_generic");
    EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::Scalar);
}
