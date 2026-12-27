#include "test/imgproc/support/pyramid_color_test_utils.hpp"
#include "test/support/dispatch_mode_guard.hpp"

TEST(AccumulateTest, accumulate_family_covers_mask_and_repeated_updates)
{
    Mat src1({3, 4}, CV_8UC3);
    Mat src2({3, 4}, CV_8UC3);
    for (int y = 0; y < 3; ++y)
    {
        for (int x = 0; x < 4; ++x)
        {
            for (int ch = 0; ch < 3; ++ch)
            {
                src1.at<uchar>(y, x, ch) =
                    static_cast<uchar>(1 + x + y + ch);
                src2.at<uchar>(y, x, ch) =
                    static_cast<uchar>(2 + 2 * x + ch);
            }
        }
    }
    Mat mask({3, 4}, CV_8UC1);
    for (int y = 0; y < 3; ++y)
    {
        for (int x = 0; x < 4; ++x)
        {
            mask.at<uchar>(y, x) = ((x + y) & 1) ? 255 : 0;
        }
    }

    Mat dst({3, 4}, CV_32FC3);
    dst.setTo(Scalar::all(1.0));
    accumulate(src1, dst, mask);
    accumulate(src1, dst, mask);
    EXPECT_FLOAT_EQ(dst.at<float>(0, 0, 0), 1.0f);
    EXPECT_FLOAT_EQ(
        dst.at<float>(0, 1, 2),
        1.0f + 2.0f * src1.at<uchar>(0, 1, 2));

    dst.setTo(Scalar::all(0.0));
    accumulateSquare(src1, dst);
    EXPECT_FLOAT_EQ(
        dst.at<float>(2, 3, 1),
        static_cast<float>(
            src1.at<uchar>(2, 3, 1) *
            src1.at<uchar>(2, 3, 1)));

    dst.setTo(Scalar::all(0.0));
    accumulateProduct(src1, src2, dst, mask);
    EXPECT_FLOAT_EQ(dst.at<float>(0, 0, 0), 0.0f);
    EXPECT_FLOAT_EQ(
        dst.at<float>(1, 0, 2),
        static_cast<float>(
            src1.at<uchar>(1, 0, 2) *
            src2.at<uchar>(1, 0, 2)));

    Mat wrong;
    EXPECT_THROW(accumulate(src1, wrong), Exception);
}

TEST(AccumulateTest, operations_match_on_strided_rows_with_masks_and_tails)
{
    const cvh::test::DispatchModeGuard guard;
    for (int depth : {CV_8U, CV_32F})
        for (int channels : {1, 3, 4})
        {
            const int type = CV_MAKETYPE(depth, channels);
            Mat first({3, 10}, type), second({3, 11}, type);
            Mat a = first(Range(0, 3), Range(1, 8));
            Mat b = second(Range(0, 3), Range(2, 9));
            Mat mask({3, 7}, CV_8UC1);
            Mat parent({3, 12}, CV_MAKETYPE(CV_32F, channels));
            Mat out = parent(Range(0, 3), Range(1, 8));
            auto value = [depth](int i) {
                return depth == CV_8U ? float(i) : 0.25f * i - 3.5f;
            };
            for (int y = 0; y < 3; ++y)
                for (int x = 0; x < 7; ++x)
                {
                    mask.at<uchar>(y, x) = (x + y) % 2;
                    for (int c = 0; c < channels; ++c)
                    {
                        const int i = x + 7 * y + c;
                        if (depth == CV_8U)
                        {
                            a.at<uchar>(y, x, c) = static_cast<uchar>(i);
                            b.at<uchar>(y, x, c) = static_cast<uchar>(31 - i);
                        }
                        else
                        {
                            a.at<float>(y, x, c) = value(i);
                            b.at<float>(y, x, c) = value(31 - i);
                        }
                    }
                }

            for (auto mode : {cpu::DispatchMode::ScalarOnly, cpu::DispatchMode::OpenCVUIOnly,
                              cpu::DispatchMode::Auto})
                for (bool masked : {false, true})
                {
                    cpu::set_dispatch_mode(mode);
                    const Mat m = masked ? mask : Mat();
                    auto check = [&](auto run, auto expected) {
                        parent.setTo(Scalar::all(2));
                        cpu::reset_last_dispatch_tag();
                        run();
                        const bool ui = !masked && mode != cpu::DispatchMode::ScalarOnly &&
                                        cvh::test::fixed_width_opencv_ui_available();
                        EXPECT_EQ(cpu::last_dispatch_tag() == cpu::DispatchTag::OpenCVUI, ui);
                        for (int y = 0; y < 3; ++y)
                            for (int x = 0; x < 12; ++x)
                                for (int c = 0; c < channels; ++c)
                                {
                                    const int i = x - 1 + 7 * y + c;
                                    const bool update = x >= 1 && x <= 7 &&
                                        (!masked || mask.at<uchar>(y, x - 1));
                                    EXPECT_EQ(parent.at<float>(y, x, c),
                                              update ? expected(value(i), value(31 - i)) : 2.f);
                                }
                    };
                    check([&] { accumulate(a, out, m); },
                          [](float v, float) { return 2.f + v; });
                    check([&] { accumulateSquare(a, out, m); },
                          [](float v, float) { return 2.f + v * v; });
                    check([&] { accumulateProduct(a, b, out, m); },
                          [](float v, float w) { return 2.f + v * w; });
                    check([&] { accumulateWeighted(a, out, 0.25, m); },
                          [](float v, float) { return 1.5f + 0.25f * v; });
                }
        }
}

TEST(AccumulateTest, accumulate_weighted_handles_alpha_extremes)
{
    Mat src({2, 3}, CV_32FC1);
    for (int y = 0; y < 2; ++y)
    {
        for (int x = 0; x < 3; ++x)
        {
            src.at<float>(y, x) = static_cast<float>(10 + y * 3 + x);
        }
    }
    Mat dst({2, 3}, CV_32FC1);
    dst.setTo(Scalar::all(3.0));
    accumulateWeighted(src, dst, 0.0);
    EXPECT_FLOAT_EQ(dst.at<float>(1, 2), 3.0f);
    accumulateWeighted(src, dst, 1.0);
    EXPECT_FLOAT_EQ(dst.at<float>(1, 2), src.at<float>(1, 2));
    dst.setTo(Scalar::all(2.0));
    accumulateWeighted(src, dst, 0.25);
    EXPECT_FLOAT_EQ(
        dst.at<float>(0, 0),
        0.75f * 2.0f + 0.25f * src.at<float>(0, 0));
}
