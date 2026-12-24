#include "test/imgproc/support/pyramid_color_test_utils.hpp"
#include "test/support/dispatch_mode_guard.hpp"

TEST(BlendLinearTest, blend_linear_handles_zero_and_non_normalized_weights)
{
    Mat first({2, 3}, CV_8UC3);
    Mat second({2, 3}, CV_8UC3);
    first.setTo(Scalar(20, 40, 60));
    second.setTo(Scalar(100, 120, 140));
    Mat weight1({2, 3}, CV_32FC1);
    Mat weight2({2, 3}, CV_32FC1);
    weight1.setTo(Scalar::all(0.0));
    weight2.setTo(Scalar::all(0.0));
    Mat result;
    blendLinear(first, second, weight1, weight2, result);
    EXPECT_EQ(result.at<uchar>(0, 0, 0), 0);

    weight1.setTo(Scalar::all(2.0));
    weight2.setTo(Scalar::all(1.0));
    blendLinear(first, second, weight1, weight2, result);
    EXPECT_NEAR(result.at<uchar>(1, 2, 0), 47, 1);

    weight1.setTo(Scalar::all(0.25));
    weight2.setTo(Scalar::all(0.75));
    blendLinear(first, second, weight1, weight2, first);
    EXPECT_NEAR(first.at<uchar>(0, 0, 2), 120, 1);
}

TEST(BlendLinearTest, packed_u8_roi_and_tail_match_scalar)
{
    const cvh::test::DispatchModeGuard guard;
    for (int width : {15, 16, 17, 47, 257})
    {
        auto roi = [width](int type) {
            Mat parent({7, width + 5}, type);
            return parent(Range(1, 6), Range(1, width + 1));
        };
        Mat a = roi(CV_8UC3), b = roi(CV_8UC3);
        Mat u = roi(CV_32FC1), v = roi(CV_32FC1);
        for (int y = 0; y < 5; ++y)
            for (int x = 0; x < width; ++x)
            {
                u.at<float>(y, x) = ((x + y) % 11) * 0.07f;
                v.at<float>(y, x) = ((2 * x + y) % 13) * 0.19f;
                for (int c = 0; c < 3; ++c)
                {
                    a.at<uchar>(y, x, c) = static_cast<uchar>(x * 37 + y + c);
                    b.at<uchar>(y, x, c) = static_cast<uchar>(x * 11 - y - c);
                }
            }
        cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
        Mat reference;
        blendLinear(a, b, u, v, reference);
        EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::Scalar);
        for (auto mode : {cpu::DispatchMode::OpenCVUIOnly, cpu::DispatchMode::Auto})
        {
            cpu::set_dispatch_mode(mode);
            Mat dst = roi(CV_8UC3);
            a.copyTo(dst);
            if (mode == cpu::DispatchMode::Auto)
                blendLinear(dst, b, u, v, dst);
            else
                blendLinear(a, b, u, v, dst);
            EXPECT_EQ(cpu::last_dispatch_tag(), width < 16 ? cpu::DispatchTag::Scalar
                                                          : cvh::test::expected_fixed_width_dispatch_tag());
            for (int y = 0; y < 5; ++y)
                EXPECT_EQ(std::memcmp(dst.data + y * dst.step(0),
                                      reference.data + y * reference.step(0), width * 3), 0);
        }
        u.setTo(Scalar::all(-0.25));
        v.setTo(Scalar::all(0.75));
        cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
        blendLinear(a, b, u, v, reference);
        cpu::set_dispatch_mode(cpu::DispatchMode::Auto);
        blendLinear(a, b, u, v, a);
        EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::Scalar);
        for (int y = 0; y < 5; ++y)
            EXPECT_EQ(std::memcmp(a.data + y * a.step(0),
                                  reference.data + y * reference.step(0), width * 3), 0);
    }
}
