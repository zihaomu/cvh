#include "test/support/dispatch_mode_guard.hpp"
#include "test/imgproc/support/filter_test_utils.hpp"

TEST(GaussianBlurTest, gaussian_blur_roi_and_inplace_match_reference)
{
    Mat parent({11, 14}, CV_8UC4);
    for (int y = 0; y < parent.size[0]; ++y)
    {
        for (int x = 0; x < parent.size[1]; ++x)
        {
            parent.at<uchar>(y, x, 0) = static_cast<uchar>((y * 7 + x * 37 + 5) % 256);
            parent.at<uchar>(y, x, 1) = static_cast<uchar>((y * 19 + x * 13 + 17) % 256);
            parent.at<uchar>(y, x, 2) = static_cast<uchar>((y * 29 + x * 3 + 23) % 256);
            parent.at<uchar>(y, x, 3) = static_cast<uchar>((y * 11 + x * 41 + 31) % 256);
        }
    }

    Mat roi = parent(Range(2, 10), Range(1, 13));
    ASSERT_FALSE(roi.isContinuous());

    const Size roi_ksize(7, 5);
    const Mat roi_expected = gaussian_blur_reference_u8(parent, roi_ksize, 1.4, 1.2, BORDER_REFLECT)(Range(2, 10), Range(1, 13));
    Mat roi_actual;
    GaussianBlur(roi, roi_actual, roi_ksize, 1.4, 1.2, BORDER_REFLECT);
    EXPECT_LE(max_abs_diff_u8(roi_actual, roi_expected), 1);

    Mat in_place_src({13, 15}, CV_8UC1);
    for (int y = 0; y < in_place_src.size[0]; ++y)
    {
        for (int x = 0; x < in_place_src.size[1]; ++x)
        {
            in_place_src.at<uchar>(y, x) = static_cast<uchar>((y * 43 + x * 17 + 29) % 256);
        }
    }

    const Size in_place_ksize(5, 5);
    const Mat in_place_expected = gaussian_blur_reference_u8(in_place_src, in_place_ksize, 0.0, 0.0, BORDER_CONSTANT);
    Mat in_place_actual = in_place_src.clone();
    GaussianBlur(in_place_actual, in_place_actual, in_place_ksize, 0.0, 0.0, BORDER_CONSTANT);
    EXPECT_LE(max_abs_diff_u8(in_place_actual, in_place_expected), 1);
}

TEST(GaussianBlurTest, supports_cv32f_gaussian_roi_and_inplace)
{
    Mat base({10, 13}, CV_32FC3);
    for (int y = 0; y < base.size[0]; ++y)
    {
        for (int x = 0; x < base.size[1]; ++x)
        {
            for (int c = 0; c < 3; ++c)
            {
                base.at<float>(y, x, c) = static_cast<float>(y * 1.1 + x * 0.4 - c * 0.9);
            }
        }
    }
    Mat roi = base(Range(2, 9), Range(1, 12));
    ASSERT_FALSE(roi.isContinuous());

    Mat actual;
    GaussianBlur(roi, actual, Size(5, 7), 1.2, 1.6, BORDER_REPLICATE);
    const Mat expected = gaussian_blur_reference_f32(base, Size(5, 7), 1.2, 1.6, BORDER_REPLICATE)(Range(2, 9), Range(1, 12));
    EXPECT_LE(max_abs_diff_f32(actual, expected), 2e-4f);

    Mat in_place = roi.clone();
    const Mat in_place_ref = gaussian_blur_reference_f32(in_place, Size(3, 3), 0.0, 0.0, BORDER_CONSTANT);
    GaussianBlur(in_place, in_place, Size(3, 3), 0.0, 0.0, BORDER_CONSTANT);
    EXPECT_LE(max_abs_diff_f32(in_place, in_place_ref), 2e-4f);
}

TEST(GaussianBlurTest, fixed5_f32_vertical_pass_matches_scalar_on_strided_tails)
{
    const cvh::test::DispatchModeGuard guard;
    for (int channels : {1, 3, 4})
        for (int width : {7, 8, 9, 13, 641})
        {
            SCOPED_TRACE(channels);
            SCOPED_TRACE(width);
            Mat storage({13, width + 3}, CV_MAKETYPE(CV_32F, channels));
            // Small integers keep every weighted sum exact in float.
            auto* pixels = reinterpret_cast<float*>(storage.data);
            for (size_t i = 0; i < storage.total() * channels; ++i)
                pixels[i] = static_cast<float>(static_cast<int>((i * 73) % 257) - 128);
            Mat src = storage(Range(1, 12), Range(1, width + 1));
            ASSERT_FALSE(src.isContinuous());
            const int border = BORDER_REPLICATE | BORDER_ISOLATED;
            Mat expected;
            cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
            GaussianBlur(src, expected, Size(5, 5), 0, 0, border);
            EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::Scalar);

            for (auto mode : {cpu::DispatchMode::Auto, cpu::DispatchMode::OpenCVUIOnly})
            {
                cpu::set_dispatch_mode(mode);
                Mat output(storage.shape(), storage.type());
                Mat dst = output(Range(1, 12), Range(1, width + 1));
                const auto* start = dst.data;
                GaussianBlur(src, dst, Size(5, 5), 0, 0, border);
                ASSERT_EQ(dst.data, start);
                ASSERT_EQ(dst.step(0), output.step(0));
                EXPECT_EQ(cpu::last_dispatch_tag(), cvh::test::expected_fixed_width_dispatch_tag());
                for (int row = 0; row < src.size[0]; ++row)
                    EXPECT_EQ(std::memcmp(dst.data + row * dst.step(0),
                                          expected.data + row * expected.step(0),
                                          width * channels * sizeof(float)), 0);
            }
        }
}

TEST(GaussianBlurTest, fixed5_simd_matches_scalar_at_ring_boundaries_and_tails)
{
    for (int channels : {1, 3, 4})
        for (int cols : {5, 12, 15, 16, 17, 32, 33, 35, 36, 65, 639, 640, 641})
        {
            Mat storage({11, cols + 5}, CV_MAKETYPE(CV_8U, channels));
            for (std::size_t x = 0; x < storage.total() * channels; ++x)
                storage.data[x] = x % 5 ? 255 : static_cast<uchar>(x * 31);
            const Mat src = storage(Range(1, 10), Range(1, cols + 1));
            // Non-isolated ROIs extend by one pixel on the left and by
            // the full two-pixel radius on the right before dispatch.
            for (bool isolated : {false, true})
            {
                const int view_cols = isolated ? cols : cols + 3;
                for (int border : {BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT_101})
                {
                    const int flags = isolated ? border | BORDER_ISOLATED : border;
                    Mat scalar;
                    {
                        cvh::test::DispatchModeGuard guard(cpu::DispatchMode::ScalarOnly);
                        GaussianBlur(src, scalar, Size(5, 5), 0, 0, flags);
                    }
                    for (auto mode : {cpu::DispatchMode::Auto, cpu::DispatchMode::OpenCVUIOnly,
                                      cpu::DispatchMode::Avx2Only})
                    {
                        cvh::test::DispatchModeGuard guard(mode);
                        Mat actual;
                        GaussianBlur(src, actual, Size(5, 5), 0, 0, flags);
                        const bool expect_avx2 = mode != cpu::DispatchMode::OpenCVUIOnly &&
                            (view_cols - 4) * channels >= 32 && cpu::avx2_fma_runtime_available();
                        EXPECT_EQ(cpu::last_dispatch_tag() == cpu::DispatchTag::AVX2, expect_avx2)
                            << "channels=" << channels << " cols=" << cols << " flags=" << flags;
                        if (mode == cpu::DispatchMode::OpenCVUIOnly && channels == 1 &&
                            isolated && (cols == 12 || cols == 15))
                            EXPECT_EQ(cpu::last_dispatch_tag(), cvh::test::expected_fixed_width_dispatch_tag());
                        for (int y = 0; y < 9; ++y)
                            EXPECT_EQ(std::memcmp(scalar.data + y * scalar.step(0),
                                                  actual.data + y * actual.step(0), cols * channels), 0);
                    }
                }
            }
        }
    Mat input({9, 67}, CV_8UC1), output;
    input.setTo(Scalar::all(7));
    GaussianBlur(input, output, Size(5, 5), 0.);
    GaussianBlur(input, output, Size(3, 3), 0.);
    EXPECT_STREQ(cpu::last_kernel_route(), "unknown");
}
