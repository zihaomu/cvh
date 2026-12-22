#include "test/imgproc/support/geometric_sampling_test_utils.hpp"
#include "test/support/dispatch_mode_guard.hpp"

TEST(WarpPerspectiveTest, warp_perspective_identity_inverse_and_alias)
{
    Mat source({7, 9}, CV_8UC1);
    fill_u8(source);
    const Mat identity = identity_perspective(CV_64F);
    Mat output;
    warpPerspective(
        source,
        output,
        identity,
        Size(9, 7),
        INTER_NEAREST);
    EXPECT_EQ(max_u8_difference(source, output), 0);

    Mat inverse_map = identity.clone();
    inverse_map.at<double>(0, 2) = -1.0;
    Mat from_inverse;
    warpPerspective(
        source,
        from_inverse,
        inverse_map,
        Size(9, 7),
        INTER_NEAREST | WARP_INVERSE_MAP,
        BORDER_REPLICATE);
    Mat forward = identity.clone();
    forward.at<double>(0, 2) = 1.0;
    Mat from_forward;
    warpPerspective(
        source,
        from_forward,
        forward,
        Size(9, 7),
        INTER_NEAREST,
        BORDER_REPLICATE);
    EXPECT_EQ(max_u8_difference(from_inverse, from_forward), 0);

    warpPerspective(
        source,
        source,
        identity,
        Size(9, 7),
        INTER_LINEAR,
        BORDER_REFLECT);
    EXPECT_EQ(max_u8_difference(source, output), 0);
}

TEST(WarpPerspectiveTest, warp_perspective_handles_true_projective_map)
{
    Mat source({8, 10}, CV_32FC3);
    for (int row = 0; row < source.size[0]; ++row)
    {
        for (int col = 0; col < source.size[1]; ++col)
        {
            for (int channel = 0; channel < 3; ++channel)
            {
                source.at<float>(row, col, channel) =
                    static_cast<float>(row * 10 + col + channel);
            }
        }
    }
    Mat inverse = identity_perspective(CV_32F);
    inverse.at<float>(0, 1) = 0.1f;
    inverse.at<float>(0, 2) = 0.25f;
    inverse.at<float>(1, 0) = -0.05f;
    inverse.at<float>(1, 2) = 0.5f;
    inverse.at<float>(2, 0) = 0.002f;
    inverse.at<float>(2, 1) = -0.003f;
    Mat output;
    warpPerspective(
        source,
        output,
        inverse,
        Size(7, 5),
        INTER_LINEAR | WARP_INVERSE_MAP,
        BORDER_REFLECT_101);
    EXPECT_EQ(output.type(), CV_32FC3);
    EXPECT_EQ(output.shape(), MatShape({5, 7}));
    EXPECT_TRUE(std::isfinite(output.at<float>(4, 6, 2)));
}

TEST(WarpPerspectiveTest, rejects_singular_transform)
{
    Mat source({4, 5}, CV_8UC1);
    Mat singular({3, 3}, CV_64FC1);
    singular.setTo(Scalar::all(0.0));
    Mat output;

    EXPECT_THROW(
        warpPerspective(
            source,
            output,
            singular,
            Size(5, 4)),
        Exception);
}

TEST(WarpPerspectiveTest, c3_blocks_match_reference_coordinates_in_padded_roi)
{
    Mat parent({21, 147}, CV_8UC3);
    fill_u8(parent);
    const Mat input = parent(Range(1, 20), Range(3, 138));
    Mat transform = identity_perspective(CV_64F);
    transform.at<double>(0, 2) = -1.015625;
    transform.at<double>(1, 2) = -0.984375;
    // The second map has an exact zero denominator at column 64.
    for (const double slope : {0.0009765625, -0.015625})
    {
        transform.at<double>(2, 0) = slope;
        for (const int border : {BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT_101})
        {
            Mat actual;
            const Scalar fill(17, 42, 99);
            warpPerspective(input, actual, transform, Size(131, 18),
                            INTER_LINEAR | WARP_INVERSE_MAP, border, fill);
            for (int y = 0; y < 18; ++y)
                for (int x = 0; x < 131; ++x)
                {
                    const double denom = 1.0 + slope * x;
                    const double inv = denom == 0 ? 0.0 : 1.0 / denom;
                    int ix, iy, fx, fy;
                    cvh::detail::geometric_fixed_linear_coordinate((x - 1.015625) * inv, ix, fx);
                    cvh::detail::geometric_fixed_linear_coordinate((y - 0.984375) * inv, iy, fy);
                    uchar pixel[3];
                    cvh::detail::geometric_write_linear_u8_fixed(
                        input, pixel, ix, iy, fx, fy, border, fill);
                    for (int c = 0; c < 3; ++c)
                        ASSERT_EQ(actual.at<uchar>(y, x, c), pixel[c]);
                }
        }
    }
}

TEST(WarpPerspectiveTest, c3_projective_dispatch_preserves_all_weights_and_large_coordinates)
{
    Mat storage({39, 43}, CV_8UC3);
    fill_u8(storage);
    const Mat src = storage(Range(1, 38), Range(1, 41));
    for (int y = 0; y < INTER_TAB_SIZE; ++y)
        for (int x = 0; x < INTER_TAB_SIZE; ++x)
        {
            const auto& w = cvh::detail::perspective_weights[y * INTER_TAB_SIZE + x];
            ASSERT_EQ(w.w00, (32 - x) * (32 - y));
            ASSERT_EQ(w.w01, x * (32 - y));
            ASSERT_EQ(w.w10, (32 - x) * y);
            ASSERT_EQ(w.w11, x * y);
        }
    // An out-of-range tap must never wrap back to the first column.
    Mat solid({3, 4}, CV_8UC3);
    solid.setTo(Scalar::all(99));
    for (double offset : {4294967296., -4294967296., 2147483647.})
    for (auto mode : {cpu::DispatchMode::ScalarOnly, cpu::DispatchMode::Auto,
                      cpu::DispatchMode::OpenCVUIOnly, cpu::DispatchMode::Avx2Only,
                      cpu::DispatchMode::NeonOnly})
    {
        cvh::test::DispatchModeGuard guard(mode);
        Mat transform = identity_perspective(CV_64F), dst;
        transform.at<double>(0, 2) = offset;
        transform.at<double>(2, 0) = 0.001;
        warpPerspective(solid, dst, transform, Size(9, 3),
                        INTER_LINEAR | WARP_INVERSE_MAP, BORDER_CONSTANT, Scalar::all(7));
        for (size_t i = 0; i < dst.total() * dst.elemSize(); ++i)
            ASSERT_EQ(dst.data[i], 7) << offset << " byte " << i;
    }

    for (double offset : {-1.015625, 0.984375, 68000000.0, -68000000.0})
    {
        Mat transform = identity_perspective(CV_64F);
        transform.at<double>(0, 2) = offset;
        transform.at<double>(2, 0) = -0.0625;
        for (auto mode : {cpu::DispatchMode::ScalarOnly, cpu::DispatchMode::Auto,
                          cpu::DispatchMode::OpenCVUIOnly, cpu::DispatchMode::Avx2Only,
                          cpu::DispatchMode::NeonOnly})
        {
            cvh::test::DispatchModeGuard guard(mode);
            Mat actual;
            warpPerspective(src, actual, transform, Size(67, 13),
                            INTER_LINEAR | WARP_INVERSE_MAP, BORDER_CONSTANT);
            auto tag = cpu::DispatchTag::Scalar;
#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SSE2
            if (mode == cpu::DispatchMode::Auto || mode == cpu::DispatchMode::OpenCVUIOnly)
                tag = cpu::DispatchTag::OpenCVUI;
#endif
            if ((mode == cpu::DispatchMode::Auto || mode == cpu::DispatchMode::Avx2Only) &&
                cpu::avx2_fma_runtime_available())
                tag = cpu::DispatchTag::AVX2;
            if ((mode == cpu::DispatchMode::Auto || mode == cpu::DispatchMode::NeonOnly) &&
                cpu::neon_runtime_available())
                tag = cpu::DispatchTag::NEON;
            EXPECT_EQ(cpu::last_dispatch_tag(), tag);
            for (int y = 0; y < 13; ++y)
                for (int x = 0; x < 67; ++x)
                {
                    const double inv = x == 16 ? 0.0 : 1.0 / (1.0 - x * 0.0625);
                    int ix, iy, fx, fy;
                    cvh::detail::perspective_fixed_coordinate((x + offset) * inv, ix, fx);
                    cvh::detail::perspective_fixed_coordinate(y * inv, iy, fy);
                    uchar pixel[3];
                    cvh::detail::geometric_write_linear_u8_fixed(
                        src, pixel, ix, iy, fx, fy, BORDER_CONSTANT, Scalar());
                    for (int c = 0; c < 3; ++c)
                        ASSERT_EQ(actual.at<uchar>(y, x, c), pixel[c]);
                }
        }
    }
}

TEST(WarpPerspectiveTest, projective_batches_preserve_roi_edges_and_rounding)
{
    Mat storage({38, 105}, CV_8UC3);
    fill_u8(storage);
    const Mat src = storage(Range(1, 37), Range(3, 105));
    Mat matrix = identity_perspective(CV_64F);
    matrix.at<double>(1, 0) = -0.013;
    matrix.at<double>(0, 2) = 0.984375;
    matrix.at<double>(2, 1) = 0.00025;
    for (int width : {3, 4, 99, 100, 101, 102, 103})
    {
        Mat scalar, actual;
        {
            cvh::test::DispatchModeGuard guard(cpu::DispatchMode::ScalarOnly);
            warpPerspective(src, scalar, matrix, Size(width, 37),
                            INTER_LINEAR | WARP_INVERSE_MAP, BORDER_REPLICATE);
        }
        for (auto mode : {cpu::DispatchMode::Avx2Only, cpu::DispatchMode::NeonOnly})
        {
            cvh::test::DispatchModeGuard guard(mode);
            warpPerspective(src, actual, matrix, Size(width, 37),
                            INTER_LINEAR | WARP_INVERSE_MAP, BORDER_REPLICATE);
            for (int y = 0; y < 37; ++y)
                ASSERT_EQ(std::memcmp(scalar.data + y * scalar.step(0), actual.data + y * actual.step(0),
                                      static_cast<size_t>(width) * 3), 0);
        }
    }
}

TEST(WarpPerspectiveTest, neon_requires_two_safe_eight_byte_reads)
{
    cvh::test::DispatchModeGuard guard(cpu::DispatchMode::NeonOnly);
    Mat matrix = identity_perspective(CV_64F);
    matrix.at<double>(2, 1) = 0.00025;
    for (int width : {2, 3, 4})
    {
        Mat src({2, width}, CV_8UC3);
        fill_u8(src);
        for (int x : {0, width - 2, width - 1, width + 1})
        {
            matrix.at<double>(0, 2) = x;
            Mat actual;
            warpPerspective(src, actual, matrix, Size(1, 1),
                            INTER_LINEAR | WARP_INVERSE_MAP, BORDER_REPLICATE);
            const bool neon = cpu::neon_runtime_available() && x + 2 < width;
            EXPECT_EQ(cpu::last_dispatch_tag(), neon ? cpu::DispatchTag::NEON : cpu::DispatchTag::Scalar);
            EXPECT_EQ(0, std::memcmp(src.data + 3 * std::min(x, width - 1), actual.data, 3));
        }
    }
}
