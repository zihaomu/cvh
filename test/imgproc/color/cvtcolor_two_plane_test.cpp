#include "test/imgproc/support/pyramid_color_test_utils.hpp"
#include "test/support/dispatch_mode_guard.hpp"

TEST(CvtColorTwoPlaneTest, two_plane_matches_existing_packed_nv12_and_nv21)
{
    constexpr int rows = 6;
    constexpr int cols = 8;
    Mat y_parent({rows + 2, cols + 3}, CV_8UC1);
    Mat uv_parent({rows / 2 + 2, cols / 2 + 3}, CV_8UC2);
    Mat y = y_parent(Range(1, rows + 1), Range(1, cols + 1));
    Mat uv = uv_parent(
        Range(1, rows / 2 + 1), Range(1, cols / 2 + 1));
    for (int row = 0; row < rows; ++row)
    {
        for (int col = 0; col < cols; ++col)
        {
            y.at<uchar>(row, col) =
                static_cast<uchar>(16 + (row * 23 + col * 17) % 220);
        }
    }
    for (int row = 0; row < rows / 2; ++row)
    {
        for (int col = 0; col < cols / 2; ++col)
        {
            uv.at<uchar>(row, col, 0) =
                static_cast<uchar>(70 + row * 7 + col);
            uv.at<uchar>(row, col, 1) =
                static_cast<uchar>(150 + row + col * 3);
        }
    }

    for (const int code :
         {COLOR_YUV2BGR_NV12,
          COLOR_YUV2RGB_NV12,
          COLOR_YUV2BGR_NV21,
          COLOR_YUV2RGB_NV21})
    {
        Mat packed({rows + rows / 2, cols}, CV_8UC1);
        for (int row = 0; row < rows; ++row)
        {
            std::memcpy(
                packed.data + static_cast<size_t>(row) * packed.step(0),
                y.data + static_cast<size_t>(row) * y.step(0),
                cols);
        }
        for (int row = 0; row < rows / 2; ++row)
        {
            std::memcpy(
                packed.data +
                    static_cast<size_t>(rows + row) * packed.step(0),
                uv.data + static_cast<size_t>(row) * uv.step(0),
                cols);
        }
        Mat expected;
        Mat actual;
        cvtColor(packed, expected, code);
        cvtColorTwoPlane(y, uv, actual, code);
        EXPECT_EQ(
            std::memcmp(
                expected.data,
                actual.data,
                actual.total() * actual.elemSize()),
            0);
    }
}

TEST(CvtColorTwoPlaneTest, independent_steps_dispatch_and_alias_match_scalar)
{
    const int rows = 18;
    for (int cols : {2, 14, 16, 18, 30, 32, 34, 48, 50, 64, 66, 640, 642})
    {
        Mat luma({rows + 1, cols + 7}, CV_8UC1);
        Mat chroma({rows / 2 + 2, cols / 2 + 9}, CV_8UC2);
        Mat y = luma(Range(1, rows + 1), Range(1, cols + 1));
        Mat uv = chroma(Range(1, rows / 2 + 1), Range(1, cols / 2 + 1));
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                y.at<uchar>(i, j) = static_cast<uchar>(i * 43 + j * 17);
        for (int i = 0; i < rows / 2; ++i)
            for (int j = 0; j < cols / 2; ++j)
            {
                uv.at<uchar>(i, j, 0) = static_cast<uchar>(i * 83 + j * 67);
                uv.at<uchar>(i, j, 1) = static_cast<uchar>(255 - i * 11 - j * 13);
            }
        for (int code : {COLOR_YUV2BGR_NV12, COLOR_YUV2RGB_NV12,
                         COLOR_YUV2BGR_NV21, COLOR_YUV2RGB_NV21})
        {
            Mat expected;
            {
                cvh::test::DispatchModeGuard guard(cpu::DispatchMode::ScalarOnly);
                cvtColorTwoPlane(y, uv, expected, code);
                ASSERT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::Scalar);
            }
            for (auto mode : {cpu::DispatchMode::Auto, cpu::DispatchMode::NeonOnly,
                              cpu::DispatchMode::OpenCVUIOnly, cpu::DispatchMode::Avx2Only})
            {
                cvh::test::DispatchModeGuard guard(mode);
                Mat actual;
                cvtColorTwoPlane(y, uv, actual, code);
                auto tag = cpu::DispatchTag::Scalar;
                if (cols >= 16 && cpu::neon_runtime_available() &&
                    (mode == cpu::DispatchMode::Auto || mode == cpu::DispatchMode::NeonOnly))
                    tag = cpu::DispatchTag::NEON;
                else if (cols >= 16 && cpu::avx2_fma_runtime_available() &&
                         (mode == cpu::DispatchMode::Auto || mode == cpu::DispatchMode::Avx2Only))
                    tag = cpu::DispatchTag::AVX2;
                else if (detail::yuv_ui::enabled(cols))
                    tag = cpu::DispatchTag::OpenCVUI;
                EXPECT_EQ(cpu::last_dispatch_tag(), tag);
                if (tag == cpu::DispatchTag::AVX2)
                    EXPECT_NE(std::strstr(cpu::last_kernel_route(), "pack=even_odd"), nullptr);
                ASSERT_EQ(std::memcmp(expected.data, actual.data, expected.total() * 3), 0);
            }
            Mat alias_y = y.clone();
            cvtColorTwoPlane(alias_y, uv, alias_y, code);
            ASSERT_EQ(std::memcmp(expected.data, alias_y.data, expected.total() * 3), 0);
            Mat alias_uv = uv.clone();
            cvtColorTwoPlane(y, alias_uv, alias_uv, code);
            ASSERT_EQ(std::memcmp(expected.data, alias_uv.data, expected.total() * 3), 0);
        }
    }
}
