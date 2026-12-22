#include "test/core/support/transpose_internal_test_utils.hpp"

TEST(TransposeInternalTest, packed_c3_matches_byte_reference_with_unaligned_edges)
{
    using cpu::DispatchMode;
    for (size_t lane : {1u, 4u})
        for (int rows : {7, 8, 13, 31, 32, 33, 65})
            for (int cols : {7, 8, 9, 15, 16, 29, 64, 71})
            {
                const size_t size = rows * cols * 3 * lane;
                std::vector<uchar> source(size + 1), expected(size + 4, 0xa5);
                fill_with_byte_pattern(source);
                transpose2d_reference_bytes(source.data() + 1, expected.data() + 3,
                                            rows, cols, 3 * lane);
                for (auto mode : {DispatchMode::Auto, DispatchMode::ScalarOnly, DispatchMode::Avx2Only,
                                  DispatchMode::OpenCVUIOnly, DispatchMode::NeonOnly})
                {
                    SCOPED_TRACE(::testing::Message() << rows << " x " << cols << " lane " << lane);
                    DispatchModeGuard guard(mode);
                    std::vector<uchar> actual(size + 4, 0xa5);
                    cpu::reset_last_dispatch_tag();
                    cpu::transpose2d_kernel_blocked(source.data() + 1, actual.data() + 3,
                                                    rows, cols, lane, 3);
                    const bool avx = rows >= 8 && cols >= 8 && cpu::avx2_fma_runtime_available() &&
                        (mode == DispatchMode::Auto || mode == DispatchMode::Avx2Only);
                    const bool neon = rows >= 8 && cols >= 8 && cpu::neon_runtime_available() &&
                        (mode == DispatchMode::Auto || mode == DispatchMode::NeonOnly);
                    EXPECT_EQ(cpu::last_dispatch_tag(), avx ? cpu::DispatchTag::AVX2 :
                                                       neon ? cpu::DispatchTag::NEON : cpu::DispatchTag::Scalar);
                    ASSERT_EQ(actual, expected);
                }
            }
}

TEST(TransposeInternalTest, transpose2d_kernel_blocked_matches_reference_for_elem_sizes_and_shapes_in_auto_mode)
{
    const int shapes[][2] = {
        {11, 29},
        {5, 7},
        {13, 29},
        {64, 65},
    };

    const size_t elem_sizes[] = {1, 2, 4, 8};

    for (const auto& shape : shapes)
    {
        for (const size_t elem_size : elem_sizes)
        {
            SCOPED_TRACE(::testing::Message()
                         << "rows=" << shape[0]
                         << ", cols=" << shape[1]
                         << ", elem_size=" << elem_size);
            expect_transpose_kernel_bytes_equal(shape[0], shape[1], elem_size, cpu::DispatchMode::Auto);
        }
    }
}

TEST(TransposeInternalTest, transpose2d_kernel_blocked_matches_reference_in_scalar_only_mode)
{
    const int shapes[][2] = {
        {11, 29},
        {5, 7},
        {13, 29},
        {64, 65},
    };

    const size_t elem_sizes[] = {1, 2, 4, 8};

    for (const auto& shape : shapes)
    {
        for (const size_t elem_size : elem_sizes)
        {
            SCOPED_TRACE(::testing::Message()
                         << "rows=" << shape[0]
                         << ", cols=" << shape[1]
                         << ", elem_size=" << elem_size);
            expect_transpose_kernel_bytes_equal(shape[0], shape[1], elem_size, cpu::DispatchMode::ScalarOnly);
        }
    }
}
