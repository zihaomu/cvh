#include "test/core/support/gemm_test_utils.hpp"
#include "test/support/dispatch_mode_guard.hpp"

#include "cvh/core/detail/cpu_features.hpp"
#include <cstring>

namespace {

#if CVH_DETAIL_HAVE_GEMM_SME
__attribute__((target("sme"), noinline)) bool has_16_streaming_lanes()
{
    return svcntsw() == 16;
}
#endif

cvh::cpu::DispatchMode available_isa_mode()
{
    if (cvh::cpu::neon_runtime_available())
    {
        return cvh::cpu::DispatchMode::NeonOnly;
    }
    return cvh::cpu::DispatchMode::Avx2Only;
}

cvh::cpu::DispatchTag available_isa_tag()
{
    if (cvh::cpu::neon_runtime_available())
    {
        return cvh::cpu::DispatchTag::NEON;
    }
    return cvh::cpu::DispatchTag::AVX2;
}

bool isa_available()
{
    return cvh::cpu::neon_runtime_available() ||
           cvh::cpu::avx2_fma_runtime_available();
}

}  // namespace

TEST(GemmIsaDispatchTest, forced_isa_nn_matches_scalar_with_tails)
{
    if (!isa_available())
    {
        GTEST_SKIP() << "No specialized GEMM ISA is available";
    }

    const cvh::test::DispatchModeGuard dispatch_mode_guard;
    Mat a({17, 65}, CV_32F);
    Mat b({65, 33}, CV_32F);
    fill_mat_deterministic(a, 0.7f, -0.2f);
    fill_mat_deterministic(b, 0.5f, 0.1f);

    cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
    const Mat reference = gemm(a, b);

    cpu::set_dispatch_mode(available_isa_mode());
    const Mat actual = gemm(a, b);

    expect_mat_close(actual, reference, 2e-3f, 2e-4f);
    EXPECT_EQ(cpu::last_dispatch_tag(), available_isa_tag());
}

TEST(GemmIsaDispatchTest, auto_selects_isa_for_dense_fp32)
{
    if (!isa_available())
    {
        GTEST_SKIP() << "No specialized GEMM ISA is available";
    }

    const cvh::test::DispatchModeGuard dispatch_mode_guard;
    Mat a({24, 65}, CV_32F);
    Mat b({65, 35}, CV_32F);
    fill_mat_deterministic(a, 0.6f, -0.2f);
    fill_mat_deterministic(b, 0.8f, 0.1f);

    cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
    const Mat reference = gemm(a, b);

    cpu::set_dispatch_mode(cpu::DispatchMode::Auto);
    const Mat actual = gemm(a, b);

    expect_mat_close(actual, reference, 2e-3f, 2e-4f);
    EXPECT_EQ(cpu::last_dispatch_tag(), available_isa_tag());
}

TEST(GemmIsaDispatchTest, auto_fp32_full_tiles_and_tails_preserve_packed_results)
{
    const cvh::test::DispatchModeGuard guard;
    using cpu::DispatchMode;
    using cpu::DispatchTag;
    const int shapes[][3] = {{32, 32, 32}, {64, 48, 96}, {65, 48, 96}, {64, 49, 96},
                             {64, 48, 97}, {128, 128, 128}, {512, 512, 512}};
    for (const auto& shape : shapes)
    {
        const int m = shape[0], k = shape[1], n = shape[2];
        SCOPED_TRACE(::testing::Message() << m << "x" << k << "x" << n);
        Mat a({m, k}, CV_32F), b({k, n}, CV_32F);
        fill_mat_deterministic(a, 0.6f, -0.2f);
        fill_mat_deterministic(b, 0.8f, 0.1f);
        const auto packed = gemm_pack_b(b);
        cpu::set_dispatch_mode(DispatchMode::ScalarOnly);
        const auto reference = gemm(a, b);
        EXPECT_EQ(cpu::last_dispatch_tag(), DispatchTag::Scalar);
        cpu::set_dispatch_mode(DispatchMode::Auto);
        const auto actual = gemm(a, b);
        const auto tag = cpu::last_dispatch_tag();
        const auto reused = gemm(a, packed);
        EXPECT_EQ(cpu::last_dispatch_tag(), tag);
        expect_mat_close(actual, reference, 2e-3f, 2e-4f);
        expect_mat_close(reused, reference, 2e-3f, 2e-4f);
        bool expect_sme = false;
#if CVH_DETAIL_HAVE_GEMM_SME
        expect_sme = __arm_has_sme() && has_16_streaming_lanes() &&
                     m % 32 == 0 && n % 32 == 0 && k % 16 == 0;
#endif
        EXPECT_EQ(tag == DispatchTag::SME, expect_sme);
        EXPECT_STREQ(cpu::last_kernel_route(), expect_sme
            ? "gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa" : cpu::dispatch_tag_name(tag));
        if (cpu::neon_runtime_available())
        {
            cpu::set_dispatch_mode(DispatchMode::NeonOnly);
            const auto neon = gemm(a, packed);
            EXPECT_STREQ(cpu::last_kernel_route(), "neon");
            ASSERT_EQ(cpu::last_dispatch_tag(), DispatchTag::NEON);
            EXPECT_EQ(std::memcmp(actual.data, neon.data, actual.total() * sizeof(float)), 0);
            EXPECT_EQ(std::memcmp(reused.data, neon.data, actual.total() * sizeof(float)), 0);
        }
    }
}

TEST(GemmIsaDispatchTest, forced_isa_nt_matches_scalar)
{
    if (!isa_available())
    {
        GTEST_SKIP() << "No specialized GEMM ISA is available";
    }

    const cvh::test::DispatchModeGuard dispatch_mode_guard;
    Mat a({19, 67}, CV_32F);
    Mat b_transposed({35, 67}, CV_32F);
    fill_mat_deterministic(a, 0.8f, -0.1f);
    fill_mat_deterministic(b_transposed, 0.6f, 0.2f);

    cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
    const Mat reference = gemm(a, b_transposed, false, true);

    cpu::set_dispatch_mode(available_isa_mode());
    const Mat actual = gemm(a, b_transposed, false, true);

    expect_mat_close(actual, reference, 2e-3f, 2e-4f);
    EXPECT_EQ(cpu::last_dispatch_tag(), available_isa_tag());
}

TEST(GemmIsaDispatchTest, packed_b_reuses_isa_panel)
{
    if (!cvh::cpu::neon_runtime_available())
    {
        GTEST_SKIP() << "Persistent ISA B panels are NEON-specific";
    }

    const cvh::test::DispatchModeGuard dispatch_mode_guard;
    Mat a({23, 61}, CV_32F);
    Mat b({61, 37}, CV_32F);
    fill_mat_deterministic(a, 0.9f, -0.3f);
    fill_mat_deterministic(b, 0.4f, 0.2f);

    cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
    const Mat reference = gemm(a, b);
    const GemmPackedB packed = gemm_pack_b(b);
    ASSERT_FALSE(packed.isa_packed_fp32.empty());

    cpu::set_dispatch_mode(cpu::DispatchMode::NeonOnly);
    const Mat actual = gemm(a, packed);

    expect_mat_close(actual, reference, 2e-3f, 2e-4f);
    EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::NEON);
}

TEST(GemmIsaDispatchTest, neon_packed_fp16_matches_scalar)
{
    if (!cvh::cpu::neon_runtime_available())
    {
        GTEST_SKIP() << "FP16 ISA packing is NEON-specific";
    }

    const cvh::test::DispatchModeGuard dispatch_mode_guard;
    Mat a({21, 63}, CV_32F);
    Mat b_fp32({63, 39}, CV_32F);
    fill_mat_deterministic(a, 0.7f, -0.1f);
    fill_mat_deterministic(b_fp32, 0.5f, 0.3f);
    Mat b_fp16;
    b_fp32.convertTo(b_fp16, CV_16F);

    cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
    const Mat reference = gemm(a, b_fp16);
    const GemmPackedB packed = gemm_pack_b(b_fp16);

    cpu::set_dispatch_mode(cpu::DispatchMode::NeonOnly);
    const Mat actual = gemm(a, packed);

    expect_mat_close(actual, reference, 3e-2f, 8e-3f);
    EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::NEON);
}

TEST(GemmIsaDispatchTest, scalar_ui_and_isa_modes_are_distinct)
{
    const cvh::test::DispatchModeGuard dispatch_mode_guard;
    Mat a({8, 33}, CV_32F);
    Mat b({33, 17}, CV_32F);
    fill_mat_deterministic(a, 0.8f, 0.1f);
    fill_mat_deterministic(b, 0.6f, -0.2f);

    cpu::set_dispatch_mode(cpu::DispatchMode::ScalarOnly);
    const Mat scalar = gemm(a, b);
    EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::Scalar);

    cpu::set_dispatch_mode(cpu::DispatchMode::OpenCVUIOnly);
    const Mat ui = gemm(a, b);
    expect_mat_close(ui, scalar, 1e-3f, 1e-4f);
#if CVH_DETAIL_HAVE_OPENCV_UI && (CV_SIMD || CV_SIMD_SCALABLE) && \
    (CV_NEON || CV_SSE2 || CV_AVX2 || CV_AVX512_SKX)
    EXPECT_EQ(cpu::last_dispatch_tag(), cpu::DispatchTag::OpenCVUI);
#endif
}

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
TEST(GemmIsaDispatchTest, long_nn_cancellation_matches_upstream_with_packed_and_tails)
{
    // Row 53 and column 109 of the upstream comparison's square_512 case.
    // Repeat their dot product across a full vector block and both tails.
    const cvh::test::DispatchModeGuard guard;
    auto next = [](std::uint32_t& state) {
        state = state * 1664525u + 1013904223u;
        return (static_cast<int>(state & 65535u) - 32768) / 4096.f;
    };
    constexpr int m = 7, n = 27;
    for (const int k : {512, 513})
    {
        Mat a({m, k}, CV_32F), b({k, n}, CV_32F);
        std::uint32_t left = 0xB101u, right = 0xB202u;
        for (int i = 0; i < 53 * 512; ++i)
            next(left);
        for (int i = 0; i < 109; ++i)
            next(right);
        double reference = 0;
        for (int i = 0; i < k; ++i)
        {
            const float x = i < 512 ? next(left) : 0.f;
            const float y = next(right);
            for (int j = 1; j < 512; ++j)
                next(right);
            reference += static_cast<double>(x) * y;
            for (int row = 0; row < m; ++row)
                reinterpret_cast<float*>(a.data)[row * k + i] = x;
            for (int col = 0; col < n; ++col)
                reinterpret_cast<float*>(b.data)[i * n + col] = y;
        }
        ASSERT_DOUBLE_EQ(reference, -0.466796875);
        const auto packed = gemm_pack_b(b);
        for (const auto mode : {cpu::DispatchMode::ScalarOnly, cpu::DispatchMode::OpenCVUIOnly,
                                cpu::DispatchMode::Avx2Only, cpu::DispatchMode::Auto})
        {
            SCOPED_TRACE(::testing::Message() << "k=" << k << " mode=" << static_cast<int>(mode));
            cpu::set_dispatch_mode(mode);
            for (const Mat& out : {gemm(a, b), gemm(a, packed)})
                for (int i = 0; i < m * n; ++i)
                    ASSERT_NEAR(reinterpret_cast<const float*>(out.data)[i], reference,
                                1e-3 + 1e-4 * std::abs(reference)) << "index=" << i;
        }
    }
}
#endif
