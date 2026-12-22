#ifndef CVH_CORE_DETAIL_GEMM_SME_HPP
#define CVH_CORE_DETAIL_GEMM_SME_HPP

#include "cvh/core/detail/isa_intrinsics.hpp"

#if CVH_DETAIL_HAVE_NEON_KERNEL && defined(__apple_build_version__) && \
    defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) && __clang_major__ >= 21
#if __has_include(<arm_sme.h>)
#define CVH_DETAIL_HAVE_GEMM_SME 1
#endif
#endif

#ifndef CVH_DETAIL_HAVE_GEMM_SME
#define CVH_DETAIL_HAVE_GEMM_SME 0
#endif

#if CVH_DETAIL_HAVE_GEMM_SME
#include <arm_sme.h>
#include <cstddef>

namespace cvh {
namespace detail {
namespace gemm_isa {

// A streaming vector holds one 16-column B panel. Pack 32 rows of A
// along K in ZA, then accumulate four 16x16 outer products in K order.
__arm_locally_streaming __arm_new("za") __attribute__((target("sme"), noinline))
inline bool run_sme_packed(const float* a, const float* b, float* c, float* panel,
                           int m, int n, int k)
{
    if (svcntw() != 16)
        return false;
    const auto all = svptrue_b32();
    const std::size_t stride = static_cast<std::size_t>(k);
    for (int row = 0; row < m; row += 32)
    {
        const float* block = a + row * stride;
        for (int p = 0; p < k; p += 16)
        {
            for (unsigned i = 0; i < 16; ++i)
            {
                svld1_ver_za32(0, i, all, block + i * stride + p);
                svld1_ver_za32(1, i, all, block + (i + 16) * stride + p);
            }
            for (unsigned i = 0; i < 16; ++i)
            {
                float* pair = panel + (static_cast<std::size_t>(p) + i) * 32;
                svst1_hor_za32(0, i, all, pair);
                svst1_hor_za32(1, i, all, pair + 16);
            }
        }
        for (int col = 0; col < n; col += 32)
        {
            const float* lhs = panel;
            const float* rhs = b + col * stride;
            const float* right = rhs + 16 * stride;
            svzero_za();
            for (int p = 0; p < k; ++p)
            {
                const auto a0 = svld1_f32(all, lhs);
                const auto a1 = svld1_f32(all, lhs + 16);
                const auto b0 = svld1_f32(all, rhs);
                const auto b1 = svld1_f32(all, right);
                svmopa_za32_f32_m(0, all, all, a0, b0);
                svmopa_za32_f32_m(1, all, all, a0, b1);
                svmopa_za32_f32_m(2, all, all, a1, b0);
                svmopa_za32_f32_m(3, all, all, a1, b1);
                lhs += 32;
                rhs += 16;
                right += 16;
            }
            for (unsigned i = 0; i < 16; ++i)
            {
                float* out = c + (static_cast<std::size_t>(row) + i) * n + col;
                float* lower = out + static_cast<std::size_t>(16) * n;
                svst1_hor_za32(0, i, all, out);
                svst1_hor_za32(1, i, all, out + 16);
                svst1_hor_za32(2, i, all, lower);
                svst1_hor_za32(3, i, all, lower + 16);
            }
        }
    }
    return true;
}

}  // namespace gemm_isa
}  // namespace detail
}  // namespace cvh
#endif

#endif  // CVH_CORE_DETAIL_GEMM_SME_HPP
