#ifndef CVH_CORE_DETAIL_GEMM_REDUCTION_HPP
#define CVH_CORE_DETAIL_GEMM_REDUCTION_HPP

namespace cvh {
namespace detail {

// Long x86 FP32 dot products can lose low bits to cancellation relative to
// OpenCV's widened accumulator. Keep the FP32 contract and combine bounded
// partial sums in the output tile, with no temporary matrix or extra packing.
inline constexpr int gemm_nn_panel_end(int k, int begin)
{
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    if (k > 256 && k - begin > 64)
        return begin + 64;
#else
    (void)begin;
#endif
    return k;
}

}  // namespace detail
}  // namespace cvh

#endif  // CVH_CORE_DETAIL_GEMM_REDUCTION_HPP
