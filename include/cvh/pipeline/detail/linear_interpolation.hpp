#ifndef CVH_PIPELINE_DETAIL_LINEAR_INTERPOLATION_HPP
#define CVH_PIPELINE_DETAIL_LINEAR_INTERPOLATION_HPP

#include <cmath>

namespace cvh {
namespace detail {

// Pipeline model-input resize operands are derived from U8 samples. AArch64
// NEON uses FMLA, so make its scalar/tail oracle independent of contraction
// settings while preserving the existing expression on other architectures.
inline float linearInterpolateU8DerivedF32(float first,
                                           float second,
                                           float weight)
{
#if defined(__aarch64__) || defined(_M_ARM64)
    return std::fma(second - first, weight, first);
#else
    return first + (second - first) * weight;
#endif
}

}  // namespace detail
}  // namespace cvh

#endif  // CVH_PIPELINE_DETAIL_LINEAR_INTERPOLATION_HPP
