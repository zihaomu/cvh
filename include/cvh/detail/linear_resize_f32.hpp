#ifndef CVH_DETAIL_LINEAR_RESIZE_F32_HPP
#define CVH_DETAIL_LINEAR_RESIZE_F32_HPP

#include <cmath>

namespace cvh {
namespace detail {

struct LinearF32Tap
{
    int first, second;
    float weight;
};

// Shared by immediate Resize and prepared F32 image stages. Compute in
// double, then round the coordinate to float before splitting the weight.
struct LinearF32Axis
{
    LinearF32Axis(int source, int destination, double scale = 0.)
        : extent(source),
          inverse(1.0 / (scale > 0 ? scale : static_cast<double>(destination) / source))
    {
    }

    LinearF32Tap operator()(int pos) const
    {
        const float coordinate = static_cast<float>((pos + 0.5) * inverse - 0.5);
        if (coordinate <= 0.f)
            return {0, 0, 0.f};
        if (static_cast<double>(coordinate) >= extent - 1)
            return {extent - 1, extent - 1, 0.f};
        const int first = static_cast<int>(coordinate);
        return {first, first + 1, coordinate - first};
    }

    int extent;
    double inverse;
};

inline float interpolateLinearF32(float first, float second, float weight)
{
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__FMA__)
    // Keep the same product rounded first in vectorized and scalar loops.
    return std::fma(second, weight, first * (1.f - weight));
#else
    return first * (1.f - weight) + second * weight;
#endif
}

} // namespace detail
} // namespace cvh

#endif
