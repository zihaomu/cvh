#ifndef CVH_DETAIL_INTERPOLATION_H
#define CVH_DETAIL_INTERPOLATION_H

namespace cvh {

enum InterpolationFlags
{
    INTER_NEAREST = 0,
    INTER_LINEAR = 1,
    INTER_MAX = 7,
    INTER_NEAREST_EXACT = 6,
    WARP_INVERSE_MAP = 16,
    WARP_RELATIVE_MAP = 32,
};

enum InterpolationMasks
{
    INTER_BITS = 5,
    INTER_BITS2 = INTER_BITS * 2,
    INTER_TAB_SIZE = 1 << INTER_BITS,
    INTER_TAB_SIZE2 = INTER_TAB_SIZE * INTER_TAB_SIZE,
};

} // namespace cvh

#endif // CVH_DETAIL_INTERPOLATION_H
