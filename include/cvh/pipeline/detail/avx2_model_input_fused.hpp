#ifndef CVH_PIPELINE_DETAIL_AVX2_MODEL_INPUT_FUSED_HPP
#define CVH_PIPELINE_DETAIL_AVX2_MODEL_INPUT_FUSED_HPP

#include "ir.hpp"
#include <cstring>
#include "../../core/detail/cpu_features.hpp"

#if CVH_DETAIL_HAVE_AVX2_KERNEL
namespace cvh {
namespace detail {

// Fetch packed RGB/BGR without ever reading past the logical end of a row.
// For its last pixel read one byte earlier, then discard that leading byte.
CVH_DETAIL_TARGET_AVX2 inline __m256i gatherPacked3Avx2(
    const unsigned char* row, __m256i indices, __m256i last)
{
    const __m256i edge = _mm256_cmpeq_epi32(indices, last);
    const __m256i offsets = _mm256_add_epi32(
        _mm256_add_epi32(indices, _mm256_slli_epi32(indices, 1)), edge);
    const __m256i words = _mm256_i32gather_epi32(
        reinterpret_cast<const int*>(row), offsets, 1);
    return _mm256_srlv_epi32(words, _mm256_and_si256(edge, _mm256_set1_epi32(8)));
}

CVH_DETAIL_TARGET_AVX2 inline __m256 interpolatePackedAvx2(
    __m256 first, __m256 second, __m256 weight)
{
    // Same expression and contraction policy as linearInterpolateU8DerivedF32.
    // Do not enable FMA locally when the scalar translation unit lacks it.
#if defined(__clang__) || defined(__GNUC__)
    return first + (second - first) * weight;
#else
    return _mm256_add_ps(first, _mm256_mul_ps(_mm256_sub_ps(second, first), weight));
#endif
}

CVH_DETAIL_TARGET_AVX2 inline __m256i roundPackedAvx2(__m256 value)
{
    // Bilinear samples are in [0, 255]. Adding 0.5 before truncation
    // would round the float immediately below a half up in some cases.
    const __m256i whole = _mm256_cvttps_epi32(value);
    const __m256 fraction = _mm256_sub_ps(value, _mm256_cvtepi32_ps(whole));
    return _mm256_sub_epi32(whole, _mm256_castps_si256(
        _mm256_cmp_ps(fraction, _mm256_set1_ps(0.5f), _CMP_GE_OQ)));
}

// Each 64-bit load contains two adjacent packed pixels. Interleave
// the halves so one shuffle per tap restores increasing output order.
inline long long loadLinearPair(const unsigned char* row, int x)
{
    long long pair;
    std::memcpy(&pair, row + 3 * x, sizeof(pair));
    return pair;
}

CVH_DETAIL_TARGET_AVX2 inline void linearPairTapsAvx2(
    const unsigned char* row, const int* ix, __m256i& left, __m256i& right)
{
    const auto a = _mm256_setr_epi64x(loadLinearPair(row, ix[0]), loadLinearPair(row, ix[1]),
                                      loadLinearPair(row, ix[4]), loadLinearPair(row, ix[5]));
    const auto b = _mm256_setr_epi64x(loadLinearPair(row, ix[2]), loadLinearPair(row, ix[3]),
                                      loadLinearPair(row, ix[6]), loadLinearPair(row, ix[7]));
    left = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a),
                                                 _mm256_castsi256_ps(b), 0x88));
    right = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(_mm256_srli_epi64(a, 24)),
                                                  _mm256_castsi256_ps(_mm256_srli_epi64(b, 24)), 0x88));
}

CVH_DETAIL_TARGET_AVX2 inline int linearPairsRowAvx2(
    const PipelinePlannedStage& g, const unsigned char* top, const unsigned char* bottom,
    float weight_y, bool swap, const PipelineNormalizeOperation& params, float* output, int y)
{
    const int cols = g.output.image.width;
    const std::size_t plane = static_cast<std::size_t>(cols) * g.output.image.height;
    const auto wy = _mm256_set1_ps(weight_y);
    const auto mask = _mm256_set1_epi32(255);
    int x = 0;
    // Leave a final batch to the scalar tail if either spare byte of
    // the last 64-bit load would cross the logical end of the row.
    for (; x <= cols - 8 && g.x0[x + 7] <= g.input.image.width - 3; x += 8)
    {
        __m256i a, b, c, d;
        linearPairTapsAvx2(top, g.x0.data() + x, a, b);
        linearPairTapsAvx2(bottom, g.x0.data() + x, c, d);
        const auto wx = _mm256_loadu_ps(g.wx.data() + x);
        for (int channel = 0; channel < 3; ++channel)
        {
            const auto upper = interpolatePackedAvx2(
                _mm256_cvtepi32_ps(_mm256_and_si256(a, mask)),
                _mm256_cvtepi32_ps(_mm256_and_si256(b, mask)), wx);
            const auto lower = interpolatePackedAvx2(
                _mm256_cvtepi32_ps(_mm256_and_si256(c, mask)),
                _mm256_cvtepi32_ps(_mm256_and_si256(d, mask)), wx);
            const auto sample = _mm256_cvtepi32_ps(roundPackedAvx2(
                interpolatePackedAvx2(upper, lower, wy)));
            const int dst = swap ? 2 - channel : channel;
            const int p = params.count == 1 ? 0 : dst;
            const auto value = _mm256_div_ps(_mm256_sub_ps(sample, _mm256_set1_ps(params.mean[p])),
                                             _mm256_set1_ps(params.stddev[p]));
            _mm256_storeu_ps(output + dst * plane + static_cast<std::size_t>(cols) * y + x, value);
            a = _mm256_srli_epi32(a, 8);
            b = _mm256_srli_epi32(b, 8);
            c = _mm256_srli_epi32(c, 8);
            d = _mm256_srli_epi32(d, 8);
        }
    }
    return x;
}

CVH_DETAIL_TARGET_AVX2 inline int nearestX2RowAvx2(
    const PipelinePlannedStage& g, const unsigned char* row, bool swap,
    const PipelineNormalizeOperation& params, float* output, int y)
{
    const int cols = g.output.image.width;
    const std::size_t plane = static_cast<std::size_t>(cols) * g.output.image.height;
    const auto mask = _mm256_set1_epi32(255);
    // Each 24-byte half contains four selected triples at 0, 6, 12 and 18.
    // Two overlapping loads per half stay inside the 48-byte input block.
    const auto first = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, -1, 6, 7, 8, -1, 12, 13, 14, -1, -1, -1, -1, -1));
    const auto last = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 10, 11, 12, -1));
    int x = 0;
    for (; x <= cols - 8; x += 8)
    {
        const auto* p = row + 6 * x;
        const auto a = _mm256_loadu2_m128i(reinterpret_cast<const __m128i*>(p + 24),
                                           reinterpret_cast<const __m128i*>(p));
        const auto b = _mm256_loadu2_m128i(reinterpret_cast<const __m128i*>(p + 32),
                                           reinterpret_cast<const __m128i*>(p + 8));
        auto pixels = _mm256_or_si256(_mm256_shuffle_epi8(a, first),
                                      _mm256_shuffle_epi8(b, last));
        for (int channel = 0; channel < 3; ++channel)
        {
            const int dst = swap ? 2 - channel : channel;
            const int index = params.count == 1 ? 0 : dst;
            const auto sample = _mm256_cvtepi32_ps(_mm256_and_si256(pixels, mask));
            const auto value = _mm256_div_ps(_mm256_sub_ps(sample, _mm256_set1_ps(params.mean[index])),
                                             _mm256_set1_ps(params.stddev[index]));
            _mm256_storeu_ps(output + dst * plane + static_cast<std::size_t>(cols) * y + x, value);
            pixels = _mm256_srli_epi32(pixels, 8);
        }
    }
    return x;
}

template<bool Nearest>
CVH_DETAIL_TARGET_AVX2 inline int packedF32RowAvx2(
    const PipelinePlannedStage& geometry, const unsigned char* row0,
    const unsigned char* row1, float weight_y, bool swap_channels,
    const float (&lut)[3][256], float* output, int y, bool nchw)
{
    const int cols = geometry.output.image.width;
    const std::size_t plane = static_cast<std::size_t>(cols) * geometry.output.image.height;
    const std::size_t start = static_cast<std::size_t>(cols) * y;
    const __m256i last = _mm256_set1_epi32(geometry.input.image.width - 1);
    const __m256i mask = _mm256_set1_epi32(255);
    const __m256 wy = _mm256_set1_ps(weight_y);
    int x = 0;
    for (; x <= cols - 8; x += 8)
    {
        const __m256i ix = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(geometry.x0.data() + x));
        __m256i a = gatherPacked3Avx2(row0, ix, last);
        __m256i b{}, c{}, d{};
        __m256 wx{};
        if constexpr (!Nearest)
        {
            const __m256i jx = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(geometry.x1.data() + x));
            b = gatherPacked3Avx2(row0, jx, last);
            c = gatherPacked3Avx2(row1, ix, last);
            d = gatherPacked3Avx2(row1, jx, last);
            wx = _mm256_loadu_ps(geometry.wx.data() + x);
        }

        float packed[3][8];
        for (int channel = 0; channel < 3; ++channel)
        {
            __m256i samples = _mm256_and_si256(a, mask);
            if constexpr (!Nearest)
            {
                const __m256 top = interpolatePackedAvx2(
                    _mm256_cvtepi32_ps(samples),
                    _mm256_cvtepi32_ps(_mm256_and_si256(b, mask)), wx);
                const __m256 bottom = interpolatePackedAvx2(
                    _mm256_cvtepi32_ps(_mm256_and_si256(c, mask)),
                    _mm256_cvtepi32_ps(_mm256_and_si256(d, mask)), wx);
                samples = roundPackedAvx2(interpolatePackedAvx2(top, bottom, wy));
                b = _mm256_srli_epi32(b, 8);
                c = _mm256_srli_epi32(c, 8);
                d = _mm256_srli_epi32(d, 8);
            }
            a = _mm256_srli_epi32(a, 8);
            const int dest = swap_channels ? 2 - channel : channel;
            const __m256 result = _mm256_i32gather_ps(lut[dest], samples, 4);
            if (nchw)
                _mm256_storeu_ps(output + dest * plane + start + x, result);
            else
                _mm256_storeu_ps(packed[dest], result);
        }
        if (!nchw)
        {
            for (int i = 0; i < 8; ++i)
                for (int k = 0; k < 3; ++k)
                    output[(start + x + i) * 3 + k] = packed[k][i];
        }
    }
    return x;
}

}  // namespace detail
}  // namespace cvh
#endif
#endif
