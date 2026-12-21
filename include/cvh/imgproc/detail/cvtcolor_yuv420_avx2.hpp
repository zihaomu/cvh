#ifndef CVH_IMGPROC_DETAIL_CVTCOLOR_YUV420_AVX2_HPP
#define CVH_IMGPROC_DETAIL_CVTCOLOR_YUV420_AVX2_HPP

#include "../../core/detail/cpu_features.hpp"
#include "../../core/detail/dispatch_control.h"

namespace cvh {
namespace detail {
namespace yuv420_avx2 {

#if CVH_DETAIL_HAVE_AVX2_KERNEL
struct Chroma
{
    __m256i blue, green, red;
};

CVH_DETAIL_TARGET_AVX2 inline __m128i channel(
    __m256i lo, __m256i hi, __m256i chroma)
{
    // Eight chroma samples cover sixteen pixels. Keep 32-bit products until
    // the final shift, then restore pixel order after lane-local packing.
    const __m256i left = _mm256_permutevar8x32_epi32(
        chroma, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
    const __m256i right = _mm256_permutevar8x32_epi32(
        chroma, _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7));
    const __m256i low = _mm256_srai_epi32(_mm256_add_epi32(lo, left), yuv_limited::shift);
    const __m256i high = _mm256_srai_epi32(_mm256_add_epi32(hi, right), yuv_limited::shift);
    const __m256i words = _mm256_permute4x64_epi64(_mm256_packs_epi32(low, high), 0xd8);
    return _mm_packus_epi16(_mm256_castsi256_si128(words), _mm256_extracti128_si256(words, 1));
}

// Each store is exactly 16 bytes. Rotate the three sources as the next
// 16-byte span starts one channel later in the packed output.
template<int Offset>
CVH_DETAIL_TARGET_AVX2 inline __m128i interleave(__m128i a, __m128i b, __m128i c)
{
    constexpr int i = Offset / 3;
    constexpr int j = (Offset + 1) / 3;
    constexpr int k = (Offset + 2) / 3;
    const auto ma = _mm_setr_epi8(i,-1,-1,i+1,-1,-1,i+2,-1,-1,i+3,-1,-1,i+4,-1,-1,i+5);
    const auto mb = _mm_setr_epi8(-1,j,-1,-1,j+1,-1,-1,j+2,-1,-1,j+3,-1,-1,j+4,-1,-1);
    const auto mc = _mm_setr_epi8(-1,-1,k,-1,-1,k+1,-1,-1,k+2,-1,-1,k+3,-1,-1,k+4,-1);
    return _mm_or_si128(_mm_shuffle_epi8(a, ma),
                        _mm_or_si128(_mm_shuffle_epi8(b, mb), _mm_shuffle_epi8(c, mc)));
}

CVH_DETAIL_TARGET_AVX2 inline Chroma chroma_products(__m256i a, __m256i b)
{
    const auto u = _mm256_sub_epi32(a, _mm256_set1_epi32(128));
    const auto v = _mm256_sub_epi32(b, _mm256_set1_epi32(128));
    const auto bias = _mm256_set1_epi32(yuv_limited::bias);
    return {
        _mm256_add_epi32(bias, _mm256_mullo_epi32(u, _mm256_set1_epi32(yuv_limited::ub))),
        _mm256_add_epi32(bias, _mm256_add_epi32(
            _mm256_mullo_epi32(u, _mm256_set1_epi32(yuv_limited::ug)),
            _mm256_mullo_epi32(v, _mm256_set1_epi32(yuv_limited::vg)))),
        _mm256_add_epi32(bias, _mm256_mullo_epi32(v, _mm256_set1_epi32(yuv_limited::vr)))};
}

CVH_DETAIL_TARGET_AVX2 inline void store_row(
    __m128i y, uchar* dst, const Chroma& chroma, bool rgb)
{
    const auto luma = _mm_subs_epu8(y, _mm_set1_epi8(16));
    const auto scale = _mm256_set1_epi32(yuv_limited::y);
    const auto lo = _mm256_mullo_epi32(_mm256_cvtepu8_epi32(luma), scale);
    const auto hi = _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(luma, 8)), scale);
    const auto blue = channel(lo, hi, chroma.blue);
    const auto green = channel(lo, hi, chroma.green);
    const auto red = channel(lo, hi, chroma.red);
    const auto a = rgb ? red : blue;
    const auto c = rgb ? blue : red;
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), interleave<0>(a, green, c));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), interleave<16>(green, c, a));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32), interleave<32>(c, a, green));
}

template<bool Planar>
CVH_DETAIL_TARGET_AVX2 inline int decode_pair(
    const uchar* top, const uchar* bottom, const uchar* first, const uchar* second,
    uchar* dst0, uchar* dst1, int cols, bool vu, bool rgb)
{
    int x = 0;
    for (; x <= cols - 16; x += 16)
    {
        __m256i a, b;
        if constexpr (Planar)
        {
            a = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(first + x / 2)));
            b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(second + x / 2)));
        }
        else
        {
            const auto uv = _mm256_cvtepu16_epi32(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(first + x)));
            a = _mm256_and_si256(uv, _mm256_set1_epi32(255));
            b = _mm256_srli_epi32(uv, 8);
        }
        const auto chroma = chroma_products(vu ? b : a, vu ? a : b);
        const size_t offset = static_cast<size_t>(x) * 3;
        store_row(_mm_loadu_si128(reinterpret_cast<const __m128i*>(top + x)),
                  dst0 + offset, chroma, rgb);
        store_row(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bottom + x)),
                  dst1 + offset, chroma, rgb);
    }
    return x;
}
#endif

inline bool allowed(int cols)
{
    const auto mode = cpu::dispatch_mode();
    return cols >= 16 && (mode == cpu::DispatchMode::Auto ||
                          mode == cpu::DispatchMode::Avx2Only) &&
           cpu::avx2_fma_runtime_available();
}

#if CVH_DETAIL_HAVE_AVX2_KERNEL
template<bool Planar>
inline bool try_decode(
    const uchar* y, size_t y_step, const uchar* uv, size_t uv_step,
    uchar* output, size_t out_step, int rows, int cols, bool vu, bool rgb)
{
    if (!allowed(cols))
        return false;

    cpu::set_last_dispatch_tag(cpu::DispatchTag::AVX2);
    cpu::set_last_kernel_route(Planar ? "yuv420p:decode=avx2;rows=2;tail=scalar"
                                      : "yuv420sp:decode=avx2;rows=2;tail=scalar");
    const bool parallel = should_parallelize_cvtcolor(rows, cols, 1);
    parallel_for_index_if_step(parallel, 0, rows, 2, [&](int row) {
        const uchar* top = y + static_cast<size_t>(row) * y_step;
        uchar* dst = output + static_cast<size_t>(row) * out_step;
        const auto chroma_row = [&](int n) {
            if constexpr (Planar)
                return uv + static_cast<size_t>(n / 2) * uv_step + (n % 2) * (cols / 2);
            return uv + static_cast<size_t>(n) * uv_step;
        };
        const uchar* first = chroma_row(row / 2);
        const uchar* second = Planar ? chroma_row(row / 2 + rows / 2) : nullptr;
        const int done = decode_pair<Planar>(top, top + y_step, first, second,
                                             dst, dst + out_step, cols, vu, rgb);
        for (int x = done; x < cols; x += 2)
        {
            const int a = Planar ? first[x / 2] : first[x];
            const int b = Planar ? second[x / 2] : first[x + 1];
            const int u = vu ? b : a;
            const int v = vu ? a : b;
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx)
                {
                    const int yy = top[dy * y_step + x + dx];
                    uchar* p = dst + dy * out_step + static_cast<size_t>(x + dx) * 3;
                    p[rgb ? 2 : 0] = cvtcolor_yuv420sp_channel_u8(yy, u, v, 0);
                    p[1] = cvtcolor_yuv420sp_channel_u8(yy, u, v, 1);
                    p[rgb ? 0 : 2] = cvtcolor_yuv420sp_channel_u8(yy, u, v, 2);
                }
        }
    });
    return true;
}
#endif

}  // namespace yuv420_avx2
}  // namespace detail
}  // namespace cvh
#endif
