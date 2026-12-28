#ifndef CVH_IMGPROC_DETAIL_CVTCOLOR_YUV_UI_HPP
#define CVH_IMGPROC_DETAIL_CVTCOLOR_YUV_UI_HPP

#include "../../core/simd/opencv_ui.h"
#include "../../core/detail/dispatch_control.h"
#if defined(__FMA__)
#include <immintrin.h>
#endif

namespace cvh {
namespace detail {
namespace yuv_ui {

// Leave the existing AArch64 kernels and the forced scalar paths unchanged.
inline bool enabled(int width)
{
#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SSE2
    return width >= 16 && cpu::opencv_ui_allowed();
#else
    (void)width;
    return false;
#endif
}

#if CVH_DETAIL_HAVE_OPENCV_UI && CV_SSE2
using Bytes = cv::v_uint8x16;
using Words = cv::v_uint16x8;
using Ints = cv::v_int32x4;

struct Channels
{
    Ints b, g, r;
};

inline Ints round_to_byte_range(const cv::v_float32x4& value)
{
    // Negative results saturate to zero when packed. Test the fraction
    // before adding one, including floats immediately below 0.5.
    const auto whole = cv::v_trunc(value);
    const auto fraction = cv::v_sub(value, cv::v_cvt_f32(whole));
    const auto up = cv::v_ge(fraction, cv::v_setall_f32(0.5f));
    return cv::v_sub(whole, cv::v_reinterpret_as_s32(up));
}

template<bool Limited>
inline Channels convert(const cv::v_uint32x4& y, const cv::v_uint32x4& u,
                        const cv::v_uint32x4& v)
{
    const auto yy = cv::v_reinterpret_as_s32(y);
    const auto uu = cv::v_sub(cv::v_reinterpret_as_s32(u), cv::v_setall_s32(128));
    const auto vv = cv::v_sub(cv::v_reinterpret_as_s32(v), cv::v_setall_s32(128));
    if constexpr (Limited)
    {
        const auto c = cv::v_max(cv::v_sub(yy, cv::v_setall_s32(16)), cv::v_setzero_s32());
        const auto base = cv::v_add(cv::v_mul(c, cv::v_setall_s32(yuv_limited::y)),
                                    cv::v_setall_s32(yuv_limited::bias));
        const auto blue = cv::v_mul(uu, cv::v_setall_s32(yuv_limited::ub));
        const auto green = cv::v_add(cv::v_mul(uu, cv::v_setall_s32(yuv_limited::ug)),
                                     cv::v_mul(vv, cv::v_setall_s32(yuv_limited::vg)));
        const auto red = cv::v_mul(vv, cv::v_setall_s32(yuv_limited::vr));
        return {cv::v_shr<yuv_limited::shift>(cv::v_add(base, blue)),
                cv::v_shr<yuv_limited::shift>(cv::v_add(base, green)),
                cv::v_shr<yuv_limited::shift>(cv::v_add(base, red))};
    }
    else
    {
        const auto luma = cv::v_cvt_f32(yy);
        const auto du = cv::v_cvt_f32(uu);
        const auto dv = cv::v_cvt_f32(vv);
        const auto blue = cv::v_add(luma, cv::v_mul(du, cv::v_setall_f32(2.032f)));
        const auto green = cv::v_sub(cv::v_sub(luma, cv::v_mul(du, cv::v_setall_f32(0.395f))),
                                     cv::v_mul(dv, cv::v_setall_f32(0.581f)));
        const auto red = cv::v_add(luma, cv::v_mul(dv, cv::v_setall_f32(1.140f)));
        return {round_to_byte_range(blue), round_to_byte_range(green), round_to_byte_range(red)};
    }
}

inline Bytes pack(const Ints& a, const Ints& b, const Ints& c, const Ints& d)
{
    return cv::v_pack(cv::v_pack_u(a, b), cv::v_pack_u(c, d));
}

// Make the conversion known even when GCC does not inline the whole row.
template<auto Convert>
inline void transform(uchar* dst, const Bytes& y, const Bytes& u, const Bytes& v, bool rgb)
{
    const auto yl = cv::v_expand_low(y), yh = cv::v_expand_high(y);
    const auto ul = cv::v_expand_low(u), uh = cv::v_expand_high(u);
    const auto vl = cv::v_expand_low(v), vh = cv::v_expand_high(v);
    const auto a = Convert(cv::v_expand_low(yl), cv::v_expand_low(ul), cv::v_expand_low(vl));
    const auto b = Convert(cv::v_expand_high(yl), cv::v_expand_high(ul), cv::v_expand_high(vl));
    const auto c = Convert(cv::v_expand_low(yh), cv::v_expand_low(uh), cv::v_expand_low(vh));
    const auto d = Convert(cv::v_expand_high(yh), cv::v_expand_high(uh), cv::v_expand_high(vh));
    const auto blue = pack(a.b, b.b, c.b, d.b);
    const auto green = pack(a.g, b.g, c.g, d.g);
    const auto red = pack(a.r, b.r, c.r, d.r);
    cv::v_store_interleave(dst, rgb ? red : blue, green, rgb ? blue : red);
}

template<bool Limited>
inline void store(uchar* dst, const Bytes& y, const Bytes& u, const Bytes& v, bool rgb)
{
    transform<convert<Limited>>(dst, y, u, v, rgb);
}

inline Channels encode(const cv::v_uint32x4& blue, const cv::v_uint32x4& green,
                       const cv::v_uint32x4& red)
{
    const auto b = cv::v_cvt_f32(cv::v_reinterpret_as_s32(blue));
    const auto g = cv::v_cvt_f32(cv::v_reinterpret_as_s32(green));
    const auto r = cv::v_cvt_f32(cv::v_reinterpret_as_s32(red));
    // Round green first, just as in the scalar expression. Contracting green
    // instead of red changes half-way cases such as BGR (55, 111, 27).
    const auto madd = [](cv::v_float32x4 x, float scale, cv::v_float32x4 add) {
#if defined(__FMA__)
        return cv::v_float32x4(_mm_fmadd_ps(x.val, _mm_set1_ps(scale), add.val));
#else
        return cv::v_add(cv::v_mul(x, cv::v_setall_f32(scale)), add);
#endif
    };
    const auto rg = madd(r, 0.299f, cv::v_mul(g, cv::v_setall_f32(0.587f)));
    const auto y = madd(b, 0.114f, rg);
    const auto u = madd(cv::v_sub(b, y), 0.492f, cv::v_setall_f32(128.f));
    const auto v = madd(cv::v_sub(r, y), 0.877f, cv::v_setall_f32(128.f));
    return {round_to_byte_range(y), round_to_byte_range(u), round_to_byte_range(v)};
}

// Eight chroma samples cover sixteen luma samples. No read past the plane.
inline Bytes duplicate(const Words& x)
{
    return cv::v_reinterpret_as_u8(cv::v_or(x, cv::v_shl<8>(x)));
}
#endif

} // namespace yuv_ui
} // namespace detail
} // namespace cvh
#endif
