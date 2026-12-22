#ifndef CVH_PIPELINE_DETAIL_NEON_MODEL_INPUT_FUSED_HPP
#define CVH_PIPELINE_DETAIL_NEON_MODEL_INPUT_FUSED_HPP

#include "ir.hpp"
#include "../../core/detail/cpu_features.hpp"
#include "../../core/detail/dispatch_control.h"
#include "../../core/mat.h"

#include <algorithm>
#include <cstddef>

namespace cvh {
namespace detail {

inline bool neonModelInputRuntimeAllowed()
{
    const cpu::DispatchMode mode = cpu::dispatch_mode();
    return cpu::neon_runtime_available() &&
           (mode == cpu::DispatchMode::Auto ||
            mode == cpu::DispatchMode::NeonOnly);
}

#if CVH_DETAIL_HAVE_NEON_KERNEL

inline uint8x16_t linearChannelIndices(const int* indices, int base)
{
    // Narrow modulo 256 before subtracting the window origin. The plan
    // guarantees that the final indices are in [0, 46].
    const auto first = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(vld1q_s32(indices))),
                                    vmovn_u32(vreinterpretq_u32_s32(vld1q_s32(indices + 4))));
    const auto last = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(vld1q_s32(indices + 8))),
                                   vmovn_u32(vreinterpretq_u32_s32(vld1q_s32(indices + 12))));
    return vsubq_u8(vcombine_u8(vmovn_u16(first), vmovn_u16(last)),
                    vdupq_n_u8(static_cast<uint8_t>(base)));
}

inline float32x4_t linearChannelTapNeon(uint16x4_t left, uint16x4_t right, float32x4_t weight)
{
    const auto delta = vreinterpret_s16_u16(vsub_u16(right, left));
    return vfmaq_f32(vcvtq_f32_u32(vmovl_u16(left)), vcvtq_f32_s32(vmovl_s16(delta)), weight);
}

inline int linearChannelsRowNeon(
    const PipelinePlannedStage& g, const uchar* top, const uchar* bottom, float weight_y,
    bool swap, const PipelineNormalizeOperation& params, float* output, int y)
{
    const int cols = g.output.image.width;
    const std::size_t plane = static_cast<std::size_t>(cols) * g.output.image.height;
    const auto wy = vdupq_n_f32(weight_y);
    int x = 0;
    for (; x <= cols - 16; x += 16)
    {
        const int base = std::min(g.x0[x], g.input.image.width - 48);
        const auto left = linearChannelIndices(g.x0.data() + x, base);
        const auto right = vaddq_u8(left, vdupq_n_u8(1));
        const auto t0 = vld3q_u8(top + base * 3);
        const auto t1 = vld3q_u8(top + base * 3 + 48);
        const auto t2 = vld3q_u8(top + base * 3 + 96);
        const auto b0 = vld3q_u8(bottom + base * 3);
        const auto b1 = vld3q_u8(bottom + base * 3 + 48);
        const auto b2 = vld3q_u8(bottom + base * 3 + 96);
        for (int c = 0; c < 3; ++c)
        {
            const uint8x16x3_t t = {{t0.val[c], t1.val[c], t2.val[c]}};
            const uint8x16x3_t b = {{b0.val[c], b1.val[c], b2.val[c]}};
            const auto a = vqtbl3q_u8(t, left);
            const auto z = vqtbl3q_u8(t, right);
            const auto u = vqtbl3q_u8(b, left);
            const auto v = vqtbl3q_u8(b, right);
            const int dst = swap ? 2 - c : c;
            const int p = params.count == 1 ? 0 : dst;
            float* out = output + dst * plane + static_cast<std::size_t>(cols) * y + x;
            const auto store4 = [&](int offset, uint16x4_t tl, uint16x4_t tr,
                                    uint16x4_t bl, uint16x4_t br) {
                const auto wx = vld1q_f32(g.wx.data() + x + offset);
                const auto first = linearChannelTapNeon(tl, tr, wx);
                const auto second = linearChannelTapNeon(bl, br, wx);
                const auto value = vrndaq_f32(vfmaq_f32(first, vsubq_f32(second, first), wy));
                vst1q_f32(out + offset, vdivq_f32(vsubq_f32(value, vdupq_n_f32(params.mean[p])),
                                                   vdupq_n_f32(params.stddev[p])));
            };
            const auto store8 = [&](int offset, uint16x8_t tl, uint16x8_t tr,
                                    uint16x8_t bl, uint16x8_t br) {
                store4(offset, vget_low_u16(tl), vget_low_u16(tr), vget_low_u16(bl), vget_low_u16(br));
                store4(offset + 4, vget_high_u16(tl), vget_high_u16(tr), vget_high_u16(bl), vget_high_u16(br));
            };
            store8(0, vmovl_u8(vget_low_u8(a)), vmovl_u8(vget_low_u8(z)),
                   vmovl_u8(vget_low_u8(u)), vmovl_u8(vget_low_u8(v)));
            store8(8, vmovl_high_u8(a), vmovl_high_u8(z), vmovl_high_u8(u), vmovl_high_u8(v));
        }
    }
    return x;
}

inline float32x4_t normalizeModelInputU8x4(
    uint16x4_t values,
    float mean,
    float stddev)
{
    const float32x4_t converted =
        vcvtq_f32_u32(vmovl_u16(values));
    return vdivq_f32(
        vsubq_f32(converted, vdupq_n_f32(mean)),
        vdupq_n_f32(stddev));
}

// Each complete tile consumes exactly 32 or 48 packed pixels. Pair sums
// keep the half pixel until vertical interpolation. At 3:1 the center
// tap is already integral, so all tiles use the same sixteen indices.
template<int Ratio>
inline void linearExactTapsNeon(const uchar* row, uint16x8_t taps[3][2])
{
    const auto a = vld3q_u8(row);
    const auto b = vld3q_u8(row + 48);
    if constexpr (Ratio == 2)
    {
        for (int c = 0; c < 3; ++c)
        {
            taps[c][0] = vpaddlq_u8(a.val[c]);
            taps[c][1] = vpaddlq_u8(b.val[c]);
        }
    }
    else
    {
        static_assert(Ratio == 3);
        const auto d = vld3q_u8(row + 96);
        const uint8x16_t centers = {1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 46};
        for (int c = 0; c < 3; ++c)
        {
            const uint8x16x3_t table = {{a.val[c], b.val[c], d.val[c]}};
            const auto pixels = vqtbl3q_u8(table, centers);
            taps[c][0] = vmovl_u8(vget_low_u8(pixels));
            taps[c][1] = vmovl_high_u8(pixels);
        }
    }
}

template<int Ratio, bool Nchw>
inline int linearExactRowNeon(
    const PipelinePlannedStage& g, const uchar* top, const uchar* bottom, float weight_y,
    bool swap, const PipelineNormalizeOperation& params, float* output, int y)
{
    const int cols = g.output.image.width;
    const std::size_t plane = static_cast<std::size_t>(cols) * g.output.image.height;
    const auto wy = vdupq_n_f32(weight_y);
    const auto convert = [](uint16x4_t v) {
        const auto f = vcvtq_f32_u32(vmovl_u16(v));
        return Ratio == 2 ? vmulq_n_f32(f, 0.5f) : f;
    };
    int x = 0;
    for (; x <= cols - 16; x += 16)
    {
        const auto start = static_cast<std::size_t>(x) * Ratio * 3;
        uint16x8_t upper[3][2], lower[3][2];
        linearExactTapsNeon<Ratio>(top + start, upper);
        linearExactTapsNeon<Ratio>(bottom + start, lower);
        for (int part = 0; part < 4; ++part)
        {
            const auto offset = static_cast<std::size_t>(y) * cols + x + 4 * part;
            float32x4x3_t interleaved;
            for (int c = 0; c < 3; ++c)
            {
                const int src = swap ? 2 - c : c;
                const auto u = upper[src][part / 2], v = lower[src][part / 2];
                const auto a = convert(part % 2 ? vget_high_u16(u) : vget_low_u16(u));
                const auto b = convert(part % 2 ? vget_high_u16(v) : vget_low_u16(v));
                const auto pixel = vrndaq_f32(vfmaq_f32(a, vsubq_f32(b, a), wy));
                const int p = params.count == 1 ? 0 : c;
                const auto value = vdivq_f32(vsubq_f32(pixel, vdupq_n_f32(params.mean[p])),
                                             vdupq_n_f32(params.stddev[p]));
                if constexpr (Nchw)
                    vst1q_f32(output + c * plane + offset, value);
                else
                    interleaved.val[c] = value;
            }
            if constexpr (!Nchw)
                vst3q_f32(output + 3 * offset, interleaved);
        }
    }
    return x;
}

// Pass the small normalization record by value so float stores cannot alias it.
inline int nearestX2RowNeon(
    const PipelinePlannedStage& g, const uchar* row, bool swap,
    const PipelineNormalizeOperation params, float* output, int y, int width, int left)
{
    const auto cols = static_cast<std::size_t>(g.output.image.width);
    const auto plane = cols * g.output.image.height;
    int x = 0;
    for (; x <= width - 8; x += 8)
    {
        const auto packed = vld3q_u8(row + static_cast<std::size_t>(x) * 6);
        for (int c = 0; c < 3; ++c)
        {
            const auto channel = packed.val[swap ? 2 - c : c];
            const auto values = vmovl_u8(vget_low_u8(vuzp1q_u8(channel, channel)));
            const int p = params.count == 1 ? 0 : c;
            auto* dst = output + c * plane + y * cols + left + x;
            vst1q_f32(dst, normalizeModelInputU8x4(vget_low_u16(values), params.mean[p], params.stddev[p]));
            vst1q_f32(dst + 4, normalizeModelInputU8x4(vget_high_u16(values), params.mean[p], params.stddev[p]));
        }
    }
    return x;
}

#endif
}  // namespace detail
}  // namespace cvh

#endif  // CVH_PIPELINE_DETAIL_NEON_MODEL_INPUT_FUSED_HPP
