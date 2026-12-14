#ifndef CVH_PIPELINE_DETAIL_NEON_MODEL_INPUT_FUSED_HPP
#define CVH_PIPELINE_DETAIL_NEON_MODEL_INPUT_FUSED_HPP

#include "ir.hpp"
#include "linear_interpolation.hpp"
#include "../../core/detail/cpu_features.hpp"
#include "../../core/detail/dispatch_control.h"
#include "../../core/mat.h"
#include "../../core/saturate.h"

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

inline uint8x16_t selectLinearBlockU8x16(
    const uchar* source_row,
    const PipelineLinearBlockDescriptor& block)
{
    uint8x16x3_t table;
    table.val[0] = vld1q_u8(source_row + block.source_byte_base);
    table.val[1] = vld1q_u8(
        source_row + block.source_byte_base + 16);
    table.val[2] = vld1q_u8(
        source_row + block.source_byte_base + 32);
    return vqtbl3q_u8(
        table,
        vld1q_u8(block.left_indices.data()));
}

inline uint8x16_t interpolateVerticalLinearU8x16(
    uint8x16_t top,
    uint8x16_t bottom,
    float32x4_t weight_y)
{
    const uint16x8_t top_low_u16 = vmovl_u8(vget_low_u8(top));
    const uint16x8_t top_high_u16 = vmovl_u8(vget_high_u8(top));
    const uint16x8_t bottom_low_u16 = vmovl_u8(vget_low_u8(bottom));
    const uint16x8_t bottom_high_u16 = vmovl_u8(vget_high_u8(bottom));

    const auto interpolate = [weight_y](uint16x4_t top_u16,
                                        uint16x4_t bottom_u16) {
        const float32x4_t top_f32 =
            vcvtq_f32_u32(vmovl_u16(top_u16));
        const float32x4_t bottom_f32 =
            vcvtq_f32_u32(vmovl_u16(bottom_u16));
        return vfmaq_f32(
            top_f32,
            vsubq_f32(bottom_f32, top_f32),
            weight_y);
    };
    const float32x4_t result0 = interpolate(
        vget_low_u16(top_low_u16),
        vget_low_u16(bottom_low_u16));
    const float32x4_t result1 = interpolate(
        vget_high_u16(top_low_u16),
        vget_high_u16(bottom_low_u16));
    const float32x4_t result2 = interpolate(
        vget_low_u16(top_high_u16),
        vget_low_u16(bottom_high_u16));
    const float32x4_t result3 = interpolate(
        vget_high_u16(top_high_u16),
        vget_high_u16(bottom_high_u16));
    const uint8x8_t result_low = vqmovun_s16(vcombine_s16(
        vqmovn_s32(vcvtaq_s32_f32(result0)),
        vqmovn_s32(vcvtaq_s32_f32(result1))));
    const uint8x8_t result_high = vqmovun_s16(vcombine_s16(
        vqmovn_s32(vcvtaq_s32_f32(result2)),
        vqmovn_s32(vcvtaq_s32_f32(result3))));
    return vcombine_u8(result_low, result_high);
}

inline void normalizeStoreModelInputU8x16(
    uint8x16_t values,
    float mean,
    float stddev,
    float* output)
{
    const uint16x8_t low = vmovl_u8(vget_low_u8(values));
    const uint16x8_t high = vmovl_u8(vget_high_u8(values));
    vst1q_f32(
        output,
        normalizeModelInputU8x4(
            vget_low_u16(low), mean, stddev));
    vst1q_f32(
        output + 4,
        normalizeModelInputU8x4(
            vget_high_u16(low), mean, stddev));
    vst1q_f32(
        output + 8,
        normalizeModelInputU8x4(
            vget_low_u16(high), mean, stddev));
    vst1q_f32(
        output + 12,
        normalizeModelInputU8x4(
            vget_high_u16(high), mean, stddev));
}

inline uint8x8_t interpolateLinearX2SumU16x8(
    uint16x8_t top_sum,
    uint16x8_t bottom_sum,
    float32x4_t weight_y)
{
    const auto convert = [](uint16x4_t values) {
        return vcvtq_f32_u32(vmovl_u16(values));
    };
    const auto interpolate_four = [convert, weight_y](
                                      uint16x4_t top_sum_values,
                                      uint16x4_t bottom_sum_values) {
        const float32x4_t top = vmulq_n_f32(
            convert(top_sum_values), 0.5f);
        const float32x4_t bottom = vmulq_n_f32(
            convert(bottom_sum_values), 0.5f);
        return vfmaq_f32(
            top, vsubq_f32(bottom, top), weight_y);
    };
    const float32x4_t low = interpolate_four(
        vget_low_u16(top_sum), vget_low_u16(bottom_sum));
    const float32x4_t high = interpolate_four(
        vget_high_u16(top_sum), vget_high_u16(bottom_sum));
    return vqmovun_s16(vcombine_s16(
        vqmovn_s32(vcvtaq_s32_f32(low)),
        vqmovn_s32(vcvtaq_s32_f32(high))));
}

template <int Quarter>
inline uint16x4_t extractModelInputU8x4(uint8x16_t values)
{
    static_assert(Quarter >= 0 && Quarter < 4, "invalid U8 quarter");
    if constexpr (Quarter < 2)
    {
        const uint16x8_t low = vmovl_u8(vget_low_u8(values));
        if constexpr (Quarter == 0)
        {
            return vget_low_u16(low);
        }
        return vget_high_u16(low);
    }
    const uint16x8_t high = vmovl_u8(vget_high_u8(values));
    if constexpr (Quarter == 2)
    {
        return vget_low_u16(high);
    }
    return vget_high_u16(high);
}

template <int Quarter>
inline void normalizeStoreModelInputNhwcQuarter(
    const uint8x16_t* source_channels,
    bool swap_channels,
    const float* mean,
    const float* stddev,
    float* output)
{
    float32x4x3_t normalized;
    for (int channel = 0; channel < 3; ++channel)
    {
        const int source_channel = swap_channels
            ? 2 - channel
            : channel;
        normalized.val[channel] =
            normalizeModelInputU8x4(
            extractModelInputU8x4<Quarter>(
                source_channels[source_channel]),
            mean[channel],
            stddev[channel]);
    }
    vst3q_f32(output + Quarter * 12, normalized);
}

template <bool Nchw>
inline void normalizeStoreLinearX2Tile(
    const uint8x16_t* source_channels,
    bool swap_channels,
    const float* mean,
    const float* stddev,
    float* target_data,
    int rows,
    int cols,
    int y,
    int x)
{
    if constexpr (Nchw)
    {
        for (int channel = 0; channel < 3; ++channel)
        {
            const int source_channel = swap_channels
                ? 2 - channel
                : channel;
            float* output = target_data +
                (static_cast<std::size_t>(channel) * rows + y) *
                    cols + x;
            normalizeStoreModelInputU8x16(
                source_channels[source_channel],
                mean[channel],
                stddev[channel],
                output);
        }
    }
    else
    {
        float* output = target_data +
            (static_cast<std::size_t>(y) * cols + x) * 3;
        normalizeStoreModelInputNhwcQuarter<0>(
            source_channels,
            swap_channels,
            mean,
            stddev,
            output);
        normalizeStoreModelInputNhwcQuarter<1>(
            source_channels,
            swap_channels,
            mean,
            stddev,
            output);
        normalizeStoreModelInputNhwcQuarter<2>(
            source_channels,
            swap_channels,
            mean,
            stddev,
            output);
        normalizeStoreModelInputNhwcQuarter<3>(
            source_channels,
            swap_channels,
            mean,
            stddev,
            output);
    }
}

inline PipelineStatus executeNeonModelInputFused(
    const PipelinePlanImpl& plan,
    const PipelineExecutionGroup& group,
    const Mat& source,
    Mat& target)
{
    std::size_t index = group.semantic_begin;
    const PipelinePlannedStage* color = nullptr;
    if (plan.stages[index].operation.kind ==
        PipelineOperationKind::Color)
    {
        color = &plan.stages[index++];
    }
    const PipelinePlannedStage& geometry = plan.stages[index++];
    const PipelinePlannedStage& normalize = plan.stages[index++];
    const PipelinePlannedStage& layout = plan.stages[index];
    if (layout.operation.layout.target != Layout::NCHW)
    {
        return PipelineStatus::failure(
            PipelineStatusCode::InternalError,
            static_cast<int>(group.semantic_begin),
            "NEON model-input predicate requires NCHW output");
    }
    const bool letterbox =
        geometry.operation.kind == PipelineOperationKind::Letterbox;
    const int rows = geometry.output.image.height;
    const int cols = geometry.output.image.width;
    const int content_width = letterbox
        ? geometry.transform.resized_width
        : cols;
    const int content_height = letterbox
        ? geometry.transform.resized_height
        : rows;
    const int pad_left = letterbox ? geometry.transform.pad_left : 0;
    const int pad_top = letterbox ? geometry.transform.pad_top : 0;
    const Color output_color = color == nullptr
        ? plan.input.image.color
        : color->operation.color.target;
    const bool swap_channels = plan.input.image.color != output_color;
    const PipelineNormalizeOperation& parameters =
        normalize.operation.normalize;
    float* target_data = reinterpret_cast<float*>(target.data);

    const auto store_pad = [&](int y, int x) {
        const PipelineLetterboxOperation& operation =
            geometry.operation.letterbox;
        for (int channel = 0; channel < 3; ++channel)
        {
            const int pad_parameter =
                operation.pad_count == 1 ? 0 : channel;
            const uchar pad_value = saturate_cast<uchar>(
                operation.pad_value[
                    static_cast<std::size_t>(pad_parameter)]);
            const int normalize_parameter =
                parameters.count == 1 ? 0 : channel;
            target_data[
                (static_cast<std::size_t>(channel) * rows + y) * cols + x] =
                (static_cast<float>(pad_value) -
                 parameters.mean[
                     static_cast<std::size_t>(normalize_parameter)]) /
                parameters.stddev[
                    static_cast<std::size_t>(normalize_parameter)];
        }
    };

    for (int y = 0; y < rows; ++y)
    {
        const bool padded_y =
            y < pad_top || y >= pad_top + content_height;
        if (padded_y)
        {
            for (int x = 0; x < cols; ++x)
            {
                store_pad(y, x);
            }
            continue;
        }
        for (int x = 0; x < pad_left; ++x)
        {
            store_pad(y, x);
        }

        const int geometry_y = y - pad_top;
        const int source_y =
            geometry.y0[static_cast<std::size_t>(geometry_y)];
        const uchar* source_row = source.data +
            static_cast<std::size_t>(source_y) * source.step(0);
        int x = 0;
        for (; x + 8 <= content_width; x += 8)
        {
            const uint8x16x3_t packed = vld3q_u8(
                source_row + static_cast<std::size_t>(x) * 6);
            float32x4_t low[3];
            float32x4_t high[3];
            for (int channel = 0; channel < 3; ++channel)
            {
                const int source_channel = swap_channels
                    ? 2 - channel
                    : channel;
                const uint8x8_t selected = vget_low_u8(
                    vuzp1q_u8(
                        packed.val[source_channel],
                        packed.val[source_channel]));
                const uint16x8_t widened = vmovl_u8(selected);
                const int parameter =
                    parameters.count == 1 ? 0 : channel;
                low[channel] =
                    normalizeModelInputU8x4(
                    vget_low_u16(widened),
                    parameters.mean[
                        static_cast<std::size_t>(parameter)],
                    parameters.stddev[
                        static_cast<std::size_t>(parameter)]);
                high[channel] =
                    normalizeModelInputU8x4(
                    vget_high_u16(widened),
                    parameters.mean[
                        static_cast<std::size_t>(parameter)],
                    parameters.stddev[
                        static_cast<std::size_t>(parameter)]);
            }

            for (int channel = 0; channel < 3; ++channel)
            {
                float* output = target_data +
                    (static_cast<std::size_t>(channel) * rows + y) *
                        cols + pad_left + x;
                vst1q_f32(output, low[channel]);
                vst1q_f32(output + 4, high[channel]);
            }
        }

        for (; x < content_width; ++x)
        {
            const int source_x =
                geometry.x0[static_cast<std::size_t>(x)];
            for (int channel = 0; channel < 3; ++channel)
            {
                const int source_channel = swap_channels
                    ? 2 - channel
                    : channel;
                const int parameter =
                    parameters.count == 1 ? 0 : channel;
                const float value =
                    (static_cast<float>(
                         source_row[source_x * 3 + source_channel]) -
                     parameters.mean[
                         static_cast<std::size_t>(parameter)]) /
                    parameters.stddev[
                        static_cast<std::size_t>(parameter)];
                const std::size_t output_index =
                    (static_cast<std::size_t>(channel) * rows + y) * cols +
                    pad_left + x;
                target_data[output_index] = value;
            }
        }
        for (int output_x = pad_left + content_width;
             output_x < cols;
             ++output_x)
        {
            store_pad(y, output_x);
        }
    }
    return PipelineStatus();
}

template <bool Nchw>
inline PipelineStatus executeNeonLinearX2ModelInputFusedTyped(
    const PipelinePlanImpl& plan,
    const PipelineExecutionGroup& group,
    const Mat& source,
    Mat& target)
{
    std::size_t index = group.semantic_begin;
    const PipelinePlannedStage* color = nullptr;
    if (plan.stages[index].operation.kind ==
        PipelineOperationKind::Color)
    {
        color = &plan.stages[index++];
    }
    const PipelinePlannedStage& geometry = plan.stages[index++];
    const PipelinePlannedStage& normalize = plan.stages[index++];
    const PipelinePlannedStage& layout = plan.stages[index];
    const int vector_output_pixels =
        geometry.linear.vector_output_pixels;
    const Layout expected_layout = Nchw ? Layout::NCHW : Layout::NHWC;
    if (geometry.operation.kind != PipelineOperationKind::Resize ||
        geometry.operation.resize.interpolation != INTER_LINEAR ||
        geometry.linear.kind != PipelineLinearBlockKind::C3Exact2x ||
        vector_output_pixels < 16 ||
        vector_output_pixels % 16 != 0 ||
        vector_output_pixels > geometry.output.image.width ||
        layout.operation.kind != PipelineOperationKind::Layout ||
        layout.operation.layout.target != expected_layout ||
        group.semantic_end != index + 1)
    {
        return PipelineStatus::failure(
            PipelineStatusCode::InternalError,
            static_cast<int>(group.semantic_begin),
            "invalid exact-2x NEON model-input fusion group");
    }

    const int rows = geometry.output.image.height;
    const int cols = geometry.output.image.width;
    const Color source_color = plan.input.image.color;
    const Color output_color = color == nullptr
        ? source_color
        : color->operation.color.target;
    const bool swap_channels = source_color != output_color;
    const PipelineNormalizeOperation& parameters =
        normalize.operation.normalize;
    float mean[3];
    float stddev[3];
    for (int channel = 0; channel < 3; ++channel)
    {
        const int parameter = parameters.count == 1 ? 0 : channel;
        mean[channel] =
            parameters.mean[static_cast<std::size_t>(parameter)];
        stddev[channel] =
            parameters.stddev[static_cast<std::size_t>(parameter)];
    }
    const std::size_t source_stride = source.step(0);
    float* target_data = reinterpret_cast<float*>(target.data);

    for (int y = 0; y < rows; ++y)
    {
        const int source_y0 =
            geometry.y0[static_cast<std::size_t>(y)];
        const int source_y1 =
            geometry.y1[static_cast<std::size_t>(y)];
        const uchar* source_row0 = source.data +
            static_cast<std::size_t>(source_y0) * source_stride;
        const uchar* source_row1 = source.data +
            static_cast<std::size_t>(source_y1) * source_stride;
        const float32x4_t weight_y = vdupq_n_f32(
            geometry.wy[static_cast<std::size_t>(y)]);
        int x = 0;
        for (; x < vector_output_pixels; x += 16)
        {
            const std::size_t source_offset =
                static_cast<std::size_t>(x) * 6;
            const uint8x16x3_t top0 =
                vld3q_u8(source_row0 + source_offset);
            const uint8x16x3_t top1 =
                vld3q_u8(source_row0 + source_offset + 48);
            const uint8x16x3_t bottom0 =
                vld3q_u8(source_row1 + source_offset);
            const uint8x16x3_t bottom1 =
                vld3q_u8(source_row1 + source_offset + 48);
            uint8x16_t resized_source_channels[3];
            for (int source_channel = 0;
                 source_channel < 3;
                 ++source_channel)
            {
                resized_source_channels[source_channel] = vcombine_u8(
                    interpolateLinearX2SumU16x8(
                        vpaddlq_u8(top0.val[source_channel]),
                        vpaddlq_u8(bottom0.val[source_channel]),
                        weight_y),
                    interpolateLinearX2SumU16x8(
                        vpaddlq_u8(top1.val[source_channel]),
                        vpaddlq_u8(bottom1.val[source_channel]),
                        weight_y));
            }
            normalizeStoreLinearX2Tile<Nchw>(
                resized_source_channels,
                swap_channels,
                mean,
                stddev,
                target_data,
                rows,
                cols,
                y,
                x);
        }

        for (; x < cols; ++x)
        {
            const int source_x0 =
                geometry.x0[static_cast<std::size_t>(x)];
            const int source_x1 =
                geometry.x1[static_cast<std::size_t>(x)];
            const float weight_x =
                geometry.wx[static_cast<std::size_t>(x)];
            for (int channel = 0; channel < 3; ++channel)
            {
                const int source_channel = swap_channels
                    ? 2 - channel
                    : channel;
                const int offset00 = source_x0 * 3 + source_channel;
                const int offset01 = source_x1 * 3 + source_channel;
                const float top = linearInterpolateU8DerivedF32(
                    static_cast<float>(source_row0[offset00]),
                    static_cast<float>(source_row0[offset01]),
                    weight_x);
                const float bottom = linearInterpolateU8DerivedF32(
                    static_cast<float>(source_row1[offset00]),
                    static_cast<float>(source_row1[offset01]),
                    weight_x);
                const uchar resized_value = saturate_cast<uchar>(
                    linearInterpolateU8DerivedF32(
                        top,
                        bottom,
                        geometry.wy[static_cast<std::size_t>(y)]));
                const float normalized =
                    (static_cast<float>(resized_value) - mean[channel]) /
                    stddev[channel];
                const std::size_t output_index = Nchw
                    ? (static_cast<std::size_t>(channel) * rows + y) *
                          cols + x
                    : (static_cast<std::size_t>(y) * cols + x) * 3 +
                          channel;
                target_data[output_index] = normalized;
            }
        }
    }
    return PipelineStatus();
}

inline PipelineStatus executeNeonLinearX2ModelInputFused(
    const PipelinePlanImpl& plan,
    const PipelineExecutionGroup& group,
    const Mat& source,
    Mat& target)
{
    if (plan.output.tensor.layout == Layout::NCHW)
    {
        return executeNeonLinearX2ModelInputFusedTyped<true>(
            plan, group, source, target);
    }
    return executeNeonLinearX2ModelInputFusedTyped<false>(
        plan, group, source, target);
}

inline PipelineStatus executeNeonLinearX3ModelInputFused(
    const PipelinePlanImpl& plan,
    const PipelineExecutionGroup& group,
    const Mat& source,
    Mat& target)
{
    std::size_t index = group.semantic_begin;
    const PipelinePlannedStage* color = nullptr;
    if (plan.stages[index].operation.kind ==
        PipelineOperationKind::Color)
    {
        color = &plan.stages[index++];
    }
    const PipelinePlannedStage& geometry = plan.stages[index++];
    const PipelinePlannedStage& normalize = plan.stages[index++];
    const PipelinePlannedStage& layout = plan.stages[index];
    const int vector_output_pixels =
        geometry.linear.vector_output_pixels;
    const std::size_t expected_blocks =
        static_cast<std::size_t>(vector_output_pixels / 16) * 3;
    if (geometry.operation.kind != PipelineOperationKind::Resize ||
        geometry.operation.resize.interpolation != INTER_LINEAR ||
        geometry.linear.kind != PipelineLinearBlockKind::C3Exact3x ||
        vector_output_pixels < 16 ||
        vector_output_pixels % 16 != 0 ||
        vector_output_pixels > geometry.output.image.width ||
        geometry.linear.blocks.size() != expected_blocks ||
        layout.operation.kind != PipelineOperationKind::Layout ||
        layout.operation.layout.target != Layout::NCHW ||
        group.semantic_end != index + 1)
    {
        return PipelineStatus::failure(
            PipelineStatusCode::InternalError,
            static_cast<int>(group.semantic_begin),
            "invalid exact-3x NEON model-input fusion group");
    }

    const int rows = geometry.output.image.height;
    const int cols = geometry.output.image.width;
    const Color source_color = plan.input.image.color;
    const Color output_color = color == nullptr
        ? source_color
        : color->operation.color.target;
    const bool swap_channels = source_color != output_color;
    const PipelineNormalizeOperation& parameters =
        normalize.operation.normalize;
    float* target_data = reinterpret_cast<float*>(target.data);
    const uint8x16_t channel_zero_indices = {
        0, 3, 6, 9, 12, 15, 18, 21,
        24, 27, 30, 33, 36, 39, 42, 45};

    for (int y = 0; y < rows; ++y)
    {
        const int source_y0 =
            geometry.y0[static_cast<std::size_t>(y)];
        const int source_y1 =
            geometry.y1[static_cast<std::size_t>(y)];
        const uchar* source_row0 = source.data +
            static_cast<std::size_t>(source_y0) * source.step(0);
        const uchar* source_row1 = source.data +
            static_cast<std::size_t>(source_y1) * source.step(0);
        const float32x4_t weight_y = vdupq_n_f32(
            geometry.wy[static_cast<std::size_t>(y)]);
        std::size_t block_index = 0;
        int x = 0;
        for (; x < vector_output_pixels; x += 16)
        {
            uint8x16x3_t flat;
            for (int part = 0; part < 3; ++part)
            {
                const PipelineLinearBlockDescriptor& block =
                    geometry.linear.blocks[block_index++];
                flat.val[part] = interpolateVerticalLinearU8x16(
                    selectLinearBlockU8x16(source_row0, block),
                    selectLinearBlockU8x16(source_row1, block),
                    weight_y);
            }

            for (int channel = 0; channel < 3; ++channel)
            {
                const int source_channel = swap_channels
                    ? 2 - channel
                    : channel;
                const uint8x16_t channel_indices = vaddq_u8(
                    channel_zero_indices,
                    vdupq_n_u8(
                        static_cast<std::uint8_t>(source_channel)));
                const uint8x16_t values = vqtbl3q_u8(
                    flat, channel_indices);
                const int parameter =
                    parameters.count == 1 ? 0 : channel;
                float* output = target_data +
                    (static_cast<std::size_t>(channel) * rows + y) *
                        cols + x;
                normalizeStoreModelInputU8x16(
                    values,
                    parameters.mean[static_cast<std::size_t>(parameter)],
                    parameters.stddev[
                        static_cast<std::size_t>(parameter)],
                    output);
            }
        }

        for (; x < cols; ++x)
        {
            const int source_x0 =
                geometry.x0[static_cast<std::size_t>(x)];
            const int source_x1 =
                geometry.x1[static_cast<std::size_t>(x)];
            const float weight_x =
                geometry.wx[static_cast<std::size_t>(x)];
            for (int channel = 0; channel < 3; ++channel)
            {
                const int source_channel = swap_channels
                    ? 2 - channel
                    : channel;
                const int offset00 = source_x0 * 3 + source_channel;
                const int offset01 = source_x1 * 3 + source_channel;
                const float top = linearInterpolateU8DerivedF32(
                    static_cast<float>(source_row0[offset00]),
                    static_cast<float>(source_row0[offset01]),
                    weight_x);
                const float bottom = linearInterpolateU8DerivedF32(
                    static_cast<float>(source_row1[offset00]),
                    static_cast<float>(source_row1[offset01]),
                    weight_x);
                const uchar resized_value = saturate_cast<uchar>(
                    linearInterpolateU8DerivedF32(
                        top,
                        bottom,
                        geometry.wy[static_cast<std::size_t>(y)]));
                const int parameter =
                    parameters.count == 1 ? 0 : channel;
                target_data[
                    (static_cast<std::size_t>(channel) * rows + y) *
                        cols + x] =
                    (static_cast<float>(resized_value) -
                     parameters.mean[
                         static_cast<std::size_t>(parameter)]) /
                    parameters.stddev[
                        static_cast<std::size_t>(parameter)];
            }
        }
    }
    return PipelineStatus();
}

#else

inline PipelineStatus executeNeonModelInputFused(
    const PipelinePlanImpl&,
    const PipelineExecutionGroup& group,
    const Mat&,
    Mat&)
{
    return PipelineStatus::failure(
        PipelineStatusCode::Unsupported,
        static_cast<int>(group.semantic_begin),
        "pipeline NEON model-input kernel was not compiled");
}

inline PipelineStatus executeNeonLinearX2ModelInputFused(
    const PipelinePlanImpl&,
    const PipelineExecutionGroup& group,
    const Mat&,
    Mat&)
{
    return PipelineStatus::failure(
        PipelineStatusCode::Unsupported,
        static_cast<int>(group.semantic_begin),
        "pipeline exact-2x NEON model-input kernel was not compiled");
}

inline PipelineStatus executeNeonLinearX3ModelInputFused(
    const PipelinePlanImpl&,
    const PipelineExecutionGroup& group,
    const Mat&,
    Mat&)
{
    return PipelineStatus::failure(
        PipelineStatusCode::Unsupported,
        static_cast<int>(group.semantic_begin),
        "pipeline exact-3x NEON model-input kernel was not compiled");
}

#endif

}  // namespace detail
}  // namespace cvh

#endif  // CVH_PIPELINE_DETAIL_NEON_MODEL_INPUT_FUSED_HPP
