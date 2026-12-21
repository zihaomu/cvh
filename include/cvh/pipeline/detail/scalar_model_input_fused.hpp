#ifndef CVH_PIPELINE_DETAIL_SCALAR_MODEL_INPUT_FUSED_HPP
#define CVH_PIPELINE_DETAIL_SCALAR_MODEL_INPUT_FUSED_HPP

#include "ir.hpp"
#include "avx2_model_input_fused.hpp"
#include "neon_model_input_fused.hpp"
#include "linear_interpolation.hpp"
#include "../../core/mat.h"
#include "../../core/saturate.h"

#include <algorithm>
#include <cstddef>

namespace cvh {
namespace detail {

template<bool UseAvx2 = false, bool UseNeonChannels = false>
inline PipelineStatus executePackedModelInputFused(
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
    if (layout.operation.kind != PipelineOperationKind::Layout ||
        group.semantic_end != index + 1)
    {
        return PipelineStatus::failure(
            PipelineStatusCode::InternalError,
            static_cast<int>(group.semantic_begin),
            "invalid scalar model-input fusion group");
    }

    const int rows = geometry.output.image.height;
    const int cols = geometry.output.image.width;
    const bool letterbox =
        geometry.operation.kind == PipelineOperationKind::Letterbox;
    const bool nearest =
        (letterbox
             ? geometry.operation.letterbox.interpolation
             : geometry.operation.resize.interpolation) == INTER_NEAREST;
    const Color source_color = plan.input.image.color;
    const Color output_color = color == nullptr
        ? source_color
        : color->operation.color.target;
    const bool swap_channels = source_color != output_color;
    const PipelineNormalizeOperation& parameters =
        normalize.operation.normalize;
    float* target_data = reinterpret_cast<float*>(target.data);
    float normalized_lut[3][256];
    for (int channel = 0; channel < 3; ++channel)
    {
        const int parameter = parameters.count == 1 ? 0 : channel;
        for (int value = 0; value < 256; ++value)
        {
            normalized_lut[channel][value] =
                (static_cast<float>(value) -
                 parameters.mean[static_cast<std::size_t>(parameter)]) /
                parameters.stddev[static_cast<std::size_t>(parameter)];
        }
    }

#if CVH_DETAIL_HAVE_AVX2_KERNEL
    const auto vector_prefix = [&](const uchar* row0, const uchar* row1, float wy, int y) {
        const bool nchw = layout.operation.layout.target == Layout::NCHW;
        if (group.model_input_kernel == PipelineModelInputKernelKind::NearestX2NchwAvx2)
            return nearestX2RowAvx2(geometry, row0, swap_channels, parameters, target_data, y);
        if (group.model_input_kernel == PipelineModelInputKernelKind::LinearNchwAvx2Pairs)
            return linearPairsRowAvx2(geometry, row0, row1, wy, swap_channels, parameters, target_data, y);
        return nearest
            ? packedF32RowAvx2<true>(geometry, row0, row1, wy, swap_channels,
                                     normalized_lut, target_data, y, nchw)
            : packedF32RowAvx2<false>(geometry, row0, row1, wy, swap_channels,
                                      normalized_lut, target_data, y, nchw);
    };
#endif
    if (!letterbox)
    {
        for (int y = 0; y < rows; ++y)
        {
            const int source_y0 =
                geometry.y0[static_cast<std::size_t>(y)];
            const uchar* source_row0 = source.data +
                static_cast<std::size_t>(source_y0) * source.step(0);
            const int source_y1 = nearest
                ? source_y0
                : geometry.y1[static_cast<std::size_t>(y)];
            const uchar* source_row1 = source.data +
                static_cast<std::size_t>(source_y1) * source.step(0);
            const float weight_y = nearest
                ? 0.0f
                : geometry.wy[static_cast<std::size_t>(y)];
            int x = 0;
#if CVH_DETAIL_HAVE_AVX2_KERNEL
            if constexpr (UseAvx2)
                x = vector_prefix(source_row0, source_row1, weight_y, y);
#endif
#if CVH_DETAIL_HAVE_NEON_KERNEL
            if constexpr (UseNeonChannels)
                x = linearChannelsRowNeon(geometry, source_row0, source_row1, weight_y,
                                          swap_channels, parameters, target_data, y);
#endif
            for (; x < cols; ++x)
            {
                const int source_x0 =
                    geometry.x0[static_cast<std::size_t>(x)];
                const int source_x1 = nearest
                    ? source_x0
                    : geometry.x1[static_cast<std::size_t>(x)];
                const float weight_x = nearest
                    ? 0.0f
                    : geometry.wx[static_cast<std::size_t>(x)];
                for (int channel = 0; channel < 3; ++channel)
                {
                    const int source_channel = swap_channels
                        ? 2 - channel
                        : channel;
                    uchar resized_value = source_row0[
                        source_x0 * 3 + source_channel];
                    if (!nearest)
                    {
                        const int offset00 =
                            source_x0 * 3 + source_channel;
                        const int offset01 =
                            source_x1 * 3 + source_channel;
                        const float top = linearInterpolateU8DerivedF32(
                            static_cast<float>(source_row0[offset00]),
                            static_cast<float>(source_row0[offset01]),
                            weight_x);
                        const float bottom = linearInterpolateU8DerivedF32(
                            static_cast<float>(source_row1[offset00]),
                            static_cast<float>(source_row1[offset01]),
                            weight_x);
                        resized_value = saturate_cast<uchar>(
                            linearInterpolateU8DerivedF32(
                                top, bottom, weight_y));
                    }
                    const float normalized =
                        normalized_lut[channel][resized_value];
                    const std::size_t output_index =
                        layout.operation.layout.target == Layout::NCHW
                        ? (static_cast<std::size_t>(channel) * rows + y) *
                                  cols +
                              x
                        : (static_cast<std::size_t>(y) * cols + x) * 3 +
                              channel;
                    target_data[output_index] = normalized;
                }
            }
        }
        return PipelineStatus();
    }

    const auto& op = geometry.operation.letterbox;
    float padding[3];
    for (int c = 0; c < 3; ++c)
    {
        const uchar value = saturate_cast<uchar>(op.pad_value[op.pad_count == 1 ? 0 : c]);
        padding[c] = normalized_lut[c][value];
    }
    const bool nchw = layout.operation.layout.target == Layout::NCHW;
    const int top = geometry.transform.pad_top;
    const int bottom = top + geometry.transform.resized_height;
    if (nchw)
    {
        // All rows above and below the content are contiguous within each plane.
        for (int c = 0; c < 3; ++c)
        {
            float* plane = target_data + static_cast<std::size_t>(c) * rows * cols;
            std::fill_n(plane, static_cast<std::size_t>(top) * cols, padding[c]);
            std::fill(plane + static_cast<std::size_t>(bottom) * cols,
                      plane + static_cast<std::size_t>(rows) * cols, padding[c]);
        }
    }
    for (int y = nchw ? top : 0; y < (nchw ? bottom : rows); ++y)
    {
        const int geometry_y = y - geometry.transform.pad_top;
        if (geometry_y < 0 || geometry_y >= geometry.transform.resized_height)
        {
            float* row = target_data + static_cast<std::size_t>(y) * cols * 3;
            for (int x = 0; x < cols; ++x, row += 3)
                std::copy_n(padding, 3, row);
            continue;
        }
        const int source_y0 = geometry.y0[static_cast<std::size_t>(geometry_y)];
        const uchar* source_row0 = source.data +
            static_cast<std::size_t>(source_y0) * source.step(0);
        const int source_y1 = nearest
            ? source_y0
            : geometry.y1[static_cast<std::size_t>(geometry_y)];
        const uchar* source_row1 = source.data +
            static_cast<std::size_t>(source_y1) * source.step(0);
        const float weight_y = nearest
            ? 0.0f
            : geometry.wy[static_cast<std::size_t>(geometry_y)];

        int x = 0;
#if CVH_DETAIL_HAVE_AVX2_KERNEL
        if constexpr (UseAvx2)
            x = vector_prefix(source_row0, source_row1, weight_y, y);
#endif
        for (; x < cols; ++x)
        {
            const int geometry_x = x - geometry.transform.pad_left;
            const bool padded = geometry_x < 0 || geometry_x >= geometry.transform.resized_width;
            const int source_x0 = padded
                ? 0
                : geometry.x0[static_cast<std::size_t>(geometry_x)];
            const int source_x1 = nearest || padded
                ? source_x0
                : geometry.x1[static_cast<std::size_t>(geometry_x)];
            const float weight_x = nearest || padded
                ? 0.0f
                : geometry.wx[static_cast<std::size_t>(geometry_x)];

            for (int channel = 0; channel < 3; ++channel)
            {
                const int source_channel = swap_channels
                    ? 2 - channel
                    : channel;
                uchar resized_value = 0;
                if (!padded)
                {
                    resized_value = source_row0[
                        source_x0 * 3 + source_channel];
                    if (!nearest)
                    {
                        const int offset00 =
                            source_x0 * 3 + source_channel;
                        const int offset01 =
                            source_x1 * 3 + source_channel;
                        const float top = linearInterpolateU8DerivedF32(
                            static_cast<float>(source_row0[offset00]),
                            static_cast<float>(source_row0[offset01]),
                            weight_x);
                        const float bottom = linearInterpolateU8DerivedF32(
                            static_cast<float>(source_row1[offset00]),
                            static_cast<float>(source_row1[offset01]),
                            weight_x);
                        resized_value = saturate_cast<uchar>(
                            linearInterpolateU8DerivedF32(
                                top, bottom, weight_y));
                    }
                }

                const float normalized = padded ? padding[channel]
                                                : normalized_lut[channel][resized_value];
                const std::size_t output_index =
                    layout.operation.layout.target == Layout::NCHW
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

}  // namespace detail
}  // namespace cvh

#endif  // CVH_PIPELINE_DETAIL_SCALAR_MODEL_INPUT_FUSED_HPP
