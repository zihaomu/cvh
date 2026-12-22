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

template<PipelineRoute Backend = PipelineRoute::Scalar>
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
            "invalid packed model-input fusion group");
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
    const bool nchw = layout.operation.layout.target == Layout::NCHW;
    const int top = letterbox ? geometry.transform.pad_top : 0;
    const int left = letterbox ? geometry.transform.pad_left : 0;
    const int width = letterbox ? geometry.transform.resized_width : cols;
    const int height = letterbox ? geometry.transform.resized_height : rows;
    const auto plane = static_cast<std::size_t>(rows) * cols;
    float padding[3] = {};
    const auto fill = [&](std::size_t start, std::size_t end) {
        if (start == end)
            return;
        if (nchw)
        {
            for (int c = 0; c < 3; ++c)
                std::fill(target_data + plane * c + start, target_data + plane * c + end, padding[c]);
        }
        else
        {
            for (auto i = start; i < end; ++i)
                std::copy_n(padding, 3, target_data + i * 3);
        }
    };
    if (letterbox)
    {
        const auto& op = geometry.operation.letterbox;
        for (int c = 0; c < 3; ++c)
            padding[c] = normalized_lut[c][saturate_cast<uchar>(op.pad_value[op.pad_count == 1 ? 0 : c])];
        fill(0, static_cast<std::size_t>(top) * cols);
        fill(static_cast<std::size_t>(top + height) * cols, plane);
    }

    // All backends consume the same prepared coordinates, padding and scalar tail.
    const auto step = source.step(0);
    for (int j = 0; j < height; ++j)
    {
        const int y = top + j;
        const auto start = static_cast<std::size_t>(y) * cols;
        fill(start, start + left);
        fill(start + left + width, start + cols);
        const auto* row0 = source.data + step * geometry.y0[j];
        const auto* row1 = nearest ? row0 : source.data + step * geometry.y1[j];
        const float wy = nearest ? 0.f : geometry.wy[j];
        int x = 0;
#if CVH_DETAIL_HAVE_AVX2_KERNEL
        if constexpr (Backend == PipelineRoute::Avx2)
            x = vector_prefix(row0, row1, wy, y);
#endif
#if CVH_DETAIL_HAVE_NEON_KERNEL
        if constexpr (Backend == PipelineRoute::Neon)
        {
            using Kernel = PipelineModelInputKernelKind;
            if (group.model_input_kernel == Kernel::NearestX2NchwNeon)
                x = nearestX2RowNeon(geometry, row0, swap_channels, parameters, target_data, y, width, left);
            else if (group.model_input_kernel == Kernel::LinearNchwNeonChannels)
                x = linearChannelsRowNeon(geometry, row0, row1, wy, swap_channels, parameters, target_data, y);
            else if (group.model_input_kernel == Kernel::LinearX3NchwNeonTbl3)
                x = linearExactRowNeon<3, true>(geometry, row0, row1, wy, swap_channels, parameters, target_data, y);
            else if (nchw)
                x = linearExactRowNeon<2, true>(geometry, row0, row1, wy, swap_channels, parameters, target_data, y);
            else
                x = linearExactRowNeon<2, false>(geometry, row0, row1, wy, swap_channels, parameters, target_data, y);
        }
#endif
        for (; x < width; ++x)
        {
            const auto x0 = static_cast<std::size_t>(geometry.x0[x]) * 3;
            const auto x1 = nearest ? x0 : static_cast<std::size_t>(geometry.x1[x]) * 3;
            const float wx = nearest ? 0.f : geometry.wx[x];
            const auto index = start + left + x;
            for (int c = 0; c < 3; ++c)
            {
                const int src = swap_channels ? 2 - c : c;
                uchar value = row0[x0 + src];
                if (!nearest)
                {
                    const float a = linearInterpolateU8DerivedF32(value, row0[x1 + src], wx);
                    const float b = linearInterpolateU8DerivedF32(row1[x0 + src], row1[x1 + src], wx);
                    value = saturate_cast<uchar>(linearInterpolateU8DerivedF32(a, b, wy));
                }
                target_data[nchw ? c * plane + index : index * 3 + c] = normalized_lut[c][value];
            }
        }
    }
    return PipelineStatus();
}

}  // namespace detail
}  // namespace cvh

#endif  // CVH_PIPELINE_DETAIL_SCALAR_MODEL_INPUT_FUSED_HPP
