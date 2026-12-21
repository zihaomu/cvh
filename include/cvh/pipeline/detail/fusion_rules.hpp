#ifndef CVH_PIPELINE_DETAIL_FUSION_RULES_HPP
#define CVH_PIPELINE_DETAIL_FUSION_RULES_HPP

#include "ir.hpp"
#include "../../core/detail/cpu_features.hpp"

namespace cvh {
namespace detail {

inline bool isModelInputGeometry(const PipelinePlannedStage& stage)
{
    const int interpolation =
        stage.operation.kind == PipelineOperationKind::Resize
        ? stage.operation.resize.interpolation
        : stage.operation.kind == PipelineOperationKind::Letterbox
            ? stage.operation.letterbox.interpolation
            : -1;
    return interpolation == INTER_NEAREST || interpolation == INTER_LINEAR;
}

// Called only for a validated packed F32 fusion. Require at least eight
// vector blocks per row and full-width content for padded output.
inline bool isPackedF32Avx2Candidate(const PipelinePlanImpl& plan)
{
    const auto& geometry = plan.stages[plan.stages.size() == 4 ? 1 : 0];
    const int width = plan.input.image.width;
    return width >= 2 && width <= 0x7fffffff / 3 &&
           geometry.output.image.width >= 64 &&
           (geometry.operation.kind != PipelineOperationKind::Letterbox ||
            (geometry.transform.pad_left == 0 &&
             geometry.transform.resized_width == geometry.output.image.width &&
             geometry.transform.resized_height > 0));
}

inline bool isPackedF32ModelInputFusion(
    const PipelinePlanImpl& plan)
{
    const bool has_color = plan.stages.size() == 4;
    if ((!has_color && plan.stages.size() != 3) ||
        plan.input.kind != PipelineDataKind::Image ||
        plan.input.image.data_type != PipelineDataType::U8 ||
        (plan.input.image.pixel_format != PixelFormat::BGR8 &&
         plan.input.image.pixel_format != PixelFormat::RGB8) ||
        plan.input.image.plane_count != 1)
    {
        return false;
    }

    std::size_t index = 0;
    if (has_color)
    {
        const PipelinePlannedStage& color = plan.stages[index++];
        if (color.operation.kind != PipelineOperationKind::Color ||
            (color.operation.color.target != Color::BGR &&
             color.operation.color.target != Color::RGB))
        {
            return false;
        }
    }

    const PipelinePlannedStage& geometry = plan.stages[index++];
    const PipelinePlannedStage& normalize = plan.stages[index++];
    const PipelinePlannedStage& layout = plan.stages[index];
    if (!isModelInputGeometry(geometry) ||
        normalize.operation.kind != PipelineOperationKind::Normalize ||
        layout.operation.kind != PipelineOperationKind::Layout ||
        normalize.output.kind != PipelineDataKind::Image ||
        normalize.output.image.data_type != PipelineDataType::F32 ||
        plan.output.kind != PipelineDataKind::Tensor ||
        plan.output.tensor.data_type != PipelineDataType::F32 ||
        (plan.output.tensor.layout != Layout::NCHW &&
         plan.output.tensor.layout != Layout::NHWC))
    {
        return false;
    }
    return pipelineColorChannels(geometry.input.image.color) == 3 &&
           pipelineColorChannels(geometry.output.image.color) == 3;
}

// A fractional horizontal reduction between 2x and 3x fits sixteen
// adjacent output samples (both taps) into a 48-pixel source window.
inline bool isLinearChannelReduction(const PipelinePlanImpl& plan)
{
    const auto& g = plan.stages[plan.stages.size() == 4 ? 1 : 0];
    const int width = g.input.image.width;
    const int cols = g.output.image.width;
    if (plan.output.tensor.layout != Layout::NCHW ||
        g.operation.kind != PipelineOperationKind::Resize ||
        g.operation.resize.interpolation != INTER_LINEAR ||
        cols < 64 || width > 0x7fffffff / 3 ||
        width <= 2LL * cols || width >= 3LL * cols)
        return false;
    for (int x = 0; x < cols; ++x)
    {
        if (g.x1[x] != g.x0[x] + 1 ||
            (x && (g.x0[x] < g.x0[x - 1] || g.x0[x] - g.x0[x - 1] > 3)))
            return false;
    }
    return true;
}

inline bool isPackedF32NeonCandidate(const PipelinePlanImpl& plan)
{
#if CVH_DETAIL_HAVE_NEON_KERNEL
    if (!isPackedF32ModelInputFusion(plan))
    {
        return false;
    }
    std::size_t index = plan.stages.size() == 4 ? 1 : 0;
    const PipelinePlannedStage& geometry = plan.stages[index];
    const bool resize =
        geometry.operation.kind == PipelineOperationKind::Resize;
    const bool letterbox =
        geometry.operation.kind == PipelineOperationKind::Letterbox;
    const int interpolation = resize
        ? geometry.operation.resize.interpolation
        : letterbox
            ? geometry.operation.letterbox.interpolation
            : -1;
    const int content_width = letterbox
        ? geometry.transform.resized_width
        : geometry.output.image.width;
    const int content_height = letterbox
        ? geometry.transform.resized_height
        : geometry.output.image.height;
    return (resize || letterbox) &&
           interpolation == INTER_NEAREST &&
           plan.output.tensor.layout == Layout::NCHW &&
           static_cast<std::int64_t>(geometry.input.image.width) ==
               static_cast<std::int64_t>(content_width) * 2 &&
           content_width >= 8 &&
           static_cast<std::size_t>(content_width) *
                   static_cast<std::size_t>(content_height) >=
               256;
#else
    (void)plan;
    return false;
#endif
}

inline bool isPackedF32LinearX3NeonCandidate(
    const PipelinePlanImpl& plan)
{
#if CVH_DETAIL_HAVE_NEON_KERNEL
    if (!isPackedF32ModelInputFusion(plan) ||
        plan.output.tensor.layout != Layout::NCHW)
    {
        return false;
    }
    const std::size_t geometry_index =
        plan.stages.size() == 4 ? 1 : 0;
    const PipelinePlannedStage& geometry =
        plan.stages[geometry_index];
    const int vector_output_pixels =
        geometry.linear.vector_output_pixels;
    if (geometry.operation.kind != PipelineOperationKind::Resize ||
        geometry.operation.resize.interpolation != INTER_LINEAR ||
        geometry.linear.kind != PipelineLinearBlockKind::C3Exact3x ||
        vector_output_pixels < 16 || vector_output_pixels % 16 != 0)
    {
        return false;
    }
    const std::size_t expected_blocks =
        static_cast<std::size_t>(vector_output_pixels / 16) * 3;
    const std::size_t source_row_bytes =
        static_cast<std::size_t>(geometry.input.image.width) * 3;
    constexpr std::size_t kLoadBytes = 48;
    if (geometry.linear.blocks.size() != expected_blocks ||
        source_row_bytes < kLoadBytes)
    {
        return false;
    }
    for (std::size_t block_index = 0;
         block_index < expected_blocks;
         ++block_index)
    {
        const PipelineLinearBlockDescriptor& block =
            geometry.linear.blocks[block_index];
        const std::size_t tile_index = block_index / 3;
        const std::size_t part = block_index % 3;
        if (block.output_element_base != tile_index * 48 + part * 16 ||
            block.valid_elements != kPipelineLinearBlockLanes ||
            block.load_vector_count != 3 ||
            block.source_byte_base > source_row_bytes - kLoadBytes)
        {
            return false;
        }
        for (std::uint8_t table_index : block.left_indices)
        {
            if (table_index >= kLoadBytes)
            {
                return false;
            }
        }
    }
    return true;
#else
    (void)plan;
    return false;
#endif
}

inline bool isPackedF32LinearX2NeonCandidate(
    const PipelinePlanImpl& plan)
{
#if CVH_DETAIL_HAVE_NEON_KERNEL
    if (!isPackedF32ModelInputFusion(plan) ||
        (plan.output.tensor.layout != Layout::NCHW &&
         plan.output.tensor.layout != Layout::NHWC))
    {
        return false;
    }
    const std::size_t geometry_index =
        plan.stages.size() == 4 ? 1 : 0;
    const PipelinePlannedStage& geometry =
        plan.stages[geometry_index];
    const int output_width = geometry.output.image.width;
    const int vector_output_pixels =
        geometry.linear.vector_output_pixels;
    if (geometry.operation.kind != PipelineOperationKind::Resize ||
        geometry.operation.resize.interpolation != INTER_LINEAR ||
        geometry.linear.kind != PipelineLinearBlockKind::C3Exact2x ||
        static_cast<std::int64_t>(geometry.input.image.width) !=
            static_cast<std::int64_t>(output_width) * 2 ||
        vector_output_pixels < 16 || vector_output_pixels % 16 != 0 ||
        vector_output_pixels != output_width / 16 * 16 ||
        geometry.linear.blocks.size() !=
            static_cast<std::size_t>(vector_output_pixels / 16) * 3 ||
        geometry.wx.size() != static_cast<std::size_t>(output_width))
    {
        return false;
    }
    for (float weight_x : geometry.wx)
    {
        if (weight_x != 0.5f)
        {
            return false;
        }
    }
    return true;
#else
    (void)plan;
    return false;
#endif
}

inline bool isYuvF32ModelInputFusion(const PipelinePlanImpl& plan)
{
    if (plan.stages.size() != 4 ||
        plan.input.kind != PipelineDataKind::Image ||
        plan.input.image.data_type != PipelineDataType::U8 ||
        plan.input.image.color != Color::YUV ||
        plan.input.image.plane_count != 2 ||
        (plan.input.image.pixel_format != PixelFormat::NV12 &&
         plan.input.image.pixel_format != PixelFormat::NV21))
    {
        return false;
    }
    const PipelinePlannedStage& color = plan.stages[0];
    const PipelinePlannedStage& geometry = plan.stages[1];
    const PipelinePlannedStage& normalize = plan.stages[2];
    const PipelinePlannedStage& layout = plan.stages[3];
    return color.operation.kind == PipelineOperationKind::Color &&
           (color.operation.color.target == Color::BGR ||
            color.operation.color.target == Color::RGB) &&
           isModelInputGeometry(geometry) &&
           normalize.operation.kind == PipelineOperationKind::Normalize &&
           layout.operation.kind == PipelineOperationKind::Layout &&
           normalize.output.kind == PipelineDataKind::Image &&
           normalize.output.image.data_type == PipelineDataType::F32 &&
           plan.output.kind == PipelineDataKind::Tensor &&
           plan.output.tensor.data_type == PipelineDataType::F32 &&
           (plan.output.tensor.layout == Layout::NCHW ||
            plan.output.tensor.layout == Layout::NHWC);
}

inline bool isPackedQuantizedModelInputFusion(
    const PipelinePlanImpl& plan)
{
    const bool has_color = plan.stages.size() == 5;
    if ((!has_color && plan.stages.size() != 4) ||
        plan.input.kind != PipelineDataKind::Image ||
        plan.input.image.data_type != PipelineDataType::U8 ||
        (plan.input.image.pixel_format != PixelFormat::BGR8 &&
         plan.input.image.pixel_format != PixelFormat::RGB8) ||
        plan.input.image.plane_count != 1)
    {
        return false;
    }
    std::size_t index = 0;
    if (has_color)
    {
        const PipelinePlannedStage& color = plan.stages[index++];
        if (color.operation.kind != PipelineOperationKind::Color ||
            (color.operation.color.target != Color::BGR &&
             color.operation.color.target != Color::RGB))
        {
            return false;
        }
    }
    const PipelinePlannedStage& geometry = plan.stages[index++];
    const PipelinePlannedStage& normalize = plan.stages[index++];
    const PipelinePlannedStage& quantize = plan.stages[index++];
    const PipelinePlannedStage& layout = plan.stages[index];
    return isModelInputGeometry(geometry) &&
           normalize.operation.kind == PipelineOperationKind::Normalize &&
           normalize.output.kind == PipelineDataKind::Image &&
           normalize.output.image.data_type == PipelineDataType::F32 &&
           quantize.operation.kind == PipelineOperationKind::Quantize &&
           (quantize.output.image.data_type == PipelineDataType::U8 ||
            quantize.output.image.data_type == PipelineDataType::S8) &&
           layout.operation.kind == PipelineOperationKind::Layout &&
           plan.output.kind == PipelineDataKind::Tensor &&
           plan.output.tensor.data_type == quantize.output.image.data_type &&
           (plan.output.tensor.layout == Layout::NCHW ||
            plan.output.tensor.layout == Layout::NHWC) &&
           pipelineColorChannels(geometry.input.image.color) == 3;
}

inline bool isYuvQuantizedModelInputFusion(
    const PipelinePlanImpl& plan)
{
    if (plan.stages.size() != 5 ||
        plan.input.kind != PipelineDataKind::Image ||
        plan.input.image.data_type != PipelineDataType::U8 ||
        plan.input.image.color != Color::YUV ||
        plan.input.image.plane_count != 2 ||
        (plan.input.image.pixel_format != PixelFormat::NV12 &&
         plan.input.image.pixel_format != PixelFormat::NV21))
    {
        return false;
    }
    const PipelinePlannedStage& color = plan.stages[0];
    const PipelinePlannedStage& geometry = plan.stages[1];
    const PipelinePlannedStage& normalize = plan.stages[2];
    const PipelinePlannedStage& quantize = plan.stages[3];
    const PipelinePlannedStage& layout = plan.stages[4];
    return color.operation.kind == PipelineOperationKind::Color &&
           (color.operation.color.target == Color::BGR ||
            color.operation.color.target == Color::RGB) &&
           isModelInputGeometry(geometry) &&
           normalize.operation.kind == PipelineOperationKind::Normalize &&
           normalize.output.image.data_type == PipelineDataType::F32 &&
           quantize.operation.kind == PipelineOperationKind::Quantize &&
           (quantize.output.image.data_type == PipelineDataType::U8 ||
            quantize.output.image.data_type == PipelineDataType::S8) &&
           layout.operation.kind == PipelineOperationKind::Layout &&
           plan.output.kind == PipelineDataKind::Tensor &&
           plan.output.tensor.data_type == quantize.output.image.data_type &&
           (plan.output.tensor.layout == Layout::NCHW ||
            plan.output.tensor.layout == Layout::NHWC);
}

}  // namespace detail
}  // namespace cvh

#endif  // CVH_PIPELINE_DETAIL_FUSION_RULES_HPP
