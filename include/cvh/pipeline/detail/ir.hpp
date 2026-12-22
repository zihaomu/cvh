#ifndef CVH_PIPELINE_DETAIL_IR_HPP
#define CVH_PIPELINE_DETAIL_IR_HPP

#include "../info.h"
#include "../operations.h"
#include "../types.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cvh {
namespace detail {

struct PipelinePlannedStage
{
    PipelineOperation operation{};
    PipelineDataDescriptor input{};
    PipelineDataDescriptor output{};
    std::vector<int> x0;
    std::vector<int> x1;
    std::vector<int> y0;
    std::vector<int> y1;
    std::vector<float> wx;
    std::vector<float> wy;
    PipelineTransform transform{};
};

enum class PipelineModelInputKernelKind : std::uint8_t
{
    Scalar,
    NearestX2NchwNeon,
    LinearX2NchwNeonLd3Uaddlp,
    LinearX2NhwcNeonLd3Uaddlp,
    LinearX3NchwNeonTbl3,
    PackedF32Avx2,
    LinearNchwNeonChannels,
    LinearNchwAvx2Pairs,
    NearestX2NchwAvx2,
};

inline const char* pipelineModelInputKernelName(
    PipelineModelInputKernelKind kind)
{
    switch (kind)
    {
    case PipelineModelInputKernelKind::Scalar:
        return "packed-f32-scalar";
    case PipelineModelInputKernelKind::NearestX2NchwNeon:
        return "packed-f32-nearest-x2-nchw-neon";
    case PipelineModelInputKernelKind::LinearX2NchwNeonLd3Uaddlp:
        return "packed-f32-linear-x2-nchw-neon-ld3-uaddlp";
    case PipelineModelInputKernelKind::LinearX2NhwcNeonLd3Uaddlp:
        return "packed-f32-linear-x2-nhwc-neon-ld3-uaddlp";
    case PipelineModelInputKernelKind::LinearX3NchwNeonTbl3:
        return "packed-f32-linear-x3-nchw-neon-tbl3";
    case PipelineModelInputKernelKind::LinearNchwNeonChannels:
        return "packed-f32-linear-nchw-neon-channels";
    case PipelineModelInputKernelKind::LinearNchwAvx2Pairs:
        return "packed-f32-linear-nchw-avx2-pairs";
    case PipelineModelInputKernelKind::NearestX2NchwAvx2:
        return "packed-f32-nearest-x2-nchw-avx2";
    case PipelineModelInputKernelKind::PackedF32Avx2:
        return "packed-f32-avx2-gather";
    }
    return "packed-f32-unknown";
}

enum class PipelineExecutionGroupKind
{
    Copy,
    StagedStage,
    ModelInputFused,
    YuvModelInputFused,
    QuantizedModelInputFused,
    YuvQuantizedModelInputFused,
};

struct PipelineExecutionGroup
{
    PipelineExecutionGroupKind kind =
        PipelineExecutionGroupKind::StagedStage;
    std::size_t semantic_begin = 0;
    std::size_t semantic_end = 0;
    PipelineDataDescriptor input{};
    PipelineDataDescriptor output{};
    PipelineExecutionClass execution_class =
        PipelineExecutionClass::Direct;
    PipelineRoute candidate_route = PipelineRoute::Scalar;
    const char* candidate_kernel = "scalar";
    PipelineModelInputKernelKind model_input_kernel =
        PipelineModelInputKernelKind::Scalar;
    int workspace_slot = -1;
    std::size_t workspace_offset = 0;
    std::size_t workspace_bytes = 0;
};

struct PipelinePlanImpl
{
    PipelineDataDescriptor input{};
    PipelineDataDescriptor output{};
    std::vector<PipelinePlannedStage> stages;
    std::vector<PipelineExecutionGroup> execution_groups;
    PipelineInfo info{};
    PipelineTransform transform{};
    bool require_no_full_frame_intermediate = false;
    bool require_single_execution_group = false;
};

}  // namespace detail
}  // namespace cvh

#endif  // CVH_PIPELINE_DETAIL_IR_HPP
