#include "cvh/pipeline/operations.h"

static_assert(cvh::INTER_NEAREST == 0 && static_cast<int>(cvh::Interpolation::Nearest) == 0);
static_assert(cvh::INTER_LINEAR == 1 && static_cast<int>(cvh::Interpolation::Linear) == 1);

int cvh_pipeline_operations_header_compile()
{
    cvh::PipelineOperation operation;
    operation.kind = cvh::PipelineOperationKind::Letterbox;
    operation.letterbox.pad_count = 1;
    return operation.letterbox.pad_count == 1 ? 0 : 1;
}
