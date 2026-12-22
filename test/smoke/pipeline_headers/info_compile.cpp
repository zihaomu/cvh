#include "cvh/pipeline/info.h"

int cvh_pipeline_info_header_compile()
{
    return cvh::PipelineInfo().allocations_per_run +
        static_cast<int>(cvh::PipelineInfo().prepared_table_bytes) +
        (cvh::PipelineInfo().candidate_kernel == nullptr ? 0 : 1) +
        (cvh::PipelineRunInfo().actual_kernel == nullptr ? 0 : 1);
}
