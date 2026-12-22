#include "cvh/pipeline/detail/planner.hpp"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>

namespace {

cvh::detail::PipelinePlannedStage makeLinearResizeStage(int input, int output)
{
    cvh::detail::PipelinePlannedStage stage;
    stage.operation.kind = cvh::PipelineOperationKind::Resize;
    stage.operation.resize.width = output;
    stage.operation.resize.height = 17;
    stage.operation.resize.interpolation = cvh::INTER_LINEAR;
    stage.input = cvh::PipelineDataDescriptor(cvh::imageDesc(input, 32, cvh::PixelFormat::BGR8));
    stage.output = cvh::PipelineDataDescriptor(cvh::imageDesc(output, 17, cvh::PixelFormat::BGR8));
    cvh::detail::prepareResizeTables(stage);
    return stage;
}

void checkLinearPlan(int input, int output, int ratio)
{
    using namespace cvh::detail;
    const auto stage = makeLinearResizeStage(input, output);
    EXPECT_EQ(hasExactLinearTaps(stage, 2), ratio == 2);
    EXPECT_EQ(hasExactLinearTaps(stage, 3), ratio == 3);
    ASSERT_EQ(stage.x0.size(), static_cast<std::size_t>(output));
    ASSERT_EQ(stage.x1.size(), stage.x0.size());
    ASSERT_EQ(stage.wx.size(), stage.x0.size());
    const float scale = static_cast<float>(input) / output;
    for (int x = 0; x < output; ++x)
    {
        const float pos = (x + 0.5f) * scale - 0.5f;
        const int first = static_cast<int>(std::floor(pos));
        EXPECT_EQ(stage.x0[x], first);
        EXPECT_EQ(stage.x1[x], std::min(first + 1, input - 1));
        EXPECT_FLOAT_EQ(stage.wx[x], pos - first);
    }
    if (ratio)
        for (int x = 0; x <= output - 16; x += 16)
            EXPECT_LE((x + 16) * ratio, input);

    PipelinePlanImpl plan;
    plan.stages.push_back(stage);
    EXPECT_EQ(preparedTableBytes(plan), (output + 17) * (2 * sizeof(int) + sizeof(float)));
}

TEST(PipelineLinearBlockPlanTest, exact_three_to_one_matches_resize_tables)
{
    checkLinearPlan(1920, 640, 3);
    auto stage = makeLinearResizeStage(1920, 640);
    ++stage.x0[100];
    EXPECT_FALSE(cvh::detail::hasExactLinearTaps(stage, 3));
}

TEST(PipelineLinearBlockPlanTest, small_exact_three_to_one_preserves_divide_coordinates)
{
    checkLinearPlan(21, 7, 0);
}

TEST(PipelineLinearBlockPlanTest, exact_two_to_one_matches_resize_tables)
{
    checkLinearPlan(1280, 640, 2);
    auto stage = makeLinearResizeStage(1280, 640);
    stage.wx.back() = 0.f;
    EXPECT_FALSE(cvh::detail::hasExactLinearTaps(stage, 2));
}

TEST(PipelineLinearBlockPlanTest, general_ratio_matches_resize_tables)
{
    checkLinearPlan(640, 224, 0);
}

TEST(PipelineLinearBlockPlanTest, neighboring_ratios_do_not_specialize)
{
    checkLinearPlan(1919, 640, 0);
    checkLinearPlan(1281, 640, 0);
}

TEST(PipelineLinearBlockPlanTest, short_width_and_odd_tail_are_scalar)
{
    checkLinearPlan(45, 15, 0);
    checkLinearPlan(34, 17, 2);
    checkLinearPlan(51, 17, 3);
    checkLinearPlan(65, 31, 0);
}

}  // namespace
