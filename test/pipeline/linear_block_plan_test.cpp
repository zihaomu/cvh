#include "cvh/pipeline/detail/planner.hpp"
#include "gtest/gtest.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace {

cvh::detail::PipelinePlannedStage makeLinearResizeStage(
    int source_width,
    int target_width)
{
    constexpr int kSourceHeight = 32;
    constexpr int kTargetHeight = 17;

    cvh::detail::PipelinePlannedStage stage;
    stage.operation.kind = cvh::PipelineOperationKind::Resize;
    stage.operation.resize.width = target_width;
    stage.operation.resize.height = kTargetHeight;
    stage.operation.resize.interpolation = cvh::INTER_LINEAR;
    stage.input = cvh::PipelineDataDescriptor(
        cvh::imageDesc(
            source_width,
            kSourceHeight,
            cvh::PixelFormat::BGR8));
    stage.output = cvh::PipelineDataDescriptor(
        cvh::imageDesc(
            target_width,
            kTargetHeight,
            cvh::PixelFormat::BGR8));

    cvh::detail::prepareResizeTables(stage);
    cvh::detail::prepareLinearBlockPlan(stage);
    return stage;
}

void expectLinearBlocksMatchResizeTables(
    const cvh::detail::PipelinePlannedStage& stage)
{
    constexpr std::size_t kChannels = 3;
    constexpr std::size_t kLoadVectorBytes = 16;
    constexpr std::size_t kBlocksPerTile = 3;
    constexpr std::size_t kOutputPixelsPerTile = 16;

    const std::size_t target_width = static_cast<std::size_t>(
        stage.output.image.width);
    const std::size_t source_row_bytes = static_cast<std::size_t>(
        stage.input.image.width) * kChannels;
    const std::size_t full_tile_count =
        target_width / kOutputPixelsPerTile;

    ASSERT_EQ(
        stage.linear.blocks.size(),
        full_tile_count * kBlocksPerTile);
    EXPECT_EQ(
        stage.linear.vector_output_pixels,
        static_cast<int>(full_tile_count * kOutputPixelsPerTile));

    for (std::size_t tile_index = 0;
         tile_index < full_tile_count;
         ++tile_index)
    {
        for (std::size_t part = 0;
             part < kBlocksPerTile;
             ++part)
        {
            SCOPED_TRACE(
                "tile=" + std::to_string(tile_index) +
                " part=" + std::to_string(part));
            const std::size_t block_index =
                tile_index * kBlocksPerTile + part;
            const cvh::detail::PipelineLinearBlockDescriptor& block =
                stage.linear.blocks[block_index];
            const std::size_t expected_element_base =
                tile_index * kOutputPixelsPerTile * kChannels +
                part * cvh::detail::kPipelineLinearBlockLanes;

            EXPECT_EQ(block.output_element_base, expected_element_base);
            ASSERT_EQ(
                block.valid_elements,
                cvh::detail::kPipelineLinearBlockLanes);
            ASSERT_GE(block.load_vector_count, 1u);
            const std::uint8_t maximum_load_vector_count =
                stage.linear.kind ==
                        cvh::detail::PipelineLinearBlockKind::C3General
                    ? 4u
                    : 3u;
            ASSERT_LE(
                block.load_vector_count,
                maximum_load_vector_count);

            const std::size_t load_bytes =
                static_cast<std::size_t>(block.load_vector_count) *
                kLoadVectorBytes;
            ASSERT_LE(load_bytes, source_row_bytes);
            EXPECT_LE(
                block.source_byte_base,
                source_row_bytes - load_bytes);

            for (std::size_t lane = 0;
                 lane < cvh::detail::kPipelineLinearBlockLanes;
                 ++lane)
            {
                SCOPED_TRACE("lane=" + std::to_string(lane));
                const std::size_t output_element =
                    block.output_element_base + lane;
                const std::size_t output_x = output_element / kChannels;
                const std::size_t channel = output_element % kChannels;
                ASSERT_LT(output_x, stage.x0.size());
                ASSERT_LT(output_x, stage.x1.size());
                ASSERT_LT(output_x, stage.wx.size());

                const std::size_t left_index =
                    static_cast<std::size_t>(block.left_indices[lane]);
                const std::size_t right_index =
                    static_cast<std::size_t>(block.right_indices[lane]);
                EXPECT_LT(left_index, load_bytes);
                EXPECT_LT(right_index, load_bytes);

                const std::size_t decoded_left =
                    block.source_byte_base + left_index;
                const std::size_t decoded_right =
                    block.source_byte_base + right_index;
                const std::size_t expected_left =
                    static_cast<std::size_t>(stage.x0[output_x]) *
                        kChannels +
                    channel;
                const std::size_t expected_right =
                    static_cast<std::size_t>(stage.x1[output_x]) *
                        kChannels +
                    channel;

                EXPECT_LT(decoded_left, source_row_bytes);
                EXPECT_LT(decoded_right, source_row_bytes);
                EXPECT_EQ(decoded_left, expected_left);
                if (stage.linear.kind ==
                    cvh::detail::PipelineLinearBlockKind::C3Exact3x)
                {
                    EXPECT_FLOAT_EQ(stage.wx[output_x], 0.0f);
                    EXPECT_EQ(decoded_right, expected_left);
                }
                else
                {
                    EXPECT_EQ(decoded_right, expected_right);
                }
                EXPECT_FLOAT_EQ(
                    block.x_weights[lane],
                    stage.wx[output_x]);
            }
        }
    }
}

TEST(PipelineLinearBlockPlanTest, exact_three_to_one_matches_resize_tables)
{
    const cvh::detail::PipelinePlannedStage stage =
        makeLinearResizeStage(1920, 640);

    EXPECT_EQ(
        stage.linear.kind,
        cvh::detail::PipelineLinearBlockKind::C3Exact3x);
    expectLinearBlocksMatchResizeTables(stage);
}

TEST(PipelineLinearBlockPlanTest,
     small_exact_three_to_one_preserves_divide_coordinates)
{
    const cvh::detail::PipelinePlannedStage stage =
        makeLinearResizeStage(21, 7);

    EXPECT_EQ(
        stage.linear.kind,
        cvh::detail::PipelineLinearBlockKind::C3Exact3x);
    EXPECT_EQ(stage.linear.vector_output_pixels, 0);
    EXPECT_TRUE(stage.linear.blocks.empty());
    ASSERT_EQ(stage.x0.size(), 7u);
    ASSERT_EQ(stage.x1.size(), 7u);
    ASSERT_EQ(stage.wx.size(), 7u);
    for (int x = 0; x < 7; ++x)
    {
        EXPECT_EQ(stage.x0[static_cast<std::size_t>(x)], x * 3 + 1);
        EXPECT_EQ(stage.x1[static_cast<std::size_t>(x)], x * 3 + 2);
        EXPECT_FLOAT_EQ(stage.wx[static_cast<std::size_t>(x)], 0.0f);
    }
    expectLinearBlocksMatchResizeTables(stage);
}

TEST(PipelineLinearBlockPlanTest, exact_two_to_one_matches_resize_tables)
{
    const cvh::detail::PipelinePlannedStage stage =
        makeLinearResizeStage(1280, 640);

    EXPECT_EQ(
        stage.linear.kind,
        cvh::detail::PipelineLinearBlockKind::C3Exact2x);
    expectLinearBlocksMatchResizeTables(stage);
}

TEST(PipelineLinearBlockPlanTest, general_ratio_matches_resize_tables)
{
    const cvh::detail::PipelinePlannedStage stage =
        makeLinearResizeStage(640, 224);

    EXPECT_EQ(
        stage.linear.kind,
        cvh::detail::PipelineLinearBlockKind::C3General);
    EXPECT_EQ(stage.linear.vector_output_pixels, 224);
    expectLinearBlocksMatchResizeTables(stage);
}

TEST(PipelineLinearBlockPlanTest, neighboring_ratios_do_not_specialize)
{
    const std::vector<std::tuple<int, int>> cases{
        {1919, 640},
        {1281, 640},
    };

    for (const auto& resize : cases)
    {
        const int source_width = std::get<0>(resize);
        const int target_width = std::get<1>(resize);
        SCOPED_TRACE(
            "source_width=" + std::to_string(source_width) +
            " target_width=" + std::to_string(target_width));
        const cvh::detail::PipelinePlannedStage stage =
            makeLinearResizeStage(source_width, target_width);

        EXPECT_EQ(
            stage.linear.kind,
            cvh::detail::PipelineLinearBlockKind::C3General);
        expectLinearBlocksMatchResizeTables(stage);
    }
}

TEST(PipelineLinearBlockPlanTest, short_width_and_odd_tail_are_scalar)
{
    const cvh::detail::PipelinePlannedStage short_stage =
        makeLinearResizeStage(45, 15);
    EXPECT_EQ(
        short_stage.linear.kind,
        cvh::detail::PipelineLinearBlockKind::C3Exact3x);
    EXPECT_EQ(short_stage.linear.vector_output_pixels, 0);
    EXPECT_TRUE(short_stage.linear.blocks.empty());
    expectLinearBlocksMatchResizeTables(short_stage);

    const cvh::detail::PipelinePlannedStage odd_tail_stage =
        makeLinearResizeStage(34, 17);
    EXPECT_EQ(
        odd_tail_stage.linear.kind,
        cvh::detail::PipelineLinearBlockKind::C3Exact2x);
    EXPECT_EQ(odd_tail_stage.linear.vector_output_pixels, 16);
    ASSERT_EQ(odd_tail_stage.linear.blocks.size(), 3u);
    expectLinearBlocksMatchResizeTables(odd_tail_stage);

    const cvh::detail::PipelinePlannedStage general_odd_tail_stage =
        makeLinearResizeStage(65, 31);
    EXPECT_EQ(
        general_odd_tail_stage.linear.kind,
        cvh::detail::PipelineLinearBlockKind::C3General);
    EXPECT_EQ(general_odd_tail_stage.linear.vector_output_pixels, 16);
    ASSERT_EQ(general_odd_tail_stage.linear.blocks.size(), 3u);
    expectLinearBlocksMatchResizeTables(general_odd_tail_stage);
}

}  // namespace
