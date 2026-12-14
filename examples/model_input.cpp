#include <cvh/recipes/model_input.h>
#include <algorithm>
#include <iostream>
#include <vector>

int main()
{
    constexpr int width = 640, height = 480, side = 224;
    const cvh::ColorSpec color{cvh::ColorMatrix::BT601, cvh::ColorRange::Limited,
                               cvh::ChromaLocation::Center};
    cvh::ModelInputRecipe recipe;
    recipe.input = cvh::imageDesc(width, height, cvh::PixelFormat::NV12, color);
    recipe.output = cvh::tensorDesc<float>({1, 3, side, side}, cvh::Layout::NCHW);
    recipe.geometry = cvh::ModelInputGeometry::Letterbox;
    recipe.interpolation = cvh::Interpolation::Linear;
    recipe.color = cvh::Color::RGB;
    recipe.stddev = {{255.f, 255.f, 255.f, 1.f}};
    const auto plan = cvh::recipes::modelInput(recipe).prepare();
    cvh::PipelineWorkspace workspace(plan);

    // Replace the two gray planes with caller-owned camera buffers.
    std::vector<uchar> y(width * height, 16), uv(width * height / 2, 128);
    std::vector<float> output(3 * side * side);
    const auto frame = cvh::nv12(y.data(), width, y.size(), uv.data(), width, uv.size(),
                                 width, height, color);
    const auto tensor = cvh::nchw(output.data(), output.size() * sizeof(float), 1, 3, side, side);
    for (int i = 0; i < 3; ++i)
    {
        const auto status = plan.tryRun(frame, tensor, workspace.view());
        if (!status)
        {
            std::cerr << status.message() << '\n';
            return 1;
        }
    }
    std::cout << "input_bytes=" << y.size() + uv.size()
              << " output_bytes=" << output.size() * sizeof(float)
              << " workspace_bytes=" << workspace.size()
              << " prepared_table_bytes=" << plan.info().prepared_table_bytes
              << " plan_handle_bytes=" << sizeof(plan) << '\n';
    for (int channel = 0; channel < 3; ++channel)
    {
        const auto plane = output.data() + channel * side * side;
        if (plane[0] != 114.f / 255.f || plane[side * side / 2] != 0.f)
            return 2;
    }
    return plan.transform().pad_top == 28 ? 0 : 3;
}
