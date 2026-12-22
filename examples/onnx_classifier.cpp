#include <cvh/imgcodecs/imgcodecs.h>
#include <cvh/recipes/model_input.h>
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int side = 224;
constexpr int64_t shape[] = {1, 3, side, side};
constexpr std::size_t elements = 3 * side * side;

const char* route(cvh::PipelineRoute value)
{
    switch (value)
    {
    case cvh::PipelineRoute::Scalar: return "scalar";
    case cvh::PipelineRoute::Neon: return "neon";
    case cvh::PipelineRoute::Avx2: return "avx2";
    case cvh::PipelineRoute::UniversalIntrinsics: return "ui";
    default: return "unknown";
    }
}

} // namespace

int main(int argc, char** argv)
try
{
    if ((argc != 3 && argc != 4) || (argc == 4 && std::string(argv[3]) != "--verify"))
    {
        std::cerr << "Usage: onnx_classifier MODEL.onnx IMAGE [--verify]\n";
        return 2;
    }
    const auto image = cvh::imread(argv[2], cvh::IMREAD_COLOR);
    if (image.empty())
        throw std::runtime_error("Cannot decode image");
    const int width = image.size[1], height = image.size[0];

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "cvh");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    Ort::Session session(env, argv[1], options);
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
        throw std::runtime_error("Expected one input and one output");
    Ort::AllocatorWithDefaultOptions allocator;
    const auto inputName = session.GetInputNameAllocated(0, allocator);
    const auto outputName = session.GetOutputNameAllocated(0, allocator);
    const char* inputs[] = {inputName.get()};
    const char* outputs[] = {outputName.get()};
    auto infer = [&](const Ort::Value& tensor) {
        auto results = session.Run(Ort::RunOptions{nullptr}, inputs, &tensor, 1, outputs, 1);
        const auto info = results[0].GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            info.GetShape() != std::vector<int64_t>{1, 1000})
            throw std::runtime_error("Expected 1 x 1000 float scores");
        const float* scores = results[0].GetTensorData<float>();
        if (!std::all_of(scores, scores + 1000, [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("Non-finite score");
        return std::move(results[0]);
    };

    cvh::ModelInputRecipe recipe;
    recipe.input = cvh::imageDesc(width, height, cvh::PixelFormat::BGR8);
    recipe.output = cvh::tensorDesc<float>({1, 3, side, side}, cvh::Layout::NCHW);
    // ImageNet RGB mean and standard deviation expressed in byte units.
    recipe.mean = {{123.675f, 116.28f, 103.53f, 0.f}};
    recipe.stddev = {{58.395f, 57.12f, 57.375f, 1.f}};
    const auto plan = cvh::recipes::modelInput(recipe).prepare();
    cvh::PipelineWorkspace workspace(plan);

    // The session consumes the very same CPU allocation that cvh fills.
    auto input = Ort::Value::CreateTensor<float>(allocator, shape, 4);
    float* data = input.GetTensorMutableData<float>();
    const auto frame = cvh::bgr(static_cast<const uchar*>(image.data),
                                image.total() * image.elemSize(), width, height, image.step(0));
    const auto tensor = cvh::nchw(data, elements * sizeof(float), 1, 3, side, side);
    cvh::PipelineRunInfo run;
    plan.run(frame, tensor, workspace.view(), &run);
    const auto result = infer(input);
    const float* scores = result.GetTensorData<float>();
    const auto best = std::max_element(scores, scores + 1000);

    if (argc == 4)
    {
        // Reverse two commuting stages to exercise the staged path.
        const auto referencePlan = cvh::pipe(recipe.input, recipe.output)
            .resize(side, side, cvh::Interpolation::Linear)
            .color(cvh::Color::RGB)
            .normalize({123.675f, 116.28f, 103.53f}, {58.395f, 57.12f, 57.375f})
            .layout(cvh::Layout::NCHW).prepare();
        if (referencePlan.info().execution_class != cvh::PipelineExecutionClass::Staged ||
            plan.info().execution_group_count != 1)
            throw std::runtime_error("Expected separate staged and fused paths");
        cvh::PipelineWorkspace referenceWorkspace(referencePlan);
        cvh::Mat reference({1, 3, side, side}, CV_32FC1);
        referencePlan.run(image, reference, referenceWorkspace.view());
        if (std::memcmp(reference.data, data, elements * sizeof(float)))
            throw std::runtime_error("Staged input differs");
        const auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const auto staged = Ort::Value::CreateTensor<float>(
            cpu, reinterpret_cast<float*>(reference.data), elements, shape, 4);
        const auto expected = infer(staged);
        if (std::memcmp(expected.GetTensorData<float>(), scores, 1000 * sizeof(float)))
            throw std::runtime_error("Staged scores differ");
        std::cout << "verified_input=" << elements << " verified_scores=1000\n";
    }
    std::cout << "top1=" << (best - scores) << " score=" << *best
              << " kernel=" << run.actual_kernel << " observed_isa=" << route(run.observed_isa)
              << " workspace_bytes=" << workspace.size() << '\n';
    return 0;
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
