#include <cvh/imgcodecs/imgcodecs.h>
#include <cvh/recipes/model_input.h>
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr int side = 224;
constexpr int64_t shape[] = {1, 3, side, side};
constexpr std::size_t elements = 3 * side * side;

int positive(std::string_view text)
{
    int value = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value <= 0)
        throw std::invalid_argument("Expected a positive integer");
    return value;
}

cvh::ConstImageView readFrame(const char* file, char** args, std::vector<uchar>& storage)
{
    const std::string_view format = args[0], range = args[5];
    const int w = positive(args[1]), h = positive(args[2]);
    const int yStride = positive(args[3]), uvStride = positive(args[4]);
    if (w % 2 || h % 2 || yStride < w || uvStride < w)
        throw std::invalid_argument("Expected even dimensions and strides >= width");
    if (range != "limited" && range != "full")
        throw std::invalid_argument("Expected limited or full range");

    // Each plane includes padding on its last row. Check the file before allocating.
    const auto yBytes = std::int64_t{h} * yStride;
    const auto uvBytes = std::int64_t{h / 2} * uvStride;
    const auto bytes = yBytes + uvBytes;
    std::ifstream stream(file, std::ios::binary | std::ios::ate);
    if (!stream || stream.tellg() != bytes || bytes > std::numeric_limits<std::streamsize>::max() ||
        static_cast<std::uint64_t>(bytes) > storage.max_size())
        throw std::runtime_error("Expected exactly one complete frame");
    storage.resize(static_cast<std::size_t>(bytes));
    if (!stream.seekg(0).read(reinterpret_cast<char*>(storage.data()), bytes))
        throw std::runtime_error("Cannot read frame");

    const cvh::ColorSpec color{cvh::ColorMatrix::BT601,
        range == "limited" ? cvh::ColorRange::Limited : cvh::ColorRange::Full,
        cvh::ChromaLocation::Center};
    const uchar* y = storage.data();
    return format == "--nv12"
        ? cvh::nv12(y, yStride, yBytes, y + yBytes, uvStride, uvBytes, w, h, color)
        : cvh::nv21(y, yStride, yBytes, y + yBytes, uvStride, uvBytes, w, h, color);
}

// Verification only. Materialize BGR at source resolution with an identity
// U8 recipe, then let the existing staged image path resize and normalize it.
cvh::Mat decodeFrame(cvh::ConstImageView frame)
{
    const int w = frame.descriptor.width, h = frame.descriptor.height;
    cvh::ModelInputRecipe decode;
    decode.input = frame.descriptor;
    decode.output = cvh::tensorDesc<uchar>({1, h, w, 3}, cvh::Layout::NHWC);
    decode.interpolation = cvh::Interpolation::Nearest;
    decode.color = cvh::Color::BGR;
    const auto plan = cvh::recipes::modelInput(decode).prepare();
    cvh::PipelineWorkspace workspace(plan);
    cvh::Mat bgr({h, w}, CV_8UC3);
    plan.run(frame, cvh::nhwc(bgr.data, bgr.total() * bgr.elemSize(), 1, h, w, 3),
             workspace.view());
    return bgr;
}

// Compare equivalent frame layouts across separate invocations on one host.
std::uint64_t checksum(const float* values, std::size_t count)
{
    const auto* bytes = reinterpret_cast<const unsigned char*>(values);
    std::uint64_t hash = 14695981039346656037ULL;
    for (std::size_t i = 0; i < count * sizeof(float); ++i)
        hash = (hash ^ bytes[i]) * 1099511628211ULL;
    return hash;
}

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
    const bool verify = argc > 3 && std::string_view(argv[argc - 1]) == "--verify";
    const int count = argc - static_cast<int>(verify);
    cvh::Mat image;
    std::vector<uchar> storage;
    cvh::ConstImageView frame;
    if (count == 3)
    {
        image = cvh::imread(argv[2], cvh::IMREAD_COLOR);
        if (image.empty())
            throw std::runtime_error("Cannot decode image");
        frame = cvh::bgr(static_cast<const uchar*>(image.data), image.total() * image.elemSize(),
                         image.size[1], image.size[0], image.step(0));
    }
    else if (count == 9 && (std::string_view(argv[3]) == "--nv12" ||
                            std::string_view(argv[3]) == "--nv21"))
    {
        frame = readFrame(argv[2], argv + 3, storage);
    }
    else
    {
        std::cerr << "Usage: onnx_classifier MODEL.onnx IMAGE [--verify]\n"
                     "       onnx_classifier MODEL.onnx FRAME --nv12|--nv21 WIDTH HEIGHT "
                     "Y_STRIDE UV_STRIDE limited|full [--verify]\n";
        return 2;
    }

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
    recipe.input = frame.descriptor;
    recipe.output = cvh::tensorDesc<float>({1, 3, side, side}, cvh::Layout::NCHW);
    // ImageNet RGB mean and standard deviation expressed in byte units.
    recipe.mean = {{123.675f, 116.28f, 103.53f, 0.f}};
    recipe.stddev = {{58.395f, 57.12f, 57.375f, 1.f}};
    const auto plan = cvh::recipes::modelInput(recipe).prepare();
    cvh::PipelineWorkspace workspace(plan);

    // The session consumes the very same CPU allocation that cvh fills.
    auto input = Ort::Value::CreateTensor<float>(allocator, shape, 4);
    float* data = input.GetTensorMutableData<float>();
    const auto tensor = cvh::nchw(data, elements * sizeof(float), 1, 3, side, side);
    cvh::PipelineRunInfo run;
    plan.run(frame, tensor, workspace.view(), &run);
    const auto result = infer(input);
    const float* scores = result.GetTensorData<float>();
    const auto best = std::max_element(scores, scores + 1000);

    if (verify)
    {
        if (image.empty())
            image = decodeFrame(frame);
        // Reverse two commuting stages to exercise the staged path.
        const auto bgr = cvh::imageDesc(image.size[1], image.size[0], cvh::PixelFormat::BGR8);
        const auto referencePlan = cvh::pipe(bgr, recipe.output)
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
        if (!storage.empty())
            std::cout << "input_checksum=" << checksum(data, elements)
                      << " score_checksum=" << checksum(scores, 1000) << '\n';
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
