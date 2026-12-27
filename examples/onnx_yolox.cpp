// YOLOX-Nano 0.1.1rc0, raw COCO head. Other YOLO exports use different contracts.
#include <cvh/core/basic_op.h>
#include <cvh/imgcodecs/imgcodecs.h>
#include <cvh/imgproc/copy_make_border.h>
#include <cvh/imgproc/resize.h>
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
constexpr int side = 416;
constexpr int rows = 52 * 52 + 26 * 26 + 13 * 13;
constexpr int fields = 5 + 80;
constexpr float minScore = 0.30f;
constexpr float maxOverlap = 0.45f;

struct Detection
{
    float left, top, right, bottom, score;
    int category;
};

double prepare(const cvh::Mat& image, float* input, bool verify)
{
    const int width = image.size[1], height = image.size[0];
    const double scale = static_cast<double>(side) / std::max(width, height);
    const int w = static_cast<int>(width * scale), h = static_cast<int>(height * scale);
    if (w < 1 || h < 1)
        throw std::runtime_error("Image aspect ratio is too extreme for 416x416");
    cvh::Mat resized;
    cvh::resize(image, resized, cvh::Size(w, h), 0, 0, cvh::INTER_LINEAR);

    // YOLOX expects unscaled BGR and pads only on the right and bottom.
    std::fill_n(input, 3 * side * side, 114.f);
    for (int y = 0; y < h; ++y)
    {
        const auto* row = resized.data + y * resized.step(0);
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c)
                input[(c * side + y) * side + x] = row[x * 3 + c];
    }
    if (verify)
    {
        cvh::Mat padded;
        cvh::copyMakeBorder(resized, padded, 0, side - h, 0, side - w,
                            cvh::BORDER_CONSTANT, cvh::Scalar(114, 114, 114));
        std::vector<cvh::Mat> planes;
        cvh::split(padded, planes);
        for (int c = 0; c < 3; ++c)
            for (int i = 0; i < side * side; ++i)
                if (input[c * side * side + i] != planes[c].data[i])
                    throw std::runtime_error("Staged BGR input differs");
        std::cout << "verified_input=" << 3 * side * side << '\n';
    }
    return scale;
}

float overlap(const Detection& a, const Detection& b)
{
    const float w = std::min(a.right, b.right) - std::max(a.left, b.left);
    const float h = std::min(a.bottom, b.bottom) - std::max(a.top, b.top);
    if (w <= 0 || h <= 0)
        return 0;
    auto area = [](const Detection& d) { return (d.right - d.left) * (d.bottom - d.top); };
    return w * h / (area(a) + area(b) - w * h);
}

std::vector<Detection> decode(const float* p, double scale, int width, int height)
{
    std::vector<Detection> candidates, kept;
    for (int stride : {8, 16, 32})
        for (int y = 0; y < side / stride; ++y)
            for (int x = 0; x < side / stride; ++x, p += fields)
            {
                if (!std::all_of(p, p + fields, [](float v) { return std::isfinite(v); }))
                    throw std::runtime_error("Non-finite detector output");
                if (!std::all_of(p + 4, p + fields, [](float v) { return v >= 0 && v <= 1; }))
                    throw std::runtime_error("Expected activated YOLOX probabilities");
                const auto* best = std::max_element(p + 5, p + fields);
                const float score = p[4] * *best;
                if (score < minScore)
                    continue;
                const double cx = (p[0] + x) * stride, cy = (p[1] + y) * stride;
                const double dx = std::exp(double(p[2])) * stride / 2;
                const double dy = std::exp(double(p[3])) * stride / 2;
                if (!std::isfinite(cx + cy + dx + dy) || !std::isfinite(score))
                    throw std::runtime_error("Invalid detector box");
                auto clip = [scale](double pos, int limit) {
                    return static_cast<float>(std::clamp(pos / scale, 0., double(limit)));
                };
                Detection box{clip(cx - dx, width), clip(cy - dy, height),
                              clip(cx + dx, width), clip(cy + dy, height), score,
                              static_cast<int>(best - (p + 5))};
                if (box.right > box.left && box.bottom > box.top)
                    candidates.push_back(box);
            }

    // Class-agnostic NMS, preserving grid order for exact score ties.
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const auto& a, const auto& b) { return a.score > b.score; });
    for (const auto& box : candidates)
        if (std::none_of(kept.begin(), kept.end(),
                         [&](const auto& prev) { return overlap(box, prev) > maxOverlap; }))
            kept.push_back(box);
    return kept;
}

void draw(cvh::Mat& image, const Detection& d)
{
    const int x0 = static_cast<int>(d.left), y0 = static_cast<int>(d.top);
    const int x1 = std::min(image.size[1], static_cast<int>(std::ceil(d.right)));
    const int y1 = std::min(image.size[0], static_cast<int>(std::ceil(d.bottom)));
    std::cout << "class=" << d.category << " score=" << d.score << " xyxy="
              << x0 << ',' << y0 << ',' << x1 << ',' << y1 << '\n';
    const cvh::Scalar color(32 + d.category * 53 % 210, 235, 255 - d.category * 73 % 220);
    const int w = std::min(3, x1 - x0), h = std::min(3, y1 - y0);
    image.rowRange(y0, y0 + h).colRange(x0, x1).setTo(color);
    image.rowRange(y1 - h, y1).colRange(x0, x1).setTo(color);
    image.rowRange(y0, y1).colRange(x0, x0 + w).setTo(color);
    image.rowRange(y0, y1).colRange(x1 - w, x1).setTo(color);
}
} // namespace

int main(int argc, char** argv)
try
{
    const bool verify = argc == 5 && std::string_view(argv[4]) == "--verify";
    if (argc != 4 && !verify)
    {
        std::cerr << "Usage: onnx_yolox MODEL.onnx IMAGE OUTPUT.png [--verify]\n";
        return 2;
    }
    namespace fs = std::filesystem;
    const fs::path model(argv[1]), output(argv[3]);
    auto image = cvh::imread(argv[2], cvh::IMREAD_COLOR);
    if (image.empty())
        throw std::runtime_error("Cannot decode image");
    if (!fs::is_regular_file(model))
        throw std::runtime_error("Cannot open model");
    if (output.extension() != ".png" || fs::is_symlink(output) ||
        (fs::exists(output) && (!fs::is_regular_file(output) ||
         fs::equivalent(output, model) || fs::equivalent(output, argv[2]))))
        throw std::runtime_error("Choose a separate output PNG");

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "cvh");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    Ort::Session session(env, model.c_str(), options);
    const std::vector<std::int64_t> shape{1, 3, side, side};
    const std::vector<std::int64_t> head{1, rows, fields};
    auto matches = [](const Ort::TypeInfo& type, const auto& expected) {
        if (type.GetONNXType() != ONNX_TYPE_TENSOR)
            return false;
        const auto info = type.GetTensorTypeAndShapeInfo();
        return info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
               info.GetShape() == expected;
    };
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1 ||
        !matches(session.GetInputTypeInfo(0), shape) || !matches(session.GetOutputTypeInfo(0), head))
        throw std::runtime_error("Expected YOLOX-Nano float32 [1,3,416,416] -> [1,3549,85]");
    Ort::AllocatorWithDefaultOptions allocator;
    const auto in = session.GetInputNameAllocated(0, allocator);
    const auto out = session.GetOutputNameAllocated(0, allocator);
    const char* inputs[] = {in.get()};
    const char* outputs[] = {out.get()};
    auto tensor = Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size());
    const double scale = prepare(image, tensor.GetTensorMutableData<float>(), verify);
    auto result = session.Run(Ort::RunOptions{nullptr}, inputs, &tensor, 1, outputs, 1);
    if (!matches(result[0].GetTypeInfo(), head))
        throw std::runtime_error("Unexpected runtime output");
    const auto boxes = decode(result[0].GetTensorData<float>(), scale, image.size[1], image.size[0]);
    for (const auto& box : boxes)
        draw(image, box);
    if (!cvh::imwrite(argv[3], image))
        throw std::runtime_error("Cannot write output PNG");
    // A short write can leave a PNG without its mandatory final chunk.
    std::ifstream file(output, std::ios::binary);
    constexpr unsigned char end[] = {0, 0, 0, 0, 'I', 'E', 'N', 'D', 174, 66, 96, 130};
    unsigned char tail[sizeof(end)];
    file.seekg(-static_cast<std::streamoff>(sizeof(tail)), std::ios::end);
    if (!file.read(reinterpret_cast<char*>(tail), sizeof(tail)) ||
        !std::equal(tail, tail + sizeof(tail), end))
        throw std::runtime_error("Incomplete output PNG");
    std::cout << "detections=" << boxes.size() << '\n';
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
