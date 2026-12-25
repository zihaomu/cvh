#include "cvh.h"
#include "cvh/core/detail/dispatch_control.h"
#include "common/benchmark_common.h"
#include "opencv_compare_backend.h"
#include "opencv_compare_phase1_benchmark.h"
#include "opencv_compare_phase2_benchmark.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <pthread.h>
#endif

#ifndef CVH_COMPARE_IMPL_NAME
#define CVH_COMPARE_IMPL_NAME "cvh_auto"
#endif

#if !CVH_DETAIL_HAVE_OPENCV_UI
#error "The optimized OpenCV compare requires CVH_ENABLE_OPTIMIZATION=1"
#endif

namespace cvh_bench_compare {

struct Args
{
    std::string profile = "quick";
    std::string impl = CVH_COMPARE_IMPL_NAME;
    int warmup = 1;
    int iters = 5;
    int repeats = 1;
    int threads = 1;
    std::string ops;
    std::string output_csv;
};

struct CompareRow
{
    std::string impl;
    std::string profile;
    std::string suite;
    std::string op;
    std::string variant;
    std::string algorithm_path;
    std::string dispatch_path;
    std::string isa_observed = "unknown";
    std::string kernel_route = "unknown";
    std::string depth;
    int channels = 0;
    std::string layout = "continuous";
    std::string shape;
    double cvh_ms = -1.0;
    double opencv_ms = -1.0;
    double speedup = 0.0;
    std::string status = "OK";
    std::string note;
};

struct ShapeCase
{
    int rows = 0;
    int cols = 0;
};

volatile std::uint64_t g_sink = 0;

void configure_benchmark_qos()
{
#if defined(__APPLE__)
    const int result =
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    if (result != 0)
    {
        std::cerr << "opencv_compare: warning: failed to set macOS "
                     "user-initiated QoS (error="
                  << result << ")\n";
    }
    else
    {
        std::cout << "opencv_compare: macos_qos=user_initiated\n";
    }
#endif
}

void precondition_benchmark_cpu()
{
#if defined(__APPLE__)
    constexpr auto duration = std::chrono::seconds(3);
    const auto deadline = std::chrono::steady_clock::now() + duration;
    std::uint64_t value = g_sink + 0x9e3779b97f4a7c15ULL;
    do
    {
        for (int iteration = 0; iteration < 4096; ++iteration)
        {
            value ^= value << 13;
            value ^= value >> 7;
            value ^= value << 17;
        }
    } while (std::chrono::steady_clock::now() < deadline);
    g_sink ^= value;
    std::cout << "opencv_compare: process_warmup_ms=3000\n";
#endif
}

void require_opencv_ui_dispatch(const char* op, const char* variant)
{
    if (cvh::cpu::dispatch_mode() != cvh::cpu::DispatchMode::OpenCVUIOnly)
    {
        return;
    }
    const cvh::cpu::DispatchTag tag = cvh::cpu::last_dispatch_tag();
    if (tag != cvh::cpu::DispatchTag::OpenCVUI)
    {
        throw std::runtime_error(
            std::string("UI-only compare expected opencv_ui for ") + op +
            "/" + variant + ", got " +
            cvh::cpu::dispatch_tag_name(tag));
    }
}

void validate_dispatch_rows(const std::vector<CompareRow>& rows)
{
    for (const CompareRow& row : rows)
    {
        const bool direct_isa =
            row.dispatch_path == "neon" || row.dispatch_path == "avx2" || row.dispatch_path == "sme";
        if (row.impl == "cvh_ui" && direct_isa)
        {
            throw std::runtime_error(
                "UI-only compare observed specialized ISA dispatch for " +
                row.op + "/" + row.variant + ": " + row.dispatch_path);
        }
        if (row.impl == "cvh_scalar" &&
            (row.dispatch_path == "opencv_ui" || direct_isa))
        {
            throw std::runtime_error(
                "Scalar-only compare observed accelerated dispatch for " +
                row.op + "/" + row.variant + ": " + row.dispatch_path);
        }
    }
}

std::string observed_dispatch_path()
{
    return cvh::cpu::dispatch_tag_name(cvh::cpu::last_dispatch_tag());
}

std::string observed_isa()
{
    const cvh::cpu::DispatchTag tag = cvh::cpu::last_dispatch_tag();
    if (tag == cvh::cpu::DispatchTag::NEON)
    {
        return "neon";
    }
    if (tag == cvh::cpu::DispatchTag::AVX2)
    {
        return "avx2";
    }
    if (tag == cvh::cpu::DispatchTag::SME)
    {
        return "sme";
    }
    return "unknown";
}

std::string observed_kernel_route()
{
    const char* route = cvh::cpu::last_kernel_route();
    if (route && std::string(route) != "unknown")
    {
        return route;
    }
    return observed_dispatch_path();
}

void usage()
{
    std::cout
        << "Usage: cvh_benchmark_opencv_compare "
        << "[--profile quick|stable|full] [--warmup N] [--iters N] [--repeats N] "
        << "[--threads N] [--impl cvh_auto|cvh_ui|cvh_scalar] "
        << "[--ops GEMM|PHASE2_P0|IMGPROC_FLOOR|V01_NEON_HOT|CORE_MAT_NEON|CORE_MAT_NEON_RETAINED] "
        << "[--output path]\n";
}

Args parse_args(int argc, char** argv)
{
    Args args;
    for (int i = 1; i < argc; ++i)
    {
        const std::string token(argv[i]);
        auto next_value = [&](const char* name) -> std::string {
            if (i + 1 >= argc)
            {
                std::cerr << "Missing value for " << name << "\n";
                std::exit(2);
            }
            return std::string(argv[++i]);
        };

        if (token == "--profile")
        {
            args.profile = next_value("--profile");
        }
        else if (token == "--warmup")
        {
            args.warmup = std::max(0, std::stoi(next_value("--warmup")));
        }
        else if (token == "--iters")
        {
            args.iters = std::max(1, std::stoi(next_value("--iters")));
        }
        else if (token == "--repeats")
        {
            args.repeats = std::max(1, std::stoi(next_value("--repeats")));
        }
        else if (token == "--threads")
        {
            args.threads = std::max(1, std::stoi(next_value("--threads")));
        }
        else if (token == "--impl")
        {
            args.impl = next_value("--impl");
        }
        else if (token == "--ops")
        {
            args.ops = next_value("--ops");
        }
        else if (token == "--output")
        {
            args.output_csv = next_value("--output");
        }
        else if (token == "--help")
        {
            usage();
            std::exit(0);
        }
        else
        {
            std::cerr << "Unknown arg: " << token << "\n";
            std::exit(2);
        }
    }
    if (args.profile != "quick" && args.profile != "stable" && args.profile != "full")
    {
        std::cerr << "Unsupported profile: " << args.profile << "\n";
        std::exit(2);
    }
    if (args.impl == "auto")
    {
        args.impl = "cvh_auto";
    }
    else if (args.impl == "ui")
    {
        args.impl = "cvh_ui";
    }
    else if (args.impl == "scalar")
    {
        args.impl = "cvh_scalar";
    }
    if (args.impl != "cvh_auto" &&
        args.impl != "cvh_ui" && args.impl != "cvh_scalar")
    {
        std::cerr << "Unsupported impl: " << args.impl
                  << " (expected cvh_auto, cvh_ui or cvh_scalar)\n";
        std::exit(2);
    }
    if (!args.ops.empty() && args.ops != "GEMM" &&
        args.ops != "PHASE2_P0" && args.ops != "IMGPROC_FLOOR" &&
        args.ops != "V01_NEON_HOT" && args.ops != "CORE_MAT_NEON" &&
        args.ops != "CORE_MAT_NEON_RETAINED")
    {
        std::cerr << "Unsupported --ops value: " << args.ops
                  << " (currently supported: GEMM, PHASE2_P0, IMGPROC_FLOOR, V01_NEON_HOT, CORE_MAT_NEON, CORE_MAT_NEON_RETAINED)\n";
        std::exit(2);
    }
    return args;
}

std::vector<ShapeCase> build_shapes(const std::string& profile)
{
    std::vector<ShapeCase> shapes = {{480, 640}};
    if (profile == "stable" || profile == "full")
    {
        shapes.push_back({720, 1280});
        shapes.push_back({1080, 1920});
    }
    if (profile == "full")
    {
        shapes.push_back({479, 641});
    }
    return shapes;
}

std::string shape_string(const ShapeCase& shape)
{
    std::ostringstream oss;
    oss << shape.rows << "x" << shape.cols;
    return oss.str();
}

std::uint32_t lcg_next(std::uint32_t state)
{
    return state * 1664525u + 1013904223u;
}

void fill_u8(cvh::Mat& mat, std::uint32_t seed)
{
    const int rows = mat.size[0];
    const int cols = mat.size[1];
    const int scalars_per_row = cols * mat.channels();
    std::uint32_t state = seed;
    for (int y = 0; y < rows; ++y)
    {
        uchar* row = mat.data + static_cast<std::size_t>(y) * mat.step(0);
        for (int x = 0; x < scalars_per_row; ++x)
        {
            state = lcg_next(state);
            row[x] = static_cast<uchar>((state >> 24) ^ static_cast<std::uint32_t>(x + y * 17));
        }
    }
}

void fill_f32(cvh::Mat& mat, std::uint32_t seed)
{
    const int rows = mat.size[0];
    const int scalars_per_row = mat.size[1] * mat.channels();
    std::uint32_t state = seed;
    for (int y = 0; y < rows; ++y)
    {
        float* row = reinterpret_cast<float*>(mat.data + static_cast<std::size_t>(y) * mat.step(0));
        for (int x = 0; x < scalars_per_row; ++x)
        {
            state = lcg_next(state);
            row[x] = static_cast<float>(static_cast<int>(state & 0xFFFFu) - 32768) / 4096.0f;
        }
    }
}

void fill_by_depth(cvh::Mat& mat, DepthId depth, std::uint32_t seed)
{
    if (depth == DepthId::U8)
    {
        fill_u8(mat, seed);
    }
    else
    {
        fill_f32(mat, seed);
    }
}

double safe_speedup(double cvh_ms, double opencv_ms)
{
    return cvh_ms > 0.0 && opencv_ms > 0.0 ? opencv_ms / cvh_ms : 0.0;
}

template <typename RunFn, typename ProbeFn>
double measure_cvh_ms(RunFn&& run, ProbeFn&& probe, const Args& args,
                      std::uint64_t* output_checksum = nullptr)
{
    const auto timing = cvh_bench::common::measure_repeated_ms(run, args.warmup, args.iters, args.repeats);
    const std::uint64_t checksum = static_cast<std::uint64_t>(probe());
    g_sink ^= checksum;
    if (output_checksum)
        *output_checksum = checksum;
    return timing.min_ms;
}

template <typename RunFn>
double measure_cvh_mat_ms(RunFn&& run, cvh::Mat& dst, const Args& args,
                          std::uint64_t* output_checksum = nullptr)
{
    return measure_cvh_ms(
        std::forward<RunFn>(run),
        [&]() { return cvh_bench::common::checksum_mat_bytes(dst); },
        args, output_checksum);
}

void append_row(std::vector<CompareRow>& rows,
                const Args& args,
                const std::string& suite,
                const std::string& op,
                const std::string& variant,
                const std::string& dispatch_path,
                const std::string& depth,
                int channels,
                const std::string& shape,
                double cvh_ms,
                double opencv_ms,
                const std::string& note = "")
{
    CompareRow row;
    row.impl = args.impl;
    row.profile = args.profile;
    row.suite = suite;
    row.op = op;
    row.variant = variant;
    row.algorithm_path = dispatch_path;
    row.dispatch_path = dispatch_path;
    row.kernel_route = dispatch_path;
    if (dispatch_path == "neon" || dispatch_path == "avx2" || dispatch_path == "sme")
    {
        row.isa_observed = dispatch_path;
    }
    row.depth = depth;
    row.channels = channels;
    row.shape = shape;
    row.cvh_ms = cvh_ms;
    row.opencv_ms = opencv_ms;
    row.speedup = safe_speedup(cvh_ms, opencv_ms);
    row.note = note;
    rows.push_back(row);
}

void append_observed_row(std::vector<CompareRow>& rows,
                         const Args& args,
                         const std::string& suite,
                         const std::string& op,
                         const std::string& variant,
                         const std::string& algorithm_path,
                         const std::string& depth,
                         int channels,
                         const std::string& shape,
                         double cvh_ms,
                         double opencv_ms,
                         const std::string& note = "")
{
    append_row(
        rows,
        args,
        suite,
        op,
        variant,
        observed_dispatch_path(),
        depth,
        channels,
        shape,
        cvh_ms,
        opencv_ms,
        note);
    rows.back().algorithm_path = algorithm_path;
    rows.back().isa_observed = observed_isa();
    rows.back().kernel_route = observed_kernel_route();
}

void append_unsupported_row(std::vector<CompareRow>& rows,
                            const Args& args,
                            const std::string& suite,
                            const std::string& op,
                            const std::string& variant,
                            const std::string& depth,
                            int channels,
                            const std::string& layout,
                            const std::string& shape,
                            const std::string& note)
{
    CompareRow row;
    row.impl = args.impl;
    row.profile = args.profile;
    row.suite = suite;
    row.op = op;
    row.variant = variant;
    row.algorithm_path = "unsupported";
    row.dispatch_path = "unsupported";
    row.kernel_route = "unsupported";
    row.depth = depth;
    row.channels = channels;
    row.layout = layout;
    row.shape = shape;
    row.status = "UNSUPPORTED";
    row.note = note;
    rows.push_back(row);
}

void append_phase1_cases(const Args& args, std::vector<CompareRow>& rows)
{
    const Phase1BenchmarkConfig config {
        args.profile,
        args.warmup,
        args.iters,
        args.repeats,
    };
    for (const Phase1BenchmarkResult& result :
         run_phase1_benchmarks(config))
    {
        append_row(
            rows,
            args,
            result.suite,
            result.op,
            result.variant,
            result.dispatch_path,
            result.depth,
            result.channels,
            result.shape,
            result.cvh_ms,
            result.opencv_ms,
            result.note);
        rows.back().algorithm_path = result.algorithm_path;
        rows.back().kernel_route = result.kernel_route;
        rows.back().layout = result.layout;
    }
}

void append_phase2_cases(const Args& args, std::vector<CompareRow>& rows)
{
    const Phase2BenchmarkConfig config {
        args.profile,
        args.warmup,
        args.iters,
        args.repeats,
    };
    for (const Phase2BenchmarkResult& result :
         run_phase2_benchmarks(config))
    {
        append_row(
            rows,
            args,
            result.suite,
            result.op,
            result.variant,
            result.dispatch_path,
            result.depth,
            result.channels,
            result.shape,
            result.cvh_ms,
            result.opencv_ms,
            result.note);
        rows.back().layout = result.layout;
        if (result.op == "MATCH_TEMPLATE" && result.dispatch_path == "avx2")
        {
            rows.back().algorithm_path = "correlation_four_columns";
            rows.back().kernel_route = result.kernel_route;
        }
        g_sink ^=
            static_cast<std::uint64_t>(result.cvh_ms * 1.0e9) ^
            static_cast<std::uint64_t>(result.opencv_ms * 1.0e9);
    }
}

void append_core_mat_cases(const Args& args, std::vector<CompareRow>& rows)
{
    constexpr std::uint32_t seed = 0xA501u;
    Args micro_args = args;
    micro_args.warmup = std::max(100, args.warmup * 100);
    micro_args.iters = args.iters * 1000;
    for (const auto& shape : build_shapes(args.profile))
    {
        const std::vector<int> dims {shape.rows, shape.cols};
        const std::string shape_name = shape_string(shape);
        cvh::Mat src(dims, CV_8UC1);
        fill_u8(src, seed);

        {
            cvh::Mat dst(dims, CV_8UC1);
            const double cvh_ms = measure_cvh_ms(
                [&]() { dst.create(dims, CV_8UC1); },
                [&]() { return dst.total(); },
                micro_args);
            const double opencv_ms = bench_opencv_mat_op(
                MatOpId::CreateReuse,
                shape.rows,
                shape.cols,
                DepthId::U8,
                1,
                micro_args.warmup,
                micro_args.iters,
                args.repeats,
                seed);
            append_row(
                rows,
                args,
                "core_mat",
                "MAT_CREATE",
                "reuse_same_shape",
                "headers_baseline",
                "CV_8U",
                1,
                shape_name,
                cvh_ms,
                opencv_ms,
                "cvh_ui_uses_cvh_headers;micro_iters_x1000");
        }

        {
            cvh::Mat dst;
            const double cvh_ms = measure_cvh_mat_ms([&]() { dst = src.clone(); }, dst, args);
            const double opencv_ms = bench_opencv_mat_op(
                MatOpId::Clone,
                shape.rows,
                shape.cols,
                DepthId::U8,
                1,
                args.warmup,
                args.iters,
                args.repeats,
                seed);
            append_row(rows, args, "core_mat", "MAT_CLONE", "full_copy", "headers_baseline", "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat dst;
            const double cvh_ms = measure_cvh_mat_ms([&]() { src.copyTo(dst); }, dst, args);
            const double opencv_ms = bench_opencv_mat_op(
                MatOpId::CopyTo,
                shape.rows,
                shape.cols,
                DepthId::U8,
                1,
                args.warmup,
                args.iters,
                args.repeats,
                seed);
            append_row(rows, args, "core_mat", "MAT_COPYTO", "continuous_reuse", "headers_baseline", "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat dst(dims, CV_8UC1);
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { dst.setTo(cvh::Scalar::all(7.0)); },
                dst,
                args);
            const double opencv_ms = bench_opencv_mat_op(
                MatOpId::SetTo,
                shape.rows,
                shape.cols,
                DepthId::U8,
                1,
                args.warmup,
                args.iters,
                args.repeats,
                seed);
            append_row(rows, args, "core_mat", "MAT_SETTO", "scalar_all", "headers_baseline", "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat dst;
            const double cvh_ms = measure_cvh_mat_ms([&]() { src.convertTo(dst, CV_32FC1); }, dst, args);
            const double opencv_ms = bench_opencv_mat_op(
                MatOpId::ConvertTo,
                shape.rows,
                shape.cols,
                DepthId::U8,
                1,
                args.warmup,
                args.iters,
                args.repeats,
                seed);
            append_row(rows, args, "core_mat", "MAT_CONVERTTO", "CV_8U_to_CV_32F", "headers_baseline", "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat view;
            const std::vector<int> view_shape {shape.rows * shape.cols, 1};
            const double cvh_ms = measure_cvh_ms(
                [&]() { view = src.reshape(view_shape); },
                [&]() { return view.total(); },
                micro_args);
            const double opencv_ms = bench_opencv_mat_op(
                MatOpId::Reshape,
                shape.rows,
                shape.cols,
                DepthId::U8,
                1,
                micro_args.warmup,
                micro_args.iters,
                args.repeats,
                seed);
            append_row(
                rows,
                args,
                "core_mat",
                "MAT_RESHAPE",
                "to_column_view",
                "headers_baseline",
                "CV_8U",
                1,
                shape_name,
                cvh_ms,
                opencv_ms,
                "micro_iters_x1000");
        }
    }
}

void run_cvh_binary(CoreBinaryOpId op, const cvh::Mat& a, const cvh::Mat& b, cvh::Mat& dst)
{
    switch (op)
    {
        case CoreBinaryOpId::Add:
            cvh::add(a, b, dst);
            return;
        case CoreBinaryOpId::Subtract:
            cvh::subtract(a, b, dst);
            return;
        case CoreBinaryOpId::Multiply:
            cvh::multiply(a, b, dst);
            return;
        case CoreBinaryOpId::Divide:
            cvh::divide(a, b, dst);
            return;
    }
}

void require_correct(bool correct, const std::string& case_name)
{
    if (!correct)
    {
        std::cerr << "OpenCV correctness gate failed: " << case_name << "\n";
        std::exit(3);
    }
}

void append_core_compute_cases(const Args& args, std::vector<CompareRow>& rows)
{
    constexpr std::uint32_t seed_a = 0xB101u;
    constexpr std::uint32_t seed_b = 0xB202u;
    const std::vector<std::pair<CoreBinaryOpId, std::string>> binary_ops = {
        {CoreBinaryOpId::Add, "ADD"},
        {CoreBinaryOpId::Subtract, "SUBTRACT"},
        {CoreBinaryOpId::Multiply, "MULTIPLY"},
        {CoreBinaryOpId::Divide, "DIVIDE"},
    };
    const std::vector<std::pair<DepthId, std::string>> depths = {
        {DepthId::U8, "CV_8U"},
        {DepthId::F32, "CV_32F"},
    };

    for (const auto& shape : build_shapes(args.profile))
    {
        const std::string shape_name = shape_string(shape);
        for (const auto& depth_case : depths)
        {
            for (const int channels : {1, 3})
            {
                const int type = CV_MAKETYPE(
                    depth_case.first == DepthId::U8 ? CV_8U : CV_32F,
                    channels);
                cvh::Mat a({shape.rows, shape.cols}, type);
                cvh::Mat b({shape.rows, shape.cols}, type);
                fill_by_depth(a, depth_case.first, seed_a);
                fill_by_depth(b, depth_case.first, seed_b);

                for (const auto& op_case : binary_ops)
                {
                    cvh::Mat dst;
                    run_cvh_binary(op_case.first, a, b, dst);
                    const std::uint64_t output_bytes =
                        static_cast<std::uint64_t>(dst.total()) * dst.elemSize();
                    require_correct(
                        validate_opencv_binary(
                            op_case.first,
                            shape.rows,
                            shape.cols,
                            depth_case.first,
                            channels,
                            seed_a,
                            seed_b,
                            dst.data,
                            output_bytes),
                        op_case.second + "/" + depth_case.second + "C" + std::to_string(channels) + "/" + shape_name);

                    cvh::cpu::reset_last_dispatch_tag();
                    const double cvh_ms = measure_cvh_mat_ms(
                        [&]() { run_cvh_binary(op_case.first, a, b, dst); },
                        dst,
                        args);
                    const cvh::cpu::DispatchTag cvh_dispatch_tag =
                        cvh::cpu::last_dispatch_tag();
                    const double opencv_ms = bench_opencv_binary(
                        op_case.first,
                        shape.rows,
                        shape.cols,
                        depth_case.first,
                        channels,
                        args.warmup,
                        args.iters,
                        args.repeats,
                        seed_a,
                        seed_b);
                    append_observed_row(
                        rows,
                        args,
                        "core_mat",
                        op_case.second,
                        "mat_mat_continuous",
                        cvh_dispatch_tag == cvh::cpu::DispatchTag::Unknown
                            ? "headers_baseline"
                            : cvh::cpu::dispatch_tag_name(cvh_dispatch_tag),
                        depth_case.second,
                        channels,
                        shape_name,
                        cvh_ms,
                        opencv_ms,
                        op_case.first == CoreBinaryOpId::Divide && depth_case.first == DepthId::U8
                            ? "correctness=upstream_pass;u8_divide_abs_tolerance=1"
                            : "correctness=upstream_pass");
                }

                cvh::Mat transposed = cvh::transpose(a);
                const std::uint64_t transpose_bytes =
                    static_cast<std::uint64_t>(transposed.total()) * transposed.elemSize();
                require_correct(
                    validate_opencv_transpose(
                        shape.rows,
                        shape.cols,
                        depth_case.first,
                        channels,
                        seed_a,
                        transposed.data,
                        transpose_bytes),
                    "TRANSPOSE/" + depth_case.second + "C" + std::to_string(channels) + "/" + shape_name);
                cvh::cpu::reset_last_dispatch_tag();
                const double cvh_ms = measure_cvh_mat_ms(
                    [&]() { transposed = cvh::transpose(a); },
                    transposed,
                    args);
                const double opencv_ms = bench_opencv_transpose(
                    shape.rows,
                    shape.cols,
                    depth_case.first,
                    channels,
                    args.warmup,
                    args.iters,
                    args.repeats,
                    seed_a);
                append_observed_row(
                    rows,
                    args,
                    "core_mat",
                    "TRANSPOSE",
                    "continuous",
                    channels == 3 ? "transpose_interleaved_c3" : "transpose_tiled",
                    depth_case.second,
                    channels,
                    shape_name,
                    cvh_ms,
                    opencv_ms,
                    "correctness=upstream_pass");
            }
        }
    }

}

void append_core_convert_scale_abs_cases(
    const Args& args, std::vector<CompareRow>& rows)
{
    constexpr std::uint32_t seed = 0x51A7u;
    for (const auto& shape : build_shapes(args.profile))
    {
        cvh::Mat src({shape.rows, shape.cols}, CV_32FC3);
        cvh::Mat dst;
        fill_by_depth(src, DepthId::F32, seed);
        cvh::convertScaleAbs(src, dst, 1.5, 2.0);
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_mat_ms(
            [&]() { cvh::convertScaleAbs(src, dst, 1.5, 2.0); },
            dst,
            args);
        const double opencv_ms = bench_opencv_phase1(
            Phase1OpId::ConvertScaleAbs,
            shape.rows,
            shape.cols,
            args.warmup,
            args.iters,
            args.repeats,
            seed);
        append_observed_row(
            rows,
            args,
            "core_mat",
            "CONVERT_SCALE_ABS",
            "f32c3_to_u8c3",
            "phase1_public_header",
            "CV_32F",
            3,
            shape_string(shape),
            cvh_ms,
            opencv_ms,
            "diagnostic_candidate;checksum=enabled");
    }
}

cvh::Mat make_core_mat_neon_source(int rows,
                                   int cols,
                                   DepthId depth,
                                   int channels,
                                   bool roi,
                                   std::uint32_t seed,
                                   cvh::Mat& owner)
{
    owner.create(
        {rows + (roi ? 2 : 0), cols + (roi ? 3 : 0)},
        CV_MAKETYPE(depth == DepthId::U8 ? CV_8U : CV_32F, channels));
    fill_by_depth(owner, depth, seed);
    if (!roi)
    {
        return owner;
    }
    return owner(
        cvh::Range(1, rows + 1),
        cvh::Range(1, cols + 1));
}

void append_core_mat_neon_cases_for_shape(const Args& args,
                                          const ShapeCase& shape,
                                          bool roi,
                                          std::vector<CompareRow>& rows)
{
    constexpr std::uint32_t seed_a = 0xC301u;
    constexpr std::uint32_t seed_b = 0xC402u;
    const std::string layout = roi ? "roi" : "continuous";
    const std::string shape_name = shape_string(shape);
    std::uint64_t output_checksum = 0;
    const std::string note =
        "focused=core_mat_neon;correctness=opencv_contract;layout=" + layout;

    cvh::Mat f32_owner;
    cvh::Mat f32_peer_owner;
    const cvh::Mat f32 = make_core_mat_neon_source(
        shape.rows, shape.cols, DepthId::F32, 1, roi, seed_a, f32_owner);
    const cvh::Mat f32_peer = make_core_mat_neon_source(
        shape.rows, shape.cols, DepthId::F32, 1, roi, seed_b, f32_peer_owner);

    struct ReduceCase
    {
        CoreMatNeonOpId id;
        const char* variant;
        int axis;
        int rtype;
    };
    const ReduceCase reduce_cases[] = {
        {CoreMatNeonOpId::ReduceSumAxis0, "sum_axis0", 0, cvh::REDUCE_SUM},
        {CoreMatNeonOpId::ReduceSumAxis1, "sum_axis1", 1, cvh::REDUCE_SUM},
        {CoreMatNeonOpId::ReduceAvgAxis0, "avg_axis0", 0, cvh::REDUCE_AVG},
        {CoreMatNeonOpId::ReduceAvgAxis1, "avg_axis1", 1, cvh::REDUCE_AVG},
        {CoreMatNeonOpId::ReduceSum2Axis0, "sum2_axis0", 0, cvh::REDUCE_SUM2},
        {CoreMatNeonOpId::ReduceSum2Axis1, "sum2_axis1", 1, cvh::REDUCE_SUM2},
    };
    for (const ReduceCase& reduce_case : reduce_cases)
    {
        cvh::Mat dst;
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_mat_ms(
            [&]() {
                cvh::reduce(
                    f32,
                    dst,
                    reduce_case.axis,
                    reduce_case.rtype,
                    CV_32F);
            },
            dst,
            args, &output_checksum);
        const double opencv_ms = bench_opencv_core_mat_neon(
            reduce_case.id,
            shape.rows,
            shape.cols,
            1,
            roi,
            args.warmup,
            args.iters,
            args.repeats,
            seed_a,
            seed_b);
        append_observed_row(
            rows, args, "core_mat", "REDUCE", reduce_case.variant,
            "reduction_axis", "CV_32F", 1, shape_name,
            cvh_ms, opencv_ms, note + ";checksum=" + std::to_string(output_checksum));
        rows.back().layout = layout;
    }

    struct NormCase
    {
        CoreMatNeonOpId id;
        const char* variant;
        int norm_type;
        bool difference;
    };
    const NormCase norm_cases[] = {
        {CoreMatNeonOpId::NormInf, "inf_single", cvh::NORM_INF, false},
        {CoreMatNeonOpId::NormL1, "l1_single", cvh::NORM_L1, false},
        {CoreMatNeonOpId::NormL2, "l2_single", cvh::NORM_L2, false},
        {CoreMatNeonOpId::NormInfDiff, "inf_diff", cvh::NORM_INF, true},
        {CoreMatNeonOpId::NormL1Diff, "l1_diff", cvh::NORM_L1, true},
        {CoreMatNeonOpId::NormL2Diff, "l2_diff", cvh::NORM_L2, true},
    };
    for (const NormCase& norm_case : norm_cases)
    {
        double value = 0.0;
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_ms(
            [&]() {
                value = norm_case.difference
                    ? cvh::norm(f32, f32_peer, norm_case.norm_type)
                    : cvh::norm(f32, norm_case.norm_type);
            },
            [&]() {
                return cvh_bench::common::checksum_bytes(
                    reinterpret_cast<const uchar*>(&value), sizeof(value));
            },
            args, &output_checksum);
        const double opencv_ms = bench_opencv_core_mat_neon(
            norm_case.id,
            shape.rows,
            shape.cols,
            1,
            roi,
            args.warmup,
            args.iters,
            args.repeats,
            seed_a,
            seed_b);
        append_observed_row(
            rows, args, "core_mat", "NORM", norm_case.variant,
            "reduction_norm", "CV_32F", 1, shape_name,
            cvh_ms, opencv_ms, note + ";checksum=" + std::to_string(output_checksum));
        rows.back().layout = layout;
    }

    struct NormalizeCase
    {
        CoreMatNeonOpId id;
        const char* variant;
        int norm_type;
    };
    const NormalizeCase normalize_cases[] = {
        {CoreMatNeonOpId::NormalizeInf, "inf", cvh::NORM_INF},
        {CoreMatNeonOpId::NormalizeL1, "l1", cvh::NORM_L1},
        {CoreMatNeonOpId::NormalizeL2, "l2", cvh::NORM_L2},
    };
    for (const NormalizeCase& normalize_case : normalize_cases)
    {
        cvh::Mat dst;
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_mat_ms(
            [&]() {
                cvh::normalize(
                    f32,
                    dst,
                    1.0,
                    0.0,
                    normalize_case.norm_type,
                    CV_32F);
            },
            dst,
            args, &output_checksum);
        const double opencv_ms = bench_opencv_core_mat_neon(
            normalize_case.id,
            shape.rows,
            shape.cols,
            1,
            roi,
            args.warmup,
            args.iters,
            args.repeats,
            seed_a,
            seed_b);
        append_observed_row(
            rows, args, "core_mat", "NORMALIZE", normalize_case.variant,
            "normalize", "CV_32F", 1, shape_name,
            cvh_ms, opencv_ms, note + ";checksum=" + std::to_string(output_checksum));
        rows.back().layout = layout;
    }

    for (const int channels : {1, 3})
    {
        cvh::Mat owner;
        const cvh::Mat src = make_core_mat_neon_source(
            shape.rows,
            shape.cols,
            DepthId::F32,
            channels,
            roi,
            seed_a,
            owner);
        cvh::Scalar mean;
        cvh::Scalar stddev;
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_ms(
            [&]() { cvh::meanStdDev(src, mean, stddev); },
            [&]() {
                double values[8];
                for (int channel = 0; channel < channels; ++channel)
                {
                    values[2 * channel] = mean[channel];
                    values[2 * channel + 1] = stddev[channel];
                }
                return cvh_bench::common::checksum_bytes(
                    reinterpret_cast<const uchar*>(values), 2 * channels * sizeof(double));
            },
            args, &output_checksum);
        const double opencv_ms = bench_opencv_core_mat_neon(
            CoreMatNeonOpId::MeanStdDev,
            shape.rows,
            shape.cols,
            channels,
            roi,
            args.warmup,
            args.iters,
            args.repeats,
            seed_a,
            seed_b);
        append_observed_row(
            rows, args, "core_mat", "MEAN_STDDEV",
            "f32c" + std::to_string(channels),
            "stable_statistics", "CV_32F", channels, shape_name,
            cvh_ms, opencv_ms, note + ";checksum=" + std::to_string(output_checksum));
        rows.back().layout = layout;
    }

    for (const int channels : {1, 3, 4})
    {
        cvh::Mat owner;
        const cvh::Mat src = make_core_mat_neon_source(
            shape.rows,
            shape.cols,
            DepthId::U8,
            channels,
            roi,
            seed_a,
            owner);
        struct RotateCase
        {
            CoreMatNeonOpId id;
            const char* variant;
            int code;
        };
        const RotateCase rotate_cases[] = {
            {CoreMatNeonOpId::Rotate90Clockwise,
             "clockwise", cvh::ROTATE_90_CLOCKWISE},
            {CoreMatNeonOpId::Rotate90CounterClockwise,
             "counterclockwise", cvh::ROTATE_90_COUNTERCLOCKWISE},
        };
        for (const RotateCase& rotate_case : rotate_cases)
        {
            cvh::Mat dst;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::rotate(src, dst, rotate_case.code); },
                dst,
                args, &output_checksum);
            const double opencv_ms = bench_opencv_core_mat_neon(
                rotate_case.id,
                shape.rows,
                shape.cols,
                channels,
                roi,
                args.warmup,
                args.iters,
                args.repeats,
                seed_a,
                seed_b);
            append_observed_row(
                rows, args, "core_mat", "ROTATE90",
                std::string(rotate_case.variant) + "_u8c" +
                    std::to_string(channels),
                "rotate90", "CV_8U", channels, shape_name,
                cvh_ms, opencv_ms, note + ";checksum=" + std::to_string(output_checksum));
            rows.back().layout = layout;
        }

        cvh::Mat dst;
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_mat_ms(
            [&]() {
                cvh::inRange(
                    src,
                    cvh::Scalar::all(64.0),
                    cvh::Scalar::all(192.0),
                    dst);
            },
            dst,
            args, &output_checksum);
        const double opencv_ms = bench_opencv_core_mat_neon(
            CoreMatNeonOpId::InRangeScalar,
            shape.rows,
            shape.cols,
            channels,
            roi,
            args.warmup,
            args.iters,
            args.repeats,
            seed_a,
            seed_b);
        append_observed_row(
            rows, args, "core_mat", "IN_RANGE",
            "scalar_bounds_u8c" + std::to_string(channels),
            "inrange_scalar", "CV_8U", channels, shape_name,
            cvh_ms, opencv_ms, note + ";checksum=" + std::to_string(output_checksum));
        rows.back().layout = layout;
    }
}

void append_core_mat_neon_cases(const Args& args,
                                std::vector<CompareRow>& rows)
{
    for (const ShapeCase& shape : build_shapes(args.profile))
    {
        append_core_mat_neon_cases_for_shape(args, shape, false, rows);
    }
    append_core_mat_neon_cases_for_shape(
        args, ShapeCase {479, 641}, true, rows);
}

void append_gemm_compare_cases(
    const Args& args,
    std::vector<CompareRow>& rows)
{
    constexpr std::uint32_t seed_a = 0xB101u;
    constexpr std::uint32_t seed_b = 0xB202u;
    struct GemmCase
    {
        const char* name;
        int m;
        int k;
        int n;
    };

    std::vector<GemmCase> gemm_cases {
        {"square_128", 128, 128, 128},
        {"skinny_m32_k512_n64", 32, 512, 64},
        {"wide_m256_k32_n256", 256, 32, 256},
    };
    if (args.profile == "stable" || args.profile == "full")
    {
        gemm_cases.push_back(
            {"square_256", 256, 256, 256});
    }
    if (args.profile == "full")
    {
        gemm_cases.push_back(
            {"square_512", 512, 512, 512});
    }

    for (const GemmCase& gemm_case : gemm_cases)
    {
        cvh::Mat a(
            {gemm_case.m, gemm_case.k}, CV_32F);
        cvh::Mat b(
            {gemm_case.k, gemm_case.n}, CV_32F);
        fill_f32(a, seed_a);
        fill_f32(b, seed_b);

        Args gemm_args = args;
        const std::uint64_t work =
            static_cast<std::uint64_t>(gemm_case.m) *
            static_cast<std::uint64_t>(gemm_case.k) *
            static_cast<std::uint64_t>(gemm_case.n);
        if (work > (16u << 20))
        {
            gemm_args.iters = std::min(
                args.iters,
                std::max(
                    1,
                    static_cast<int>((16u << 20) / work)));
            gemm_args.warmup = std::min(args.warmup, 1);
        }

        cvh::Mat dst = cvh::gemm(a, b);
        const std::uint64_t output_bytes =
            static_cast<std::uint64_t>(dst.total()) * dst.elemSize();
        require_correct(
            validate_opencv_gemm(
                gemm_case.m,
                gemm_case.k,
                gemm_case.n,
                seed_a,
                seed_b,
                dst.data,
                output_bytes),
            "GEMM/NN/" + std::string(gemm_case.name));
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_mat_ms([&]() { dst = cvh::gemm(a, b); }, dst, gemm_args);
        const cvh::cpu::DispatchTag gemm_dispatch_tag =
            cvh::cpu::last_dispatch_tag();
        const double opencv_ms = bench_opencv_gemm(
            gemm_case.m,
            gemm_case.k,
            gemm_case.n,
            gemm_args.warmup,
            gemm_args.iters,
            gemm_args.repeats,
            seed_a,
            seed_b);
        append_row(
            rows,
            args,
            "core_mat",
            "GEMM",
            "fp32_nn_end_to_end",
            gemm_dispatch_tag == cvh::cpu::DispatchTag::Unknown
                ? "headers_baseline"
                : cvh::cpu::dispatch_tag_name(gemm_dispatch_tag),
            "CV_32F",
            1,
            std::to_string(gemm_case.m) + "x" +
                std::to_string(gemm_case.k) + "x" +
                std::to_string(gemm_case.n),
            cvh_ms,
            opencv_ms,
            "correctness=upstream_pass;shape=" +
                std::string(gemm_case.name) +
                ";component=public_end_to_end;iters=" +
                std::to_string(gemm_args.iters));
        rows.back().algorithm_path = "gemm_nn";
        rows.back().kernel_route = observed_kernel_route();

        const cvh::GemmPackedB packed_b = cvh::gemm_pack_b(b);
        dst = cvh::gemm(a, packed_b);
        require_correct(
            validate_opencv_gemm(
                gemm_case.m,
                gemm_case.k,
                gemm_case.n,
                seed_a,
                seed_b,
                dst.data,
                output_bytes),
            "GEMM/NN/pack_once/" +
                std::string(gemm_case.name));
        cvh::cpu::reset_last_dispatch_tag();
        const double packed_cvh_ms =
            measure_cvh_mat_ms([&]() { dst = cvh::gemm(a, packed_b); }, dst, gemm_args);
        const cvh::cpu::DispatchTag packed_gemm_dispatch_tag =
            cvh::cpu::last_dispatch_tag();
        const double packed_opencv_ms = bench_opencv_gemm_prepack(
            gemm_case.m,
            gemm_case.k,
            gemm_case.n,
            gemm_args.warmup,
            gemm_args.iters,
            gemm_args.repeats,
            seed_a,
            seed_b);
        append_row(
            rows,
            args,
            "core_mat",
            "GEMM",
            "fp32_nn_pack_once",
            packed_gemm_dispatch_tag == cvh::cpu::DispatchTag::Unknown
                ? "headers_baseline"
                : cvh::cpu::dispatch_tag_name(packed_gemm_dispatch_tag),
            "CV_32F",
            1,
            std::to_string(gemm_case.m) + "x" +
                std::to_string(gemm_case.k) + "x" +
                std::to_string(gemm_case.n),
            packed_cvh_ms,
            packed_opencv_ms,
            "correctness=upstream_pass;shape=" +
                std::string(gemm_case.name) +
                ";component=public_pack_once;"
                "opencv_reuses_B_without_public_pack_handle;iters=" +
                std::to_string(gemm_args.iters));
        rows.back().algorithm_path = "gemm_nn_packed_b";
        rows.back().kernel_route = observed_kernel_route();
    }
}

void append_imgproc_cases(const Args& args, std::vector<CompareRow>& rows)
{
    constexpr std::uint32_t seed = 0xC001u;
    for (const auto& shape : build_shapes(args.profile))
    {
        const std::string shape_name = shape_string(shape);
        {
            cvh::Mat src({shape.rows * 2, shape.cols * 2}, CV_8UC1);
            cvh::Mat dst;
            fill_u8(src, seed);
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::resize(src, dst, cvh::Size(shape.cols, shape.rows), 0.0, 0.0, cvh::INTER_LINEAR); },
                dst,
                args);
            require_opencv_ui_dispatch("RESIZE", "linear_half_u8c1");
            const double opencv_ms = bench_opencv_resize_linear_half(
                shape.rows, shape.cols, args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "RESIZE", "linear_half_u8c1", "resize_linear", "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC3);
            cvh::Mat dst;
            fill_u8(src, seed);
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::cvtColor(src, dst, cvh::COLOR_BGR2GRAY); },
                dst,
                args);
            require_opencv_ui_dispatch("CVTCOLOR", "BGR2GRAY_u8");
            const double opencv_ms = bench_opencv_cvtcolor_bgr2gray(
                shape.rows, shape.cols, args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "CVTCOLOR", "BGR2GRAY_u8", "cvtcolor_bgr2gray", "CV_8U", 3, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC1);
            cvh::Mat dst;
            fill_u8(src, seed);
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::threshold(src, dst, 127.0, 255.0, cvh::THRESH_BINARY); },
                dst,
                args);
            const double opencv_ms = bench_opencv_threshold_binary(
                shape.rows, shape.cols, args.warmup, args.iters, args.repeats, seed);
            append_row(rows, args, "imgproc", "THRESHOLD", "binary_u8", "headers_baseline", "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC1);
            cvh::Mat dst;
            fill_u8(src, seed);
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::GaussianBlur(src, dst, cvh::Size(5, 5), 0.0, 0.0, cvh::BORDER_REPLICATE); },
                dst,
                args);
            const double opencv_ms = bench_opencv_gaussian(shape.rows, shape.cols, DepthId::U8, 1, 5, args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "GAUSSIAN", "5x5_replicate", cvh::detail::last_gaussianblur_dispatch_path(), "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC1);
            cvh::Mat dst;
            fill_u8(src, seed);
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::boxFilter(src, dst, -1, cvh::Size(3, 3), cvh::Point(-1, -1), true, cvh::BORDER_REPLICATE); },
                dst,
                args);
            const double opencv_ms = bench_opencv_box(shape.rows, shape.cols, DepthId::U8, 1, 3, args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "BOX_FILTER", "3x3_replicate", cvh::detail::last_boxfilter_dispatch_path(), "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC1);
            cvh::Mat lut({256, 1}, CV_8UC1);
            cvh::Mat dst;
            fill_u8(src, seed);
            for (int i = 0; i < 256; ++i)
            {
                lut.data[i] = static_cast<uchar>(255 - i);
            }
            const double cvh_ms = measure_cvh_mat_ms([&]() { cvh::LUT(src, lut, dst); }, dst, args);
            const double opencv_ms = bench_opencv_lut(shape.rows, shape.cols, 1, args.warmup, args.iters, args.repeats, seed);
            append_row(rows, args, "imgproc", "LUT", "invert_u8", "header_fastpath", "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC1);
            cvh::Mat dst;
            fill_u8(src, seed);
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::copyMakeBorder(src, dst, 2, 2, 2, 2, cvh::BORDER_REPLICATE, cvh::Scalar::all(0.0)); },
                dst,
                args);
            const double opencv_ms = bench_opencv_copy_make_border(shape.rows, shape.cols, DepthId::U8, 1, 2, 2, 2, 2, args.warmup, args.iters, args.repeats, seed);
            append_row(rows, args, "imgproc", "COPY_MAKE_BORDER", "2px_replicate", "header_fastpath", "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC1);
            cvh::Mat dst;
            cvh::Mat kernel({3, 3}, CV_32FC1);
            float* values = reinterpret_cast<float*>(kernel.data);
            const float kernel_values[9] = {0.0f, 0.25f, 0.0f, 0.25f, 0.0f, 0.25f, 0.0f, 0.25f, 0.0f};
            std::copy(kernel_values, kernel_values + 9, values);
            fill_u8(src, seed);
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::filter2D(src, dst, -1, kernel, cvh::Point(-1, -1), 0.0, cvh::BORDER_REPLICATE); },
                dst,
                args);
            const double opencv_ms = bench_opencv_filter2d(
                shape.rows, shape.cols, DepthId::U8, 1, args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "FILTER2D", "3x3_replicate", cvh::detail::last_filter2d_algorithm_path(), "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC1);
            cvh::Mat dst;
            cvh::Mat kernel_x({1, 3}, CV_32FC1);
            cvh::Mat kernel_y({3, 1}, CV_32FC1);
            float* kx = reinterpret_cast<float*>(kernel_x.data);
            float* ky = reinterpret_cast<float*>(kernel_y.data);
            kx[0] = 0.25f;
            kx[1] = 0.5f;
            kx[2] = 0.25f;
            ky[0] = 0.25f;
            ky[1] = 0.5f;
            ky[2] = 0.25f;
            fill_u8(src, seed);
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::sepFilter2D(src, dst, -1, kernel_x, kernel_y, cvh::Point(-1, -1), 0.0, cvh::BORDER_REPLICATE); },
                dst,
                args);
            const double opencv_ms = bench_opencv_sep_filter2d(
                shape.rows, shape.cols, DepthId::U8, 1, args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "SEP_FILTER2D", "3x3_replicate", cvh::detail::last_sepfilter2d_algorithm_path(), "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC1);
            cvh::Mat dst;
            fill_u8(src, seed);
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::Sobel(src, dst, CV_32F, 1, 0, 3, 1.0, 0.0, cvh::BORDER_REPLICATE); },
                dst,
                args);
            const double opencv_ms = bench_opencv_sobel(shape.rows, shape.cols, 1, args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "SOBEL", "dx1_ksize3_replicate", "derivative_convolve", "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC1);
            cvh::Mat dst;
            fill_u8(src, seed);
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms([&]() { cvh::Canny(src, dst, 50.0, 130.0, 3, false); }, dst, args);
            const double opencv_ms = bench_opencv_canny(shape.rows, shape.cols, args.warmup, args.iters, args.repeats, seed, 50.0, 130.0, 3, false);
            append_observed_row(rows, args, "imgproc", "CANNY", "aperture3_l1", cvh::detail::last_canny_algorithm_path(), "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC1);
            cvh::Mat dst;
            fill_u8(src, seed);
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::erode(src, dst, cvh::Mat(), cvh::Point(-1, -1), 1, cvh::BORDER_REPLICATE); },
                dst,
                args);
            const double opencv_ms = bench_opencv_erode(shape.rows, shape.cols, 1, args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "ERODE", "3x3_replicate", "morph_rect3x3", "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC1);
            cvh::Mat dst;
            fill_u8(src, seed);
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::dilate(src, dst, cvh::Mat(), cvh::Point(-1, -1), 1, cvh::BORDER_REPLICATE); },
                dst,
                args);
            const double opencv_ms = bench_opencv_dilate(shape.rows, shape.cols, 1, args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "DILATE", "3x3_replicate", "morph_rect3x3", "CV_8U", 1, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC1);
            cvh::Mat dst;
            cvh::Mat transform({2, 3}, CV_32FC1);
            float* m = reinterpret_cast<float*>(transform.data);
            m[0] = 1.0f;
            m[1] = 0.0f;
            m[2] = -1.25f;
            m[3] = 0.0f;
            m[4] = 1.0f;
            m[5] = 0.75f;
            fill_u8(src, seed);
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() {
                    cvh::warpAffine(
                        src,
                        dst,
                        transform,
                        cvh::Size(shape.cols, shape.rows),
                        cvh::INTER_LINEAR | cvh::WARP_INVERSE_MAP,
                        cvh::BORDER_REPLICATE,
                        cvh::Scalar::all(0.0));
                },
                dst,
                args);
            const double opencv_ms = bench_opencv_warp_affine(
                shape.rows, shape.cols, DepthId::U8, 1, args.warmup, args.iters, args.repeats, seed);
            append_observed_row(
                rows,
                args,
                "imgproc",
                "WARP_AFFINE",
                "linear_inverse_replicate",
                cvh::detail::last_warp_affine_algorithm_path(),
                "CV_8U",
                1,
                shape_name,
                cvh_ms,
                opencv_ms,
                "U8 linear path uses fixed coordinate blocks and shared sampling");
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC3);
            fill_u8(src, seed);
            cvh::Mat map_x({shape.rows, shape.cols}, CV_32FC1);
            cvh::Mat map_y({shape.rows, shape.cols}, CV_32FC1);
            for (int row = 0; row < shape.rows; ++row)
            {
                for (int col = 0; col < shape.cols; ++col)
                {
                    map_x.at<float>(row, col) =
                        static_cast<float>(col) + 0.28125f;
                    map_y.at<float>(row, col) =
                        static_cast<float>(row) - 0.34375f;
                }
            }
            cvh::Mat fixed_coordinates;
            cvh::Mat fixed_fractions;
            cvh::convertMaps(
                map_x,
                map_y,
                fixed_coordinates,
                fixed_fractions,
                CV_16SC2);
            struct RemapCase
            {
                GeometrySamplingBenchOpId op;
                const char* variant;
                bool fixed;
            };
            for (const RemapCase& remap_case :
                 {RemapCase{
                      GeometrySamplingBenchOpId::RemapFloatLinear,
                      "float_linear_u8c3",
                      false},
                  RemapCase{
                      GeometrySamplingBenchOpId::RemapFixedLinear,
                      "fixed_linear_u8c3",
                      true}})
            {
                cvh::Mat dst;
                cvh::cpu::reset_last_dispatch_tag();
                const double cvh_ms = measure_cvh_mat_ms(
                    [&]() {
                        cvh::remap(
                            src,
                            dst,
                            remap_case.fixed
                                ? fixed_coordinates
                                : map_x,
                            remap_case.fixed
                                ? fixed_fractions
                                : map_y,
                            cvh::INTER_LINEAR,
                            cvh::BORDER_REFLECT_101);
                    },
                    dst,
                    args);
                const double opencv_ms =
                    bench_opencv_geometry_sampling(
                        remap_case.op,
                        shape.rows,
                        shape.cols,
                        args.warmup,
                        args.iters,
                        args.repeats,
                        seed);
                append_observed_row(
                    rows,
                    args,
                    "imgproc",
                    "REMAP",
                    remap_case.variant,
                    cvh::detail::last_remap_algorithm_path(),
                    "CV_8U",
                    3,
                    shape_name,
                    cvh_ms,
                    opencv_ms,
                    "Shared fixed coordinate block and U8 bilinear sampling path");
            }
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC3);
            fill_u8(src, seed);
            cvh::Mat matrix({3, 3}, CV_64FC1);
            matrix.setTo(cvh::Scalar::all(0.0));
            matrix.at<double>(0, 0) = 1.0;
            matrix.at<double>(0, 1) = 0.01;
            matrix.at<double>(0, 2) = 0.25;
            matrix.at<double>(1, 0) = -0.005;
            matrix.at<double>(1, 1) = 1.0;
            matrix.at<double>(1, 2) = 0.5;
            matrix.at<double>(2, 0) = 0.00002;
            matrix.at<double>(2, 1) = -0.00003;
            matrix.at<double>(2, 2) = 1.0;
            cvh::Mat dst;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() {
                    cvh::warpPerspective(
                        src,
                        dst,
                        matrix,
                        cvh::Size(shape.cols, shape.rows),
                        cvh::INTER_LINEAR | cvh::WARP_INVERSE_MAP,
                        cvh::BORDER_REFLECT_101);
                },
                dst,
                args);
            const double opencv_ms =
                bench_opencv_geometry_sampling(
                    GeometrySamplingBenchOpId::WarpPerspectiveLinear,
                    shape.rows,
                    shape.cols,
                    args.warmup,
                    args.iters,
                    args.repeats,
                    seed);
            append_observed_row(
                rows,
                args,
                "imgproc",
                "WARP_PERSPECTIVE",
                "projective_linear_u8c3",
                "projective_c3_table",
                "CV_8U",
                3,
                shape_name,
                cvh_ms,
                opencv_ms,
                "Projective U8 C3 sampling with exact bilinear table");
        }

        {
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC3);
            fill_u8(src, seed);
            cvh::Mat dst;
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() {
                    cvh::getRectSubPix(
                        src,
                        cvh::Size(shape.cols, shape.rows),
                        cvh::Point2f(
                            (static_cast<float>(shape.cols) - 1.0f) * 0.5f,
                            (static_cast<float>(shape.rows) - 1.0f) * 0.5f),
                        dst);
                },
                dst,
                args);
            const double opencv_ms =
                bench_opencv_geometry_sampling(
                    GeometrySamplingBenchOpId::GetRectSubPix,
                    shape.rows,
                    shape.cols,
                    args.warmup,
                    args.iters,
                    args.repeats,
                    seed);
            append_row(
                rows,
                args,
                "imgproc",
                "GET_RECT_SUB_PIX",
                "full_frame_u8c3",
                "public_header_scalar",
                "CV_8U",
                3,
                shape_name,
                cvh_ms,
                opencv_ms,
                "no qualified SIMD fast path");
        }
    }
}

void append_imgproc_type_channel_cases(const Args& args, std::vector<CompareRow>& rows)
{
    if (args.profile == "quick")
    {
        return;
    }

    constexpr std::uint32_t seed = 0xD101u;
    const ShapeCase shape {480, 640};
    const std::string shape_name = shape_string(shape);
    struct TypeCase
    {
        DepthId depth;
        const char* depth_name;
        int channels;
    };
    const TypeCase type_cases[] = {
        {DepthId::U8, "CV_8U", 3},
        {DepthId::U8, "CV_8U", 4},
        {DepthId::F32, "CV_32F", 1},
        {DepthId::F32, "CV_32F", 3},
        {DepthId::F32, "CV_32F", 4},
    };

    cvh::Mat kernel({3, 3}, CV_32FC1);
    float* kernel_values = reinterpret_cast<float*>(kernel.data);
    const float filter_values[9] = {0.0f, 0.25f, 0.0f, 0.25f, 0.0f, 0.25f, 0.0f, 0.25f, 0.0f};
    std::copy(filter_values, filter_values + 9, kernel_values);
    cvh::Mat kernel_x({1, 3}, CV_32FC1);
    cvh::Mat kernel_y({3, 1}, CV_32FC1);
    float* kx = reinterpret_cast<float*>(kernel_x.data);
    float* ky = reinterpret_cast<float*>(kernel_y.data);
    kx[0] = ky[0] = 0.25f;
    kx[1] = ky[1] = 0.5f;
    kx[2] = ky[2] = 0.25f;

    for (const auto& type_case : type_cases)
    {
        const int type = CV_MAKETYPE(
            type_case.depth == DepthId::U8 ? CV_8U : CV_32F,
            type_case.channels);
        const std::string suffix =
            std::string(type_case.depth == DepthId::U8 ? "u8c" : "f32c") +
            std::to_string(type_case.channels);
        cvh::Mat src({shape.rows, shape.cols}, type);
        fill_by_depth(src, type_case.depth, seed + static_cast<std::uint32_t>(type_case.channels));

        {
            cvh::Mat dst;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::GaussianBlur(src, dst, cvh::Size(5, 5), 0.0, 0.0, cvh::BORDER_REPLICATE); },
                dst,
                args);
            const double opencv_ms = bench_opencv_gaussian(
                shape.rows, shape.cols, type_case.depth, type_case.channels, 5,
                args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "GAUSSIAN", "5x5_replicate_" + suffix,
                                cvh::detail::last_gaussianblur_dispatch_path(), type_case.depth_name,
                                type_case.channels, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat dst;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::boxFilter(src, dst, -1, cvh::Size(3, 3), cvh::Point(-1, -1), true, cvh::BORDER_REPLICATE); },
                dst,
                args);
            const double opencv_ms = bench_opencv_box(
                shape.rows, shape.cols, type_case.depth, type_case.channels, 3,
                args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "BOX_FILTER", "3x3_replicate_" + suffix,
                                cvh::detail::last_boxfilter_dispatch_path(), type_case.depth_name,
                                type_case.channels, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat dst;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::copyMakeBorder(src, dst, 2, 2, 2, 2, cvh::BORDER_REPLICATE, cvh::Scalar::all(0.0)); },
                dst,
                args);
            const double opencv_ms = bench_opencv_copy_make_border(
                shape.rows, shape.cols, type_case.depth, type_case.channels, 2, 2, 2, 2,
                args.warmup, args.iters, args.repeats, seed);
            append_row(rows, args, "imgproc", "COPY_MAKE_BORDER", "2px_replicate_" + suffix,
                       "header_fastpath", type_case.depth_name, type_case.channels,
                       shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat dst;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::filter2D(src, dst, -1, kernel, cvh::Point(-1, -1), 0.0, cvh::BORDER_REPLICATE); },
                dst,
                args);
            const double opencv_ms = bench_opencv_filter2d(
                shape.rows, shape.cols, type_case.depth, type_case.channels,
                args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "FILTER2D", "3x3_replicate_" + suffix,
                                cvh::detail::last_filter2d_algorithm_path(), type_case.depth_name, type_case.channels,
                                shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat dst;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::sepFilter2D(src, dst, -1, kernel_x, kernel_y, cvh::Point(-1, -1), 0.0, cvh::BORDER_REPLICATE); },
                dst,
                args);
            const double opencv_ms = bench_opencv_sep_filter2d(
                shape.rows, shape.cols, type_case.depth, type_case.channels,
                args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "SEP_FILTER2D", "3x3_replicate_" + suffix,
                                cvh::detail::last_sepfilter2d_algorithm_path(), type_case.depth_name, type_case.channels,
                                shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat dst;
            cvh::Mat transform({2, 3}, CV_32FC1);
            float* m = reinterpret_cast<float*>(transform.data);
            m[0] = 1.0f;
            m[1] = 0.0f;
            m[2] = -1.25f;
            m[3] = 0.0f;
            m[4] = 1.0f;
            m[5] = 0.75f;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() {
                    cvh::warpAffine(
                        src, dst, transform, cvh::Size(shape.cols, shape.rows),
                        cvh::INTER_LINEAR | cvh::WARP_INVERSE_MAP,
                        cvh::BORDER_REPLICATE, cvh::Scalar::all(0.0));
                },
                dst,
                args);
            const double opencv_ms = bench_opencv_warp_affine(
                shape.rows, shape.cols, type_case.depth, type_case.channels,
                args.warmup, args.iters, args.repeats, seed);
            append_observed_row(
                rows,
                args,
                "imgproc",
                "WARP_AFFINE",
                "linear_inverse_replicate_" + suffix,
                cvh::detail::last_warp_affine_algorithm_path(),
                type_case.depth_name,
                type_case.channels,
                shape_name,
                cvh_ms,
                opencv_ms,
                "Translation scanline separates border and contiguous interior sampling");
        }
    }

    for (const int channels : {3, 4})
    {
        const std::string suffix = "u8c" + std::to_string(channels);
        cvh::Mat src({shape.rows, shape.cols}, CV_MAKETYPE(CV_8U, channels));
        fill_u8(src, seed + static_cast<std::uint32_t>(channels));

        {
            cvh::Mat lut({256, 1}, CV_8UC1);
            for (int i = 0; i < 256; ++i)
            {
                lut.data[i] = static_cast<uchar>(255 - i);
            }
            cvh::Mat dst;
            const double cvh_ms = measure_cvh_mat_ms([&]() { cvh::LUT(src, lut, dst); }, dst, args);
            const double opencv_ms = bench_opencv_lut(
                shape.rows, shape.cols, channels, args.warmup, args.iters, args.repeats, seed);
            append_row(rows, args, "imgproc", "LUT", "invert_" + suffix,
                       "header_fastpath", "CV_8U", channels, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat dst;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::Sobel(src, dst, CV_32F, 1, 0, 3, 1.0, 0.0, cvh::BORDER_REPLICATE); },
                dst,
                args);
            const double opencv_ms = bench_opencv_sobel(
                shape.rows, shape.cols, channels, args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "SOBEL", "dx1_ksize3_replicate_" + suffix,
                                "derivative_convolve", "CV_8U", channels, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat dst;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::erode(src, dst, cvh::Mat(), cvh::Point(-1, -1), 1, cvh::BORDER_REPLICATE); },
                dst,
                args);
            const double opencv_ms = bench_opencv_erode(
                shape.rows, shape.cols, channels, args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "ERODE", "3x3_replicate_" + suffix,
                                "morph_rect3x3", "CV_8U", channels, shape_name, cvh_ms, opencv_ms);
        }

        {
            cvh::Mat dst;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::dilate(src, dst, cvh::Mat(), cvh::Point(-1, -1), 1, cvh::BORDER_REPLICATE); },
                dst,
                args);
            const double opencv_ms = bench_opencv_dilate(
                shape.rows, shape.cols, channels, args.warmup, args.iters, args.repeats, seed);
            append_observed_row(rows, args, "imgproc", "DILATE", "3x3_replicate_" + suffix,
                                "morph_rect3x3", "CV_8U", channels, shape_name, cvh_ms, opencv_ms);
        }
    }
}

void append_imgproc_resize_color_cases(const Args& args, std::vector<CompareRow>& rows)
{
    if (args.profile == "quick")
    {
        return;
    }

    constexpr std::uint32_t seed = 0xD707u;
    const ShapeCase shape {480, 640};
    const std::string shape_name = shape_string(shape);
    struct ResizeCase
    {
        const char* variant;
        DepthId depth;
        const char* depth_name;
        int channels;
        int interpolation;
        const char* dispatch_path;
    };
    const ResizeCase resize_cases[] = {
        {"nearest_0.75_u8c3", DepthId::U8, "CV_8U", 3, cvh::INTER_NEAREST, "header_fastpath"},
        {"nearest_exact_0.75_u8c3", DepthId::U8, "CV_8U", 3, cvh::INTER_NEAREST_EXACT, "header_fastpath"},
        {"linear_0.75_u8c3", DepthId::U8, "CV_8U", 3, cvh::INTER_LINEAR, "header_fastpath"},
        {"linear_0.75_f32c1", DepthId::F32, "CV_32F", 1, cvh::INTER_LINEAR, "headers_baseline"},
        {"linear_0.75_f32c3", DepthId::F32, "CV_32F", 3, cvh::INTER_LINEAR, "headers_baseline"},
    };
    for (const auto& resize_case : resize_cases)
    {
        const int type = CV_MAKETYPE(
            resize_case.depth == DepthId::U8 ? CV_8U : CV_32F,
            resize_case.channels);
        cvh::Mat src({shape.rows, shape.cols}, type);
        fill_by_depth(src, resize_case.depth, seed);
        cvh::Mat dst;
        const int dst_rows = shape.rows * 3 / 4;
        const int dst_cols = shape.cols * 3 / 4;
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_mat_ms(
            [&]() {
                cvh::resize(
                    src, dst, cvh::Size(dst_cols, dst_rows), 0.0, 0.0,
                    resize_case.interpolation);
            },
            dst,
            args);
        const double opencv_ms = bench_opencv_resize(
            shape.rows, shape.cols, dst_rows, dst_cols,
            resize_case.depth, resize_case.channels, resize_case.interpolation,
            args.warmup, args.iters, args.repeats, seed);
        append_observed_row(
            rows, args, "imgproc", "RESIZE", resize_case.variant,
            resize_case.dispatch_path, resize_case.depth_name, resize_case.channels,
            shape_name, cvh_ms, opencv_ms);
    }

    struct ColorCase
    {
        const char* variant;
        const char* layout;
        ImgprocColorOpId op;
        int cvh_code;
        DepthId depth;
        const char* depth_name;
        int src_channels;
        int src_rows_numerator;
        int src_rows_denominator;
    };
    const ColorCase stable_cases[] = {
        {"BGR2RGB_u8", "continuous", ImgprocColorOpId::Bgr2Rgb, cvh::COLOR_BGR2RGB, DepthId::U8, "CV_8U", 3, 1, 1},
        {"BGR2BGRA_u8", "continuous", ImgprocColorOpId::Bgr2Bgra, cvh::COLOR_BGR2BGRA, DepthId::U8, "CV_8U", 3, 1, 1},
        {"BGRA2GRAY_u8", "continuous", ImgprocColorOpId::Bgra2Gray, cvh::COLOR_BGRA2GRAY, DepthId::U8, "CV_8U", 4, 1, 1},
        {"BGR2GRAY_f32", "continuous", ImgprocColorOpId::Bgr2Gray, cvh::COLOR_BGR2GRAY, DepthId::F32, "CV_32F", 3, 1, 1},
        {"BGR2RGB_f32", "continuous", ImgprocColorOpId::Bgr2Rgb, cvh::COLOR_BGR2RGB, DepthId::F32, "CV_32F", 3, 1, 1},
        {"BGR2YUV_u8", "yuv444_interleaved", ImgprocColorOpId::Bgr2Yuv, cvh::COLOR_BGR2YUV, DepthId::U8, "CV_8U", 3, 1, 1},
        {"YUV2BGR_u8", "yuv444_interleaved", ImgprocColorOpId::Yuv2Bgr, cvh::COLOR_YUV2BGR, DepthId::U8, "CV_8U", 3, 1, 1},
    };
    for (const auto& color_case : stable_cases)
    {
        const int src_rows =
            shape.rows * color_case.src_rows_numerator / color_case.src_rows_denominator;
        const int type = CV_MAKETYPE(
            color_case.depth == DepthId::U8 ? CV_8U : CV_32F,
            color_case.src_channels);
        cvh::Mat src({src_rows, shape.cols}, type);
        fill_by_depth(src, color_case.depth, seed);
        cvh::Mat dst;
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_mat_ms(
            [&]() { cvh::cvtColor(src, dst, color_case.cvh_code); },
            dst,
            args);
        const double opencv_ms = bench_opencv_cvtcolor(
            color_case.op, shape.rows, shape.cols, color_case.depth,
            args.warmup, args.iters, args.repeats, seed);
        append_observed_row(
            rows, args, "imgproc", "CVTCOLOR", color_case.variant,
            "header_fastpath", color_case.depth_name, color_case.src_channels,
            shape_name, cvh_ms, opencv_ms);
        rows.back().layout = color_case.layout;
    }

    if (args.profile != "full")
    {
        return;
    }

    const ColorCase full_cases[] = {
        {"BGR2I420_u8", "yuv420_i420", ImgprocColorOpId::Bgr2YuvI420, cvh::COLOR_BGR2YUV_I420, DepthId::U8, "CV_8U", 3, 1, 1},
        {"I420_TO_BGR_u8", "yuv420_i420", ImgprocColorOpId::YuvI420ToBgr, cvh::COLOR_YUV2BGR_I420, DepthId::U8, "CV_8U", 1, 3, 2},
        {"BGR2YUY2_u8", "yuv422_yuy2", ImgprocColorOpId::Bgr2YuvYuy2, cvh::COLOR_BGR2YUV_YUY2, DepthId::U8, "CV_8U", 3, 1, 1},
        {"YUY2_TO_BGR_u8", "yuv422_yuy2", ImgprocColorOpId::YuvYuy2ToBgr, cvh::COLOR_YUV2BGR_YUY2, DepthId::U8, "CV_8U", 2, 1, 1},
        {"NV12_TO_BGR_u8", "yuv420_nv12", ImgprocColorOpId::YuvNv12ToBgr, cvh::COLOR_YUV2BGR_NV12, DepthId::U8, "CV_8U", 1, 3, 2},
    };
    for (const auto& color_case : full_cases)
    {
        const int src_rows =
            shape.rows * color_case.src_rows_numerator / color_case.src_rows_denominator;
        cvh::Mat src({src_rows, shape.cols}, CV_MAKETYPE(CV_8U, color_case.src_channels));
        fill_u8(src, seed);
        cvh::Mat dst;
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_mat_ms(
            [&]() { cvh::cvtColor(src, dst, color_case.cvh_code); },
            dst,
            args);
        const double opencv_ms = bench_opencv_cvtcolor(
            color_case.op, shape.rows, shape.cols, DepthId::U8,
            args.warmup, args.iters, args.repeats, seed);
        append_observed_row(
            rows, args, "imgproc", "CVTCOLOR", color_case.variant,
            "header_fastpath", "CV_8U", color_case.src_channels,
            shape_name, cvh_ms, opencv_ms);
        rows.back().layout = color_case.layout;
    }

    append_unsupported_row(
        rows, args, "imgproc", "CVTCOLOR", "BGR2NV12_u8",
        "CV_8U", 3, "yuv420_nv12", shape_name,
        "upstream OpenCV has NV12 decode but no single-call BGR-to-NV12 encoder");
}

void append_v01_neon_hot_extra_cases(const Args& args,
                                      std::vector<CompareRow>& rows)
{
    if (args.profile == "quick")
    {
        return;
    }

    constexpr std::uint32_t seed = 0x4E454F4Eu;
    const std::vector<ShapeCase> shapes = build_shapes(args.profile);

    struct ResizeRatio
    {
        const char* variant;
        int numerator;
        int denominator;
    };
    const ResizeRatio resize_ratios[] = {
        {"linear_0.5_u8c3", 1, 2},
        {"linear_0.75_u8c3", 3, 4},
        {"linear_1.5_u8c3", 3, 2},
    };
    for (const ShapeCase& shape : shapes)
    {
        for (const ResizeRatio& ratio : resize_ratios)
        {
            if (shape.rows == 480 && shape.cols == 640 &&
                ratio.numerator == 3 && ratio.denominator == 4)
            {
                continue;
            }
            cvh::Mat src({shape.rows, shape.cols}, CV_8UC3);
            fill_u8(src, seed);
            cvh::Mat dst;
            const int dst_rows =
                shape.rows * ratio.numerator / ratio.denominator;
            const int dst_cols =
                shape.cols * ratio.numerator / ratio.denominator;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() {
                    cvh::resize(
                        src,
                        dst,
                        cvh::Size(dst_cols, dst_rows),
                        0.0,
                        0.0,
                        cvh::INTER_LINEAR);
                },
                dst,
                args);
            const double opencv_ms = bench_opencv_resize(
                shape.rows,
                shape.cols,
                dst_rows,
                dst_cols,
                DepthId::U8,
                3,
                cvh::INTER_LINEAR,
                args.warmup,
                args.iters,
                args.repeats,
                seed);
            append_observed_row(
                rows,
                args,
                "imgproc",
                "RESIZE",
                ratio.variant,
                "resize_linear_u8c3",
                "CV_8U",
                3,
                shape_string(shape),
                cvh_ms,
                opencv_ms,
                "v01_neon_hot_focused_case");
        }
    }

    struct ColorCase
    {
        const char* variant;
        const char* layout;
        ImgprocColorOpId op;
        int code;
        int channels;
        int row_numerator;
        int row_denominator;
        bool extended_yuv;
    };
    const ColorCase color_cases[] = {
        {"BGR2RGB_u8", "continuous", ImgprocColorOpId::Bgr2Rgb,
         cvh::COLOR_BGR2RGB, 3, 1, 1, false},
        {"BGR2BGRA_u8", "continuous", ImgprocColorOpId::Bgr2Bgra,
         cvh::COLOR_BGR2BGRA, 3, 1, 1, false},
        {"BGRA2GRAY_u8", "continuous", ImgprocColorOpId::Bgra2Gray,
         cvh::COLOR_BGRA2GRAY, 4, 1, 1, false},
        {"BGR2YUV_u8", "yuv444_interleaved", ImgprocColorOpId::Bgr2Yuv,
         cvh::COLOR_BGR2YUV, 3, 1, 1, false},
        {"YUV2BGR_u8", "yuv444_interleaved", ImgprocColorOpId::Yuv2Bgr,
         cvh::COLOR_YUV2BGR, 3, 1, 1, false},
        {"BGR2I420_u8", "yuv420_i420", ImgprocColorOpId::Bgr2YuvI420,
         cvh::COLOR_BGR2YUV_I420, 3, 1, 1, true},
        {"I420_TO_BGR_u8", "yuv420_i420", ImgprocColorOpId::YuvI420ToBgr,
         cvh::COLOR_YUV2BGR_I420, 1, 3, 2, true},
        {"BGR2YUY2_u8", "yuv422_yuy2", ImgprocColorOpId::Bgr2YuvYuy2,
         cvh::COLOR_BGR2YUV_YUY2, 3, 1, 1, true},
        {"YUY2_TO_BGR_u8", "yuv422_yuy2", ImgprocColorOpId::YuvYuy2ToBgr,
         cvh::COLOR_YUV2BGR_YUY2, 2, 1, 1, true},
        {"NV12_TO_BGR_u8", "yuv420_nv12", ImgprocColorOpId::YuvNv12ToBgr,
         cvh::COLOR_YUV2BGR_NV12, 1, 3, 2, true},
    };
    for (const ShapeCase& shape : shapes)
    {
        if ((shape.rows & 1) != 0 || (shape.cols & 1) != 0)
        {
            continue;
        }
        for (const ColorCase& color_case : color_cases)
        {
            const bool standard_has_case =
                shape.rows == 480 && shape.cols == 640 &&
                (!color_case.extended_yuv || args.profile == "full");
            if (standard_has_case)
            {
                continue;
            }
            const int src_rows =
                shape.rows * color_case.row_numerator /
                color_case.row_denominator;
            cvh::Mat src(
                {src_rows, shape.cols},
                CV_MAKETYPE(CV_8U, color_case.channels));
            fill_u8(src, seed);
            cvh::Mat dst;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() { cvh::cvtColor(src, dst, color_case.code); },
                dst,
                args);
            const double opencv_ms = bench_opencv_cvtcolor(
                color_case.op,
                shape.rows,
                shape.cols,
                DepthId::U8,
                args.warmup,
                args.iters,
                args.repeats,
                seed);
            append_observed_row(
                rows,
                args,
                "imgproc",
                "CVTCOLOR",
                color_case.variant,
                "header_fastpath",
                "CV_8U",
                color_case.channels,
                shape_string(shape),
                cvh_ms,
                opencv_ms,
                "v01_neon_hot_focused_case");
            rows.back().layout = color_case.layout;
        }
    }

    for (const ShapeCase& shape : shapes)
    {
        if (shape.rows == 480 && shape.cols == 640)
        {
            continue;
        }
        for (const int channels : {3, 4})
        {
            cvh::Mat src(
                {shape.rows, shape.cols},
                CV_MAKETYPE(CV_8U, channels));
            fill_u8(src, seed + static_cast<std::uint32_t>(channels));
            cvh::Mat dst;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() {
                    cvh::Sobel(
                        src,
                        dst,
                        CV_32F,
                        1,
                        0,
                        3,
                        1.0,
                        0.0,
                        cvh::BORDER_REPLICATE);
                },
                dst,
                args);
            const double opencv_ms = bench_opencv_sobel(
                shape.rows,
                shape.cols,
                channels,
                args.warmup,
                args.iters,
                args.repeats,
                seed + static_cast<std::uint32_t>(channels));
            append_observed_row(
                rows,
                args,
                "imgproc",
                "SOBEL",
                "dx1_ksize3_replicate_u8c" + std::to_string(channels),
                "derivative_convolve",
                "CV_8U",
                channels,
                shape_string(shape),
                cvh_ms,
                opencv_ms,
                "v01_neon_hot_focused_case");
        }
    }

    for (const ShapeCase& shape : shapes)
    {
        if (shape.rows == 480 && shape.cols == 640 && args.profile == "full")
        {
            continue;
        }
        cvh::Mat src({shape.rows, shape.cols}, CV_8UC1);
        fill_u8(src, seed);
        {
            cvh::Mat dst;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_mat_ms(
                [&]() {
                    cvh::Scharr(
                        src,
                        dst,
                        CV_32F,
                        1,
                        0,
                        1.0,
                        0.0,
                        cvh::BORDER_REFLECT_101);
                },
                dst,
                args);
            const double opencv_ms = bench_opencv_phase1(
                Phase1OpId::Scharr,
                shape.rows,
                shape.cols,
                args.warmup,
                args.iters,
                args.repeats,
                seed);
            append_observed_row(
                rows,
                args,
                "imgproc",
                "SCHARR",
                "dx1_u8_to_f32",
                "derivative3_direct",
                "CV_8U",
                1,
                shape_string(shape),
                cvh_ms,
                opencv_ms,
                "v01_neon_hot_focused_case");
        }
        {
            cvh::Mat dx;
            cvh::Mat dy;
            cvh::cpu::reset_last_dispatch_tag();
            const double cvh_ms = measure_cvh_ms(
                [&]() {
                    cvh::spatialGradient(
                        src,
                        dx,
                        dy,
                        3,
                        cvh::BORDER_REFLECT_101);
                },
                [&]() {
                    return cvh_bench::common::checksum_mat_bytes(dx) ^
                           cvh_bench::common::checksum_mat_bytes(dy);
                },
                args);
            const double opencv_ms = bench_opencv_phase1(
                Phase1OpId::SpatialGradient,
                shape.rows,
                shape.cols,
                args.warmup,
                args.iters,
                args.repeats,
                seed);
            append_observed_row(
                rows,
                args,
                "imgproc",
                "SPATIAL_GRADIENT",
                "ksize3_u8_to_s16",
                "spatial_gradient3",
                "CV_8U",
                1,
                shape_string(shape),
                cvh_ms,
                opencv_ms,
                "v01_neon_hot_focused_case");
        }
    }
}

void append_imgproc_roi_cases(const Args& args, std::vector<CompareRow>& rows)
{
    if (args.profile != "full" && args.ops != "V01_NEON_HOT")
    {
        return;
    }

    constexpr std::uint32_t seed = 0xE201u;
    const ShapeCase shape {479, 641};
    const std::string shape_name = shape_string(shape);
    cvh::Mat u8_owner({shape.rows + 2, shape.cols + 3}, CV_8UC3);
    cvh::Mat u8_src = u8_owner(cvh::Range(1, shape.rows + 1), cvh::Range(1, shape.cols + 1));
    fill_u8(u8_owner, seed);
    cvh::Mat f32_owner({shape.rows + 2, shape.cols + 3}, CV_32FC3);
    cvh::Mat f32_src = f32_owner(cvh::Range(1, shape.rows + 1), cvh::Range(1, shape.cols + 1));
    fill_f32(f32_owner, seed);

    cvh::Mat kernel({3, 3}, CV_32FC1);
    float* kernel_values = reinterpret_cast<float*>(kernel.data);
    const float filter_values[9] = {0.0f, 0.25f, 0.0f, 0.25f, 0.0f, 0.25f, 0.0f, 0.25f, 0.0f};
    std::copy(filter_values, filter_values + 9, kernel_values);
    cvh::Mat kernel_x({1, 3}, CV_32FC1);
    cvh::Mat kernel_y({3, 1}, CV_32FC1);
    float* kx = reinterpret_cast<float*>(kernel_x.data);
    float* ky = reinterpret_cast<float*>(kernel_y.data);
    kx[0] = ky[0] = 0.25f;
    kx[1] = ky[1] = 0.5f;
    kx[2] = ky[2] = 0.25f;

    const auto add_roi_row = [&](const char* op,
                                 const char* variant,
                                 const char* dispatch_path,
                                 const char* depth,
                                 int channels,
                                 double cvh_ms,
                                 double opencv_ms) {
        append_row(
            rows, args, "imgproc", op, variant, dispatch_path, depth, channels,
            shape_name, cvh_ms, opencv_ms);
        rows.back().layout = "roi";
    };
    const auto add_observed_roi_row = [&](const char* op,
                                          const char* variant,
                                          const char* algorithm_path,
                                          const char* depth,
                                          int channels,
                                          double cvh_ms,
                                          double opencv_ms) {
        append_observed_row(
            rows, args, "imgproc", op, variant, algorithm_path, depth, channels,
            shape_name, cvh_ms, opencv_ms);
        rows.back().layout = "roi";
    };

    {
        cvh::Mat dst;
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_mat_ms(
            [&]() {
                cvh::resize(
                    u8_src, dst, cvh::Size(shape.cols * 3 / 4, shape.rows * 3 / 4),
                    0.0, 0.0, cvh::INTER_LINEAR);
            },
            dst,
            args);
        const double opencv_ms = bench_opencv_imgproc_roi(
            ImgprocRoiOpId::ResizeLinear, shape.rows, shape.cols,
            args.warmup, args.iters, args.repeats, seed);
        add_observed_roi_row(
            "RESIZE", "linear_0.75_u8c3_roi", "header_fastpath", "CV_8U", 3,
            cvh_ms, opencv_ms);
    }

    {
        cvh::Mat dst;
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_mat_ms(
            [&]() { cvh::cvtColor(u8_src, dst, cvh::COLOR_BGR2GRAY); },
            dst,
            args);
        require_opencv_ui_dispatch("CVTCOLOR", "BGR2GRAY_u8_roi");
        const double opencv_ms = bench_opencv_imgproc_roi(
            ImgprocRoiOpId::CvtColorBgr2Gray, shape.rows, shape.cols,
            args.warmup, args.iters, args.repeats, seed);
        add_observed_roi_row(
            "CVTCOLOR", "BGR2GRAY_u8_roi", "cvtcolor_bgr2gray", "CV_8U", 3,
            cvh_ms, opencv_ms);
    }

    {
        cvh::Mat dst;
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_mat_ms(
            [&]() { cvh::threshold(f32_src, dst, 0.5, 1.0, cvh::THRESH_BINARY); },
            dst,
            args);
        const double opencv_ms = bench_opencv_imgproc_roi(
            ImgprocRoiOpId::ThresholdF32, shape.rows, shape.cols,
            args.warmup, args.iters, args.repeats, seed);
        add_roi_row(
            "THRESHOLD", "binary_f32c3_roi", "header_fastpath", "CV_32F", 3,
            cvh_ms, opencv_ms);
    }

    {
        cvh::Mat dst;
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_mat_ms(
            [&]() { cvh::boxFilter(u8_src, dst, -1, cvh::Size(3, 3), cvh::Point(-1, -1), true, cvh::BORDER_REPLICATE); },
            dst,
            args);
        const double opencv_ms = bench_opencv_imgproc_roi(
            ImgprocRoiOpId::Box, shape.rows, shape.cols,
            args.warmup, args.iters, args.repeats, seed);
        add_observed_roi_row(
            "BOX_FILTER", "3x3_replicate_u8c3_roi",
            cvh::detail::last_boxfilter_dispatch_path(), "CV_8U", 3,
            cvh_ms, opencv_ms);
    }

    {
        cvh::Mat dst;
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_mat_ms(
            [&]() { cvh::GaussianBlur(u8_src, dst, cvh::Size(5, 5), 0.0, 0.0, cvh::BORDER_REPLICATE); },
            dst,
            args);
        const double opencv_ms = bench_opencv_imgproc_roi(
            ImgprocRoiOpId::Gaussian, shape.rows, shape.cols,
            args.warmup, args.iters, args.repeats, seed);
        add_observed_roi_row(
            "GAUSSIAN", "5x5_replicate_u8c3_roi",
            cvh::detail::last_gaussianblur_dispatch_path(), "CV_8U", 3,
            cvh_ms, opencv_ms);
    }

    {
        cvh::Mat dst;
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_mat_ms(
            [&]() { cvh::filter2D(u8_src, dst, -1, kernel, cvh::Point(-1, -1), 0.0, cvh::BORDER_REPLICATE); },
            dst,
            args);
        const double opencv_ms = bench_opencv_imgproc_roi(
            ImgprocRoiOpId::Filter2D, shape.rows, shape.cols,
            args.warmup, args.iters, args.repeats, seed);
        add_observed_roi_row(
            "FILTER2D", "3x3_replicate_u8c3_roi", cvh::detail::last_filter2d_algorithm_path(), "CV_8U", 3,
            cvh_ms, opencv_ms);
    }

    {
        cvh::Mat dst;
        cvh::cpu::reset_last_dispatch_tag();
        const double cvh_ms = measure_cvh_mat_ms(
            [&]() { cvh::sepFilter2D(u8_src, dst, -1, kernel_x, kernel_y, cvh::Point(-1, -1), 0.0, cvh::BORDER_REPLICATE); },
            dst,
            args);
        const double opencv_ms = bench_opencv_imgproc_roi(
            ImgprocRoiOpId::SepFilter2D, shape.rows, shape.cols,
            args.warmup, args.iters, args.repeats, seed);
        add_observed_roi_row(
            "SEP_FILTER2D", "3x3_replicate_u8c3_roi", cvh::detail::last_sepfilter2d_algorithm_path(), "CV_8U", 3,
            cvh_ms, opencv_ms);
    }
}

void write_csv(const std::vector<CompareRow>& rows, const std::string& path)
{
    std::ofstream out(path);
    if (!out)
    {
        std::cerr << "Failed to open output CSV: " << path << "\n";
        std::exit(2);
    }

    out << "impl,profile,suite,op,variant,algorithm_path,dispatch_path,isa_observed,kernel_route,depth,channels,layout,shape,cvh_ms,opencv_ms,speedup,status,note\n";
    out << std::fixed << std::setprecision(6);
    for (const auto& row : rows)
    {
        out << row.impl << ","
            << row.profile << ","
            << row.suite << ","
            << row.op << ","
            << row.variant << ","
            << row.algorithm_path << ","
            << row.dispatch_path << ","
            << row.isa_observed << ","
            << row.kernel_route << ","
            << row.depth << ","
            << row.channels << ","
            << row.layout << ","
            << row.shape << ","
            << row.cvh_ms << ","
            << row.opencv_ms << ","
            << row.speedup << ","
            << row.status << ","
            << row.note << "\n";
    }
}

bool is_imgproc_floor_op(const std::string& op)
{
    static const char* const names[] = {
        "GAUSSIAN",
        "FILTER2D",
        "SEP_FILTER2D",
        "BOX_FILTER",
        "SOBEL",
        "SCHARR",
        "LAPLACIAN",
        "ERODE",
        "DILATE",
        "CANNY",
        "PYR_DOWN",
        "PYR_UP",
        "BUILD_PYRAMID",
        "WARP_AFFINE",
        "WARP_PERSPECTIVE",
        "REMAP",
        "MEDIAN_BLUR",
        "BILATERAL_FILTER",
        "STACK_BLUR",
    };
    return std::find(std::begin(names), std::end(names), op) != std::end(names);
}

bool is_v01_neon_hot_op(const std::string& op)
{
    static const char* const names[] = {
        "CVTCOLOR",
        "RESIZE",
        "SOBEL",
        "SCHARR",
        "SPATIAL_GRADIENT",
    };
    return std::find(std::begin(names), std::end(names), op) != std::end(names);
}

}  // namespace cvh_bench_compare

int main(int argc, char** argv)
{
    cvh_bench_compare::configure_benchmark_qos();
    cvh_bench_compare::precondition_benchmark_cpu();
    const auto args = cvh_bench_compare::parse_args(argc, argv);
    cvh::cpu::set_dispatch_mode(
        args.impl == "cvh_scalar"
            ? cvh::cpu::DispatchMode::ScalarOnly
            : args.impl == "cvh_ui"
                  ? cvh::cpu::DispatchMode::OpenCVUIOnly
                  : cvh::cpu::DispatchMode::Auto);
    cvh_bench_compare::configure_opencv_threads(args.threads);
    cvh::setNumThreads(args.threads);
    std::vector<cvh_bench_compare::CompareRow> rows;
    if (args.ops == "GEMM")
    {
        cvh_bench_compare::append_gemm_compare_cases(
            args, rows);
    }
    else if (args.ops == "PHASE2_P0")
    {
        cvh_bench_compare::append_phase2_cases(args, rows);
    }
    else if (args.ops == "IMGPROC_FLOOR")
    {
        cvh_bench_compare::append_imgproc_cases(args, rows);
        cvh_bench_compare::append_imgproc_type_channel_cases(args, rows);
        cvh_bench_compare::append_imgproc_resize_color_cases(args, rows);
        cvh_bench_compare::append_imgproc_roi_cases(args, rows);
        cvh_bench_compare::append_phase1_cases(args, rows);
        rows.erase(
            std::remove_if(
                rows.begin(),
                rows.end(),
                [](const cvh_bench_compare::CompareRow& row) {
                    return !cvh_bench_compare::is_imgproc_floor_op(row.op);
                }),
            rows.end());
    }
    else if (args.ops == "V01_NEON_HOT")
    {
        cvh_bench_compare::append_imgproc_cases(args, rows);
        cvh_bench_compare::append_imgproc_type_channel_cases(args, rows);
        cvh_bench_compare::append_imgproc_resize_color_cases(args, rows);
        cvh_bench_compare::append_imgproc_roi_cases(args, rows);
        cvh_bench_compare::append_phase1_cases(args, rows);
        cvh_bench_compare::append_v01_neon_hot_extra_cases(args, rows);
        rows.erase(
            std::remove_if(
                rows.begin(),
                rows.end(),
                [](const cvh_bench_compare::CompareRow& row) {
                    return !cvh_bench_compare::is_v01_neon_hot_op(row.op);
                }),
            rows.end());
    }
    else if (args.ops == "CORE_MAT_NEON")
    {
        cvh_bench_compare::append_core_compute_cases(args, rows);
        rows.erase(
            std::remove_if(
                rows.begin(),
                rows.end(),
                [](const cvh_bench_compare::CompareRow& row) {
                    return row.op != "ADD" && row.op != "SUBTRACT" &&
                           row.op != "MULTIPLY";
                }),
            rows.end());
        cvh_bench_compare::append_core_convert_scale_abs_cases(args, rows);
        cvh_bench_compare::append_core_mat_neon_cases(args, rows);
    }
    else if (args.ops == "CORE_MAT_NEON_RETAINED")
    {
        cvh_bench_compare::append_core_mat_neon_cases(args, rows);
        rows.erase(
            std::remove_if(
                rows.begin(),
                rows.end(),
                [](const cvh_bench_compare::CompareRow& row) {
                    return row.op != "REDUCE" && row.op != "NORM" &&
                           row.op != "NORMALIZE" && row.op != "IN_RANGE" &&
                           !(row.op == "MEAN_STDDEV" &&
                             row.variant == "f32c3");
                }),
            rows.end());
    }
    else
    {
        cvh_bench_compare::append_core_mat_cases(args, rows);
        cvh_bench_compare::append_core_compute_cases(args, rows);
        cvh_bench_compare::append_gemm_compare_cases(
            args, rows);
        cvh_bench_compare::append_imgproc_cases(args, rows);
        cvh_bench_compare::append_imgproc_type_channel_cases(args, rows);
        cvh_bench_compare::append_imgproc_resize_color_cases(args, rows);
        cvh_bench_compare::append_imgproc_roi_cases(args, rows);
        cvh_bench_compare::append_phase1_cases(args, rows);
        cvh_bench_compare::append_phase2_cases(args, rows);
    }

    cvh_bench_compare::validate_dispatch_rows(rows);

    if (!args.output_csv.empty())
    {
        cvh_bench_compare::write_csv(rows, args.output_csv);
    }

    std::cout << "cvh_benchmark_opencv_compare: impl=" << args.impl
              << ", profile=" << args.profile
              << ", ops=" << (args.ops.empty() ? "all" : args.ops)
              << ", threads=" << args.threads
              << ", rows=" << rows.size()
              << ", sink=" << cvh_bench_compare::g_sink << "\n";
    return 0;
}
