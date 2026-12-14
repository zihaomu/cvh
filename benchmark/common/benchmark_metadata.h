#ifndef CVH_BENCHMARK_COMMON_BENCHMARK_METADATA_H
#define CVH_BENCHMARK_COMMON_BENCHMARK_METADATA_H

#include <ostream>
#include <string>

namespace cvh_bench {
namespace common {

struct BenchmarkMetadata
{
    int metadata_schema_version = 2;
    std::string mode;
    std::string suite;
    std::string profile;
    std::string implementation;
    std::string numeric_contract = "unknown";
    std::string output_csv;
    std::string cvh_commit = "unknown";
    std::string cvh_dirty = "unknown";
    std::string cvh_source_state = "unknown";
    std::string opencv_commit;
    std::string opencv_dirty = "unknown";
    std::string opencv_version = "unknown";
    std::string opencv_source;
    std::string opencv_source_state = "unknown";
    std::string opencv_build_dir;
    std::string opencv_build_state = "unknown";
    std::string manifest_state = "unknown";
    std::string binary_state = "unknown";
    std::string cmake_build_type;
    std::string cmake_options = "unknown";
    std::string command = "unknown";
    std::string runtime = "single_thread";
    std::string cpu_model = "unknown";
    std::string device_id = "unknown";
    std::string device_class = "unknown";
    std::string physical_device_fingerprint = "unknown";
    std::string device_class_fingerprint = "unknown";
    int warmup = 0;
    int iters = 0;
    int repeats = 0;
    int threads = 1;
    int session = 0;
    int ring_mib = 0;
};

inline std::string compiler_id()
{
#if defined(__clang__)
    return "clang";
#elif defined(__GNUC__)
    return "gcc";
#elif defined(_MSC_VER)
    return "msvc";
#else
    return "unknown";
#endif
}

inline std::string compiler_version()
{
#if defined(__clang__)
    return __clang_version__;
#elif defined(__GNUC__)
    return __VERSION__;
#elif defined(_MSC_VER)
    return std::to_string(_MSC_VER);
#else
    return "unknown";
#endif
}

inline std::string target_arch()
{
#if defined(__aarch64__) || defined(_M_ARM64)
    return "aarch64";
#elif defined(__arm__) || defined(_M_ARM)
    return "arm";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__i386__) || defined(_M_IX86)
    return "x86";
#else
    return "unknown";
#endif
}

inline std::string target_os()
{
#if defined(__APPLE__)
    return "macos";
#elif defined(__linux__)
    return "linux";
#elif defined(_WIN32)
    return "windows";
#else
    return "unknown";
#endif
}

inline std::string build_config()
{
#if defined(NDEBUG)
    return "release";
#else
    return "debug";
#endif
}

inline void write_json_string(std::ostream& os, const std::string& value)
{
    os << '"';
    for (const char ch : value)
    {
        switch (ch)
        {
            case '\\': os << "\\\\"; break;
            case '"': os << "\\\""; break;
            case '\n': os << "\\n"; break;
            case '\r': os << "\\r"; break;
            case '\t': os << "\\t"; break;
            default: os << ch; break;
        }
    }
    os << '"';
}

inline void write_metadata_json(std::ostream& os, const BenchmarkMetadata& meta)
{
    os << "{\n";
    os << "  \"metadata_schema_version\": "
       << meta.metadata_schema_version;
    os << ",\n  \"mode\": ";
    write_json_string(os, meta.mode);
    os << ",\n  \"suite\": ";
    write_json_string(os, meta.suite);
    os << ",\n  \"profile\": ";
    write_json_string(os, meta.profile);
    os << ",\n  \"implementation\": ";
    write_json_string(os, meta.implementation);
    os << ",\n  \"numeric_contract\": ";
    write_json_string(os, meta.numeric_contract);
    os << ",\n  \"output_csv\": ";
    write_json_string(os, meta.output_csv);
    os << ",\n  \"cvh_commit\": ";
    write_json_string(os, meta.cvh_commit);
    os << ",\n  \"cvh_dirty\": ";
    write_json_string(os, meta.cvh_dirty);
    os << ",\n  \"cvh_source_state\": ";
    write_json_string(os, meta.cvh_source_state);
    os << ",\n  \"opencv_commit\": ";
    write_json_string(os, meta.opencv_commit);
    os << ",\n  \"opencv_dirty\": ";
    write_json_string(os, meta.opencv_dirty);
    os << ",\n  \"opencv_version\": ";
    write_json_string(os, meta.opencv_version);
    os << ",\n  \"opencv_source\": ";
    write_json_string(os, meta.opencv_source);
    os << ",\n  \"opencv_source_state\": ";
    write_json_string(os, meta.opencv_source_state);
    os << ",\n  \"opencv_build_dir\": ";
    write_json_string(os, meta.opencv_build_dir);
    os << ",\n  \"opencv_build_state\": ";
    write_json_string(os, meta.opencv_build_state);
    os << ",\n  \"manifest_state\": ";
    write_json_string(os, meta.manifest_state);
    os << ",\n  \"binary_state\": ";
    write_json_string(os, meta.binary_state);
    os << ",\n  \"cmake_build_type\": ";
    write_json_string(os, meta.cmake_build_type);
    os << ",\n  \"cmake_options\": ";
    write_json_string(os, meta.cmake_options);
    os << ",\n  \"command\": ";
    write_json_string(os, meta.command);
    os << ",\n  \"runtime\": ";
    write_json_string(os, meta.runtime);
    os << ",\n  \"cpu_model\": ";
    write_json_string(os, meta.cpu_model);
    os << ",\n  \"device_id\": ";
    write_json_string(os, meta.device_id);
    os << ",\n  \"device_class\": ";
    write_json_string(os, meta.device_class);
    os << ",\n  \"physical_device_fingerprint\": ";
    write_json_string(os, meta.physical_device_fingerprint);
    os << ",\n  \"device_class_fingerprint\": ";
    write_json_string(os, meta.device_class_fingerprint);
    os << ",\n  \"warmup\": " << meta.warmup;
    os << ",\n  \"iters\": " << meta.iters;
    os << ",\n  \"repeats\": " << meta.repeats;
    os << ",\n  \"threads\": " << meta.threads;
    os << ",\n  \"session\": " << meta.session;
    os << ",\n  \"ring_mib\": " << meta.ring_mib;
    os << ",\n  \"compiler_id\": ";
    write_json_string(os, compiler_id());
    os << ",\n  \"compiler_version\": ";
    write_json_string(os, compiler_version());
    os << ",\n  \"target_arch\": ";
    write_json_string(os, target_arch());
    os << ",\n  \"target_os\": ";
    write_json_string(os, target_os());
    os << ",\n  \"build_config\": ";
    write_json_string(os, build_config());
    os << "\n}\n";
}

}  // namespace common
}  // namespace cvh_bench

#endif  // CVH_BENCHMARK_COMMON_BENCHMARK_METADATA_H
