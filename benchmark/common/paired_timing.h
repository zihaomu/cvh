#ifndef CVH_BENCHMARK_COMMON_PAIRED_TIMING_H
#define CVH_BENCHMARK_COMMON_PAIRED_TIMING_H

#include "benchmark_common.h"

#include <fstream>
#include <stdexcept>

namespace cvh_bench {
namespace paired {

// The external controller resolves complete keys against a pinned inventory.
// Check the mapping again after the suite creates its result rows.
struct Slot
{
    int calls;
    std::string key;
    std::vector<std::int64_t> batches;
    double median_ms = 0;
};

struct Schedule
{
    std::vector<Slot> slots;
    size_t cursor = 0;

    Schedule()
    {
        const char* path = std::getenv("CVH_PAIRED_PLAN");
        if (!path)
            return;
        std::ifstream input(path);
        std::string line;
        while (std::getline(input, line))
        {
            std::istringstream stream(line);
            Slot slot{};
            if (!(stream >> slot.calls) || !std::getline(stream >> std::ws, slot.key) ||
                slot.calls < -102 || slot.calls == 0 || slot.calls > (1 << 26))
                throw std::runtime_error("invalid paired timing schedule");
            slots.push_back(std::move(slot));
        }
        if (!input.eof() || slots.empty())
            throw std::runtime_error("missing paired timing schedule");
    }
};

inline Schedule& schedule()
{
    static Schedule value;
    return value;
}

template<typename RunFn>
common::TimingResult measure(RunFn&& run, int warmup, int iters, int repeats)
{
    auto& plan = schedule();
    if (plan.slots.empty())
        return common::measure_repeated_ms(run, warmup, iters, repeats);
    auto& slot = plan.slots.at(plan.cursor++);
    if (slot.calls < 0)
    {
        // Keep setup, RNG progression and stateful case parity even when untimed.
        for (int i = 0; i < -slot.calls; ++i)
            run();
        return {};
    }
    auto result = common::measure_repeated_ms(run, warmup, slot.calls, repeats, &slot.batches);
    slot.median_ms = result.median_ms;
    return result;
}

template<typename Row>
void finish(std::vector<Row>& rows, const std::string& output)
{
    auto& plan = schedule();
    if (plan.slots.empty())
        return;
    if (plan.cursor != plan.slots.size() || output.empty())
        throw std::runtime_error("incomplete paired timing schedule");
    std::ofstream raw(output + ".ns");
    size_t index = 0;
    for (auto& row : rows)
    {
        row.mode = "paired";
        if (row.status == "UNSUPPORTED")
            continue;
        auto& slot = plan.slots.at(index++);
        const auto key = row.suite + "|" + row.module + "|" + row.op + "|" + row.variant +
            "|" + row.depth + "|" + std::to_string(row.channels) + "|" + row.layout +
            "|" + row.shape + "|" + row.allocation_mode;
        if (key != slot.key || slot.median_ms != row.median_ms)
            throw std::runtime_error("paired key or measurement order mismatch at " + key);
        row.iters = std::max(0, slot.calls);
        if (slot.calls < 0)
        {
            row.warmup = row.repeats = 0;
            continue;
        }
        raw << index - 1;
        for (auto ns : slot.batches)
            raw << ' ' << ns;
        raw << '\n';
    }
    raw.close();
    if (!raw || index != plan.slots.size())
        throw std::runtime_error("incomplete paired timing output");
}

}  // namespace paired
}  // namespace cvh_bench
#endif
