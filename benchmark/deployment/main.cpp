#include "consumer.h"
#include <cstdint>
#include <cstdio>

int main()
{
    vision::setNumThreads(1);
    const int dims[] = {1080, 1920};
    vision::Mat frame(2, dims, CV_8UC3);
    std::uint32_t state = 12345;
    for (std::size_t i = 0; i < frame.total() * frame.elemSize(); ++i)
    {
        state = state * 1664525u + 1013904223u;
        frame.data[i] = static_cast<unsigned char>(state >> 24);
    }
    const auto result = transform(frame);
    if (result.empty() || !result.isContinuous())
        return 1;
    const auto bytes = result.total() * result.elemSize();
    return std::fwrite(result.data, 1, bytes, stdout) == bytes && std::fflush(stdout) == 0 ? 0 : 2;
}
