#include "consumer.h"
#ifdef USE_CVH
#include <cvh/imgproc/cvtcolor.h>
#include <cvh/imgproc/resize.h>
#else
#include <opencv2/imgproc.hpp>
#endif

vision::Mat transform(const vision::Mat& frame)
{
    vision::Mat resized, rgb;
    vision::resize(frame, resized, vision::Size(224, 224), 0, 0, vision::INTER_LINEAR);
    vision::cvtColor(resized, rgb, vision::COLOR_BGR2RGB);
    const int dims[] = {1, 3, 224, 224};
    vision::Mat tensor(4, dims, CV_32FC1);
    auto* data = reinterpret_cast<float*>(tensor.data);
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < 224 * 224; ++i)
            data[c * 224 * 224 + i] = rgb.data[3 * i + c] / 255.f;
    return tensor;
}
