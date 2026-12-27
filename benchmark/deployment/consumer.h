#pragma once

#ifdef USE_CVH
#include <cvh/core/mat.h>
#include <cvh/core/parallel.h>
namespace vision = cvh;
#else
#include <opencv2/core.hpp>
namespace vision = cv;
#endif

vision::Mat transform(const vision::Mat& frame);
