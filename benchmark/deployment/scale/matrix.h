#pragma once
#ifdef USE_CVH
#include <cvh/core/mat.h>
namespace vision = cvh;
#else
#include <opencv2/core/mat.hpp>
namespace vision = cv;
#endif
