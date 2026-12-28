#pragma once
#include "matrix.h"
#ifdef USE_CVH
#include <cvh/imgproc/cvtcolor.h>
#include <cvh/imgproc/resize.h>
#else
#include <opencv2/imgproc.hpp>
#endif
