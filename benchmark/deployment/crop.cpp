#include "consumer.h"

vision::Mat transform(const vision::Mat& frame)
{
    return frame.rowRange(90, 990).colRange(160, 1760).clone();
}
