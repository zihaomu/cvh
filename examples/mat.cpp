#include <cvh/core/mat.h>
#include <iostream>

int main()
{
    cvh::Mat pixels({3, 4}, CV_8UC1);
    pixels = 20;
    cvh::Mat view = pixels.colRange(1, 3);
    cvh::Mat copy = view.clone();
    view.at<uchar>(1, 0) = 90;
    const int original = pixels.at<uchar>(1, 1);
    const int snapshot = copy.at<uchar>(1, 0);
    std::cout << "parent=" << original << " copy=" << snapshot << '\n';
    return original == 90 && snapshot == 20 ? 0 : 1;
}
