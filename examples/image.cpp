#include <cvh/imgcodecs/imgcodecs.h>
#include <cvh/imgproc/canny.h>
#include <cvh/imgproc/contours.h>
#include <cvh/imgproc/cvtcolor.h>
#include <cvh/imgproc/resize.h>
#include <iostream>
#include <vector>

int main()
{
    cvh::Mat input({64, 80}, CV_8UC3);
    input = 0;
    for (int y = 16; y < 48; ++y)
        for (int x = 20; x < 60; ++x)
            input.at<uchar>(y, x, 1) = 255;
    if (!cvh::imwrite("rectangle.png", input))
        return 1;
    const cvh::Mat bgr = cvh::imread("rectangle.png", cvh::IMREAD_COLOR);
    if (bgr.empty())
        return 2;
    cvh::Mat small, gray, edges;
    cvh::resize(bgr, small, cvh::Size(40, 32), 0, 0, cvh::INTER_LINEAR);
    cvh::cvtColor(small, gray, cvh::COLOR_BGR2GRAY);
    cvh::Canny(gray, edges, 40, 100);
    std::vector<std::vector<cvh::Point>> contours;
    cvh::findContours(edges, contours, cvh::RETR_EXTERNAL, cvh::CHAIN_APPROX_SIMPLE);
    std::cout << "external contours=" << contours.size() << '\n';
    return contours.size() == 1 && gray.at<uchar>(16, 20) == 150 &&
           gray.at<uchar>(0, 0) == 0 && cvh::imwrite("edges.png", edges) ? 0 : 3;
}
