#include <cvh/highgui/highgui.h>
#include <cvh/imgcodecs/imgcodecs.h>

int main(int argc, char** argv)
{
    if (argc != 2)
        return 1;
    const auto image = cvh::imread(argv[1], cvh::IMREAD_COLOR);
    if (image.empty())
        return 2;
    cvh::imshow("Preview", image);
    cvh::waitKey(0);
    cvh::destroyAllWindows();
}
