# Migrating a preprocessing call from OpenCV

Start with the [supported operation and type table](opencv-core-imgproc-api-coverage.md).
Replace the compute include with `<cvh/cvh.h>` and use `cvh::` names.
Keep the OpenCV reference in another translation unit for differential tests.
The cvh compute consumer needs C++17 and the two include roots exported by
`cvh::headers`. Optional windows require `cvh::highgui`.

| OpenCV idiom | cvh equivalent |
| --- | --- |
| `cv::Mat(rows, cols, CV_8UC3)` | `cvh::Mat({rows, cols}, CV_8UC3)` |
| `m.rows`, `m.cols`, `m.step[0]` | `m.size[0]`, `m.size[1]`, `m.step(0)` |
| `m.at<cv::Vec3b>(y,x)[c]` | `m.at<uchar>(y,x,c)` |
| `cv::Rect(x,y,w,h)` crop | `m(cvh::Range(y,y+h), cvh::Range(x,x+w))` |
| `cv::Size(width,height)` | `cvh::Size(width,height)` |

A shallow copy shares pixels. Use `clone()` for independent storage. Keep
caller-owned memory alive while any view uses it. Row strides are bytes.
To wrap a padded row of whole pixels, create an external Mat over the complete
row and take a column range. Clone before filtering or pass `BORDER_ISOLATED`
when extra columns contain padding. Never treat padding as image data.

For linear resizing, compare the complete output including the first row
and column. Explicit dimensions take precedence. With an empty size the
scale is retained for sampling, so rounding dimensions and resubmitting an
explicit size can change the result. Model pipelines also need explicit
BGR/RGB order, YUV color range and tensor layout. See the
[image example](../examples/image.cpp) and [model tutorial](pipeline-quickstart.md).
