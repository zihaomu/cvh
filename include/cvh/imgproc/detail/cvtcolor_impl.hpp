#ifndef CVH_IMGPROC_DETAIL_CVTCOLOR_IMPL_HPP
#define CVH_IMGPROC_DETAIL_CVTCOLOR_IMPL_HPP

namespace cvh
{
namespace detail
{

template<void (*Convert)(const Mat&, Mat&, int)>
inline void cvtColor_impl(const Mat& src, Mat& dst, int code)
{
    cpu::set_last_dispatch_tag(cpu::DispatchTag::Scalar);
    cpu::set_last_kernel_route("unknown");
    CV_Assert(!src.empty() && "cvtColor: source image can not be empty");
    CV_Assert(src.dims == 2 && "cvtColor: only 2D Mat is supported");
    CV_Assert((src.depth() == CV_8U || src.depth() == CV_32F) && "cvtColor: supports CV_8U/CV_32F");

    if (&src == &dst)
    {
        // Keep the old allocation alive if changing the channel count recreates dst.
        const Mat input = src;
        Convert(input, dst, code);
        return;
    }
    Convert(src, dst, code);
}

inline void cvtColor_swap_rb(const Mat& src, Mat& dst, int)
{
    CV_Assert(src.channels() == 3 && "cvtColor(BGR<->RGB): source must have 3 channels");
    const int rows = src.size[0], cols = src.size[1];
    dst.create(std::vector<int>{rows, cols}, src.type());
    if (src.depth() == CV_32F)
    {
        cvtcolor_rgb_gray_fastpath::reorder_three<float, 3>(src, dst, true, 0);
        return;
    }
#if CVH_DETAIL_HAVE_NEON_KERNEL
    if (cvtcolor_neon::direct_neon_allowed() &&
        cvtcolor_neon::packed_workload_is_large_enough(rows, cols))
    {
        cpu::set_last_dispatch_tag(cpu::DispatchTag::NEON);
        cpu::set_last_kernel_route(
            "cvtcolor_packed:load=neon;shuffle=neon;store=neon;tail=scalar");
        cvtcolor_neon::swap_rb_3ch(src, dst);
        return;
    }
#endif
    cvtcolor_rgb_gray_fastpath::reorder_three<uchar, 3>(src, dst, true, 0);
}

inline void cvtColor_to_gray(const Mat& src, Mat& dst, int code)
{
    CV_Assert(src.channels() == 3 && "cvtColor(BGR/RGB2GRAY): source must have 3 channels");
    if (src.depth() == CV_8U)
    {
        if (code == COLOR_RGB2GRAY)
            return cvtcolor_color3_to_gray_fallback_impl<uchar, true>(src, dst);
#if CVH_DETAIL_HAVE_OPENCV_UI
        return cvtcolor_color3_to_gray_fallback_impl<uchar, false>(src, dst);
#else
        dst.create(std::vector<int>{src.size[0], src.size[1]}, CV_8UC1);
        cvtcolor_rgb_gray_fastpath::cvtcolor_bgr2gray_u8(
            src.data, src.step(0), dst.data, dst.step(0), src.size[0], src.size[1]);
#endif
    }
    else
    {
        if (code == COLOR_RGB2GRAY)
            return cvtcolor_color3_to_gray_fallback_impl<float, true>(src, dst);
        dst.create(std::vector<int>{src.size[0], src.size[1]}, CV_32FC1);
        cvtcolor_rgb_gray_fastpath::cvtcolor_bgr2gray_f32(
            src.data, src.step(0), dst.data, dst.step(0), src.size[0], src.size[1]);
    }
}

inline void cvtColor_general(const Mat& src, Mat& dst, int code)
{
    if (src.depth() == CV_8U)
    {
        if (cvtcolor_neon::try_cvtcolor_packed_u8(src, dst, code))
        {
            return;
        }
        if (cvtcolor_neon::try_cvtcolor_yuv_decode_u8(src, dst, code))
        {
            return;
        }
        if (cvtcolor_neon::try_cvtcolor_yuv_encode_u8(src, dst, code))
        {
            return;
        }
        if (cvtcolor_neon::try_cvtcolor_yuv_interleaved_u8(src, dst, code))
        {
            return;
        }
        if (cvtcolor_rgb_gray_fastpath::try_cvtcolor_fastpath_u8_rgb_gray(src, dst, code))
        {
            return;
        }
        if (cvtcolor_yuv420_fastpath::try_cvtcolor_fastpath_u8_yuv420(src, dst, code))
        {
            return;
        }
        if (cvtcolor_yuv422_fastpath::try_cvtcolor_fastpath_u8_yuv422(src, dst, code))
        {
            return;
        }
        if (cvtcolor_yuv444_fastpath::try_cvtcolor_fastpath_u8_yuv444(src, dst, code))
        {
            return;
        }
    }
    else if (src.depth() == CV_32F)
    {
        if (cvtcolor_rgb_gray_fastpath::try_cvtcolor_fastpath_f32_rgb_gray(src, dst, code))
        {
            return;
        }
    }

    cvtColor_fallback(src, dst, code);
}

} // namespace detail
} // namespace cvh

#endif // CVH_IMGPROC_DETAIL_CVTCOLOR_IMPL_HPP
