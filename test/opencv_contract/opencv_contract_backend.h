#ifndef CVH_TEST_OPENCV_CONTRACT_BACKEND_H
#define CVH_TEST_OPENCV_CONTRACT_BACKEND_H

#include <cstddef>
#include <cstdint>

namespace cvh_test_opencv_contract {

enum class CoreArrayOpId
{
    AbsDiff,
    BitwiseAnd,
    BitwiseNot,
    BitwiseOr,
    BitwiseXor,
    InRange,
    Min,
    Max,
};

enum class CoreDepthId
{
    U8,
    S8,
    U16,
    S16,
    S32,
    F32,
    F64,
};

enum class CoreMathOpId
{
    Sqrt,
    Pow,
    Exp,
    Log,
};

enum class CoreLayoutOpId
{
    CopyMask,
    ExtractLastChannel,
    FlipHorizontal,
    FlipVertical,
    FlipBoth,
    RotateClockwise,
    Rotate180,
    RotateCounterclockwise,
    Repeat2x3,
    HConcat,
    VConcat,
};

enum class ImgprocIntensityOpId
{
    MedianU8,
    BilateralU8,
    StackBlurU8,
    AdaptiveMeanU8,
    AdaptiveMean11U8,
    AdaptiveGaussianU8,
    ThresholdMaskU8,
    EqualizeHistU8,
    ColorMapJetU8,
    ColorMapUserU8,
};

enum class ImgprocPyramidColorOpId
{
    AccumulateU8,
    AccumulateSquareU8,
    AccumulateProductU8,
    AccumulateWeightedU8,
    BlendLinearU8,
    PyrDownU8,
    PyrUpU8,
    TwoPlaneNv12U8,
    TwoPlaneNv21U8,
    DemosaicBgU8,
    DemosaicGbU8,
    DemosaicRgU8,
    DemosaicGrU8,
};

enum class ImgprocGeometrySamplingOpId
{
    RemapFloatU8,
    RemapFixedU8,
    WarpAffineTranslationU8,
    WarpAffineTranslationF32,
    WarpPerspectiveU8,
    WarpPerspectiveExtremeU8,
    RectSubPixU8,
    RectSubPixU8F32,
};

enum class ImgprocHotColorOpId
{
    BgrToRgb,
    BgrToBgra,
    BgraToGray,
    BgrToYuv,
    YuvToBgr,
};

struct CoreReductionSummary
{
    double sums[4];
    double means[4];
    double stddevs[4];
    double norm_inf;
    double norm_l1;
    double norm_l2;
    double min_value;
    double max_value;
    int count_non_zero;
    int min_x;
    int min_y;
    int max_x;
    int max_y;
};

bool validate_core_convert_u8_to_f64(int rows,
                                     int cols,
                                     int channels,
                                     std::uint32_t seed,
                                     const void* actual_data,
                                     std::size_t actual_bytes);

bool validate_core_array_op(CoreArrayOpId op,
                            CoreDepthId depth,
                            int rows,
                            int cols,
                            int channels,
                            std::uint32_t seed_a,
                            std::uint32_t seed_b,
                            const void* actual_data,
                            std::size_t actual_bytes);

bool validate_core_float_edge_op(CoreArrayOpId op,
                                 const void* actual_data,
                                 std::size_t actual_bytes);

bool validate_core_double_edge_op(CoreArrayOpId op,
                                  const void* actual_data,
                                  std::size_t actual_bytes);

bool validate_convert_scale_abs_edges(const void* actual_data,
                                      std::size_t actual_bytes);

bool validate_convert_scale_abs_u8(int rows, int cols, int channels,
                                   const unsigned char* data, std::size_t step,
                                   double alpha, double beta,
                                   const void* actual_data, std::size_t actual_bytes);

bool validate_convert_fp16_edges(const void* actual_data,
                                 std::size_t actual_bytes);

bool validate_core_math_op(CoreMathOpId op,
                           CoreDepthId depth,
                           int rows,
                           int cols,
                           int channels,
                           std::uint32_t seed,
                           const void* actual_data,
                           std::size_t actual_bytes);

bool validate_core_reduction_summary(CoreDepthId depth,
                                     int rows,
                                     int cols,
                                     int channels,
                                     std::uint32_t seed,
                                     bool use_mask,
                                     const CoreReductionSummary& actual);

bool validate_f32_nonzero_view(int rows, int cols, const unsigned char* data, std::size_t stride,
                              const int* actual_xy, std::size_t actual_count);

bool validate_u8_nonzero_view(int rows, int cols, const unsigned char* data, std::size_t stride,
                              const int* actual_xy, std::size_t actual_count);

bool validate_core_nonzero_locations(CoreDepthId depth,
                                     int rows,
                                     int cols,
                                     std::uint32_t seed,
                                     const int* actual_xy,
                                     std::size_t actual_count);

bool validate_core_reduce_f64(CoreDepthId depth,
                              int rows,
                              int cols,
                              int channels,
                              std::uint32_t seed,
                              int dim,
                              int reduce_type,
                              const void* actual_data,
                              std::size_t actual_bytes);

bool validate_core_reduce_arg(CoreDepthId depth,
                              int rows,
                              int cols,
                              std::uint32_t seed,
                              int axis,
                              bool find_max,
                              bool last_index,
                              const void* actual_data,
                              std::size_t actual_bytes);

bool validate_normalize_u8(int rows, int cols, int channels, void* src, std::size_t step,
                           void* mask, std::size_t mask_step, int mode, double alpha, double beta,
                           const void* actual, std::size_t bytes);

bool validate_core_normalize_l2_f64(CoreDepthId depth,
                                    int rows,
                                    int cols,
                                    int channels,
                                    std::uint32_t seed,
                                    bool use_mask,
                                    const void* actual_data,
                                    std::size_t actual_bytes);

bool validate_core_border_interpolate(int p,
                                      int len,
                                      int border_type,
                                      int actual);

bool validate_core_layout_op(CoreLayoutOpId op,
                             CoreDepthId depth,
                             int rows,
                             int cols,
                             int channels,
                             std::uint32_t seed,
                             const void* actual_data,
                             std::size_t actual_bytes);

bool validate_f32_scalar_min(int rows, int cols, void* source, std::size_t step,
                             const void* actual, std::size_t actual_bytes);

bool validate_insert_channel(int rows, int cols, int channel,
                             void* source, std::size_t source_step,
                             void* reference, std::size_t destination_step,
                             const void* actual, std::size_t actual_bytes);

bool validate_core_mix_channels(CoreDepthId depth,
                                int rows,
                                int cols,
                                std::uint32_t seed,
                                const void* actual_bgr,
                                std::size_t actual_bgr_bytes,
                                const void* actual_alpha,
                                std::size_t actual_alpha_bytes);

bool validate_core_flip_nd(CoreDepthId depth,
                           std::uint32_t seed,
                           int axis,
                           const void* actual_data,
                           std::size_t actual_bytes);

bool validate_core_broadcast(CoreDepthId depth,
                             std::uint32_t seed,
                             const void* actual_data,
                             std::size_t actual_bytes);

bool validate_imgproc_structuring_element(int shape,
                                          int width,
                                          int height,
                                          int anchor_x,
                                          int anchor_y,
                                          const void* actual_data,
                                          std::size_t actual_bytes);

bool validate_imgproc_gaussian_kernel(int ksize,
                                      double sigma,
                                      CoreDepthId depth,
                                      const void* actual_data,
                                      std::size_t actual_bytes);

bool validate_imgproc_gaussian_blur_u8(int rows,
                                       int cols,
                                       int channels,
                                       int border_type,
                                       std::uint32_t seed,
                                       const void* actual_data,
                                       std::size_t actual_bytes);

bool validate_imgproc_gaussian_blur_f32(int rows,
                                        int cols,
                                        int channels,
                                        int border_type,
                                        std::uint32_t seed,
                                        const void* actual_data,
                                        std::size_t actual_bytes);

bool validate_imgproc_box_filter(int rows,
                                 int cols,
                                 int channels,
                                 CoreDepthId depth,
                                 int border_type,
                                 std::uint32_t seed,
                                 const void* actual_data,
                                 std::size_t actual_bytes);

bool validate_imgproc_sep_filter3(int rows,
                                  int cols,
                                  int channels,
                                  CoreDepthId depth,
                                  int border_type,
                                  std::uint32_t seed,
                                  const void* actual_data,
                                  std::size_t actual_bytes);

bool validate_imgproc_filter2d_cross3(int rows,
                                      int cols,
                                      int channels,
                                      CoreDepthId depth,
                                      int border_type,
                                      std::uint32_t seed,
                                      const void* actual_data,
                                      std::size_t actual_bytes);

bool validate_imgproc_canny(int rows,
                            int cols,
                            double threshold1,
                            double threshold2,
                            int aperture_size,
                            bool l2_gradient,
                            std::uint32_t seed,
                            const void* actual_data,
                            std::size_t actual_bytes);

bool validate_imgproc_deriv_kernels(int dx,
                                    int dy,
                                    int ksize,
                                    bool normalize,
                                    CoreDepthId depth,
                                    const void* actual_kx,
                                    std::size_t actual_kx_bytes,
                                    const void* actual_ky,
                                    std::size_t actual_ky_bytes);

bool validate_imgproc_gabor_kernel(int width,
                                   int height,
                                   CoreDepthId depth,
                                   const void* actual_data,
                                   std::size_t actual_bytes);

bool validate_imgproc_hanning_window(int width,
                                     int height,
                                     CoreDepthId depth,
                                     const void* actual_data,
                                     std::size_t actual_bytes);

bool validate_imgproc_integral_u8(int rows,
                                  int cols,
                                  int channels,
                                  std::uint32_t seed,
                                  CoreDepthId output_depth,
                                  const void* actual_data,
                                  std::size_t actual_bytes);

bool validate_imgproc_derivative_filters_u8(int rows,
                                            int cols,
                                            int channels,
                                            std::uint32_t seed,
                                            const void* actual_scharr,
                                            std::size_t actual_scharr_bytes,
                                            const void* actual_laplacian,
                                            std::size_t actual_laplacian_bytes);

bool validate_imgproc_spatial_gradient_u8(int rows,
                                          int cols,
                                          std::uint32_t seed,
                                          const void* actual_dx,
                                          std::size_t actual_dx_bytes,
                                          const void* actual_dy,
                                          std::size_t actual_dy_bytes);

bool validate_imgproc_sqr_box_filter_u8(int rows,
                                        int cols,
                                        int channels,
                                        std::uint32_t seed,
                                        const void* actual_data,
                                        std::size_t actual_bytes);

bool validate_imgproc_intensity_u8(ImgprocIntensityOpId op,
                                   int rows,
                                   int cols,
                                   std::uint32_t seed,
                                   const void* actual_data,
                                   std::size_t actual_bytes);

bool validate_imgproc_pyramid_color_u8(ImgprocPyramidColorOpId op,
                                       int rows,
                                       int cols,
                                       std::uint32_t seed,
                                       const void* actual_data,
                                       std::size_t actual_bytes);

bool validate_imgproc_geometry_matrices(const double* actual_rotation,
                                        const double* actual_affine,
                                        const double* actual_perspective,
                                        const double* actual_inverse);

bool validate_imgproc_geometry_sampling(
    ImgprocGeometrySamplingOpId op,
    std::uint32_t seed,
    const void* actual_data,
    std::size_t actual_bytes);

enum class RoiFilter { Pad, Box, Gaussian, GaussianTie };
enum class PaddedOp { Erode, Dilate, Gradient, TopHat, BlackHat, Nv12, Nv21 };
bool validate_padded_image(PaddedOp op, const void* actual, std::size_t bytes);

bool validate_roi_filter(RoiFilter op, int top, int left, int border,
                         const void* actual, std::size_t bytes);

bool validate_resize_f32(int rows, int cols, int channels, void* src, std::size_t step,
                          int width, int height, double fx, double fy, int method,
                          int out_rows, int out_cols, const void* actual, std::size_t bytes);

bool validate_resize_scale(double fx, double fy, int method, int rows, int cols,
                           const void* actual, std::size_t bytes);

bool validate_imgproc_resize_linear_u8(int src_rows,
                                       int src_cols,
                                       int dst_rows,
                                       int dst_cols,
                                       int channels,
                                       std::uint32_t seed,
                                       const void* actual_data,
                                       std::size_t actual_bytes);

bool validate_imgproc_resize_linear_u8_exact(int src_rows,
                                             int src_cols,
                                             int dst_rows,
                                             int dst_cols,
                                             int channels,
                                             std::uint32_t seed,
                                             const void* actual_data,
                                             std::size_t actual_bytes);

bool validate_bgr2rgb_f32(int rows, int cols, std::uint32_t seed,
                          const void* actual_data, std::size_t actual_bytes);

bool validate_imgproc_hot_cvtcolor_u8(ImgprocHotColorOpId op,
                                      int rows,
                                      int cols,
                                      std::uint32_t seed,
                                      const void* actual_data,
                                      std::size_t actual_bytes);

bool validate_imgproc_sobel3_u8(int rows,
                                int cols,
                                int channels,
                                std::uint32_t seed,
                                int dx,
                                int dy,
                                const void* actual_data,
                                std::size_t actual_bytes);

bool validate_phase2_random_zero_stddev(const void* actual_data,
                                        std::size_t actual_bytes);

bool validate_affine_f32_c3_to_c4(int rows, int cols, void* src, std::size_t step,
                                  void* matrix, const void* actual, std::size_t bytes);

bool validate_phase2_transform(const void* actual_data,
                               std::size_t actual_bytes);

bool validate_phase2_perspective_transform(const void* actual_data,
                                           std::size_t actual_bytes);

bool validate_phase2_connected_components(int connectivity,
                                          const void* actual_labels,
                                          std::size_t labels_bytes,
                                          const void* actual_stats,
                                          std::size_t stats_bytes,
                                          const void* actual_centroids,
                                          std::size_t centroids_bytes,
                                          int actual_count);

bool validate_patch_nans(int rows, int cols, void* source, std::size_t step,
                         const void* actual, std::size_t bytes);

bool validate_contour_mask(int rows, int cols, void* source, std::size_t step,
                           int mode, int method, int offset_x, int offset_y,
                           const int* xy, const std::size_t* sizes, std::size_t count);

bool validate_phase2_contours(int mode,
                              int method,
                              int offset_x,
                              int offset_y,
                              const int* actual_xy,
                              const std::size_t* actual_sizes,
                              std::size_t actual_contour_count);

bool validate_phase2_shapes(const int* actual_rect,
                            const double* actual_scalars,
                            const int* actual_approx_xy,
                            std::size_t actual_approx_count,
                            const int* actual_hull_xy,
                            std::size_t actual_hull_count,
                            bool actual_convex,
                            const double* actual_moments);

bool validate_phase2_histogram(const void* actual_histogram,
                               std::size_t histogram_bytes,
                               const double* actual_comparisons);

bool validate_phase2_template_match(int method,
                                    const void* actual_data,
                                    std::size_t actual_bytes);

bool validate_phase2_template_match_u8_roi(int method,
                                           const void* actual_data,
                                           std::size_t actual_bytes);

}  // namespace cvh_test_opencv_contract

#endif  // CVH_TEST_OPENCV_CONTRACT_BACKEND_H
