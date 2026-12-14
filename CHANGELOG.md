# Changelog

## 0.1.0 candidate · unreleased

- Use C++17 and the header-only targets `cvh::headers` and `cvh::highgui`.
  The [API inventory](doc/opencv-core-imgproc-api-coverage.md) lists the supported subsets.
- Linear Resize and Pipeline now replicate the first pixel at negative half-pixel
  positions. Scale-based Resize uses nearest-even size rounding and retains the
  supplied sampling ratio. ARM64 handles the reference backend's fixed-point
  rounding in selected C1 and C4 cases.
- On x86, floating-point min and max match the reference choices for NaNs
  and signed zeros in vector blocks and their scalar tails.
- Core U8 normalization uses nearest-even rounding and orders MinMax endpoints
  consistently with the upstream reference. Larger inputs reuse a lookup
  table or a single threshold when the only possible outputs are zero and
  one. Prepared Pipeline normalization is unchanged.
- Resize and Pipeline share half-pixel coordinates and interpolation for
  F32 images. The U8 model input path keeps its existing arithmetic.
- Gradient, top-hat and black-hat respect
  input and output row strides, including padded views.
- F32 nearest resizing reuses its source columns and preserves the sampled
  float bits. Reshape builds the final layout while sharing the allocation.
- Long x86 FP32 NN matrix products use bounded partial sums to reduce cancellation error.
- Two-dimensional Mat views retain their root extent. Padding, box filtering,
  Gaussian blur and derivative sampling can read the parent. Pass
  `BORDER_ISOLATED` for local boundaries. Default 3×3 Gaussian blur uses the
  binomial kernel.
- Limited-range NV12 and NV21 decoding uses higher-precision BT.601 weights.
  Applications caching old model inputs should validate their reference tensors.
- Prepared preprocessing plans support caller-owned buffers, layout conversion,
  letterboxing and quantization. Exact division remains the normalization contract.
- Added [standalone consumers](examples/) and an
  [archive verification procedure](doc/release-checklist.md).
