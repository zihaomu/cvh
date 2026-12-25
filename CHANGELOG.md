# Changelog

## 0.1.0 · Unreleased

The first planned release includes these features.

- Header-only C++17 compute and optional display targets, distributed as
  source or an installable CMake package.
- `Mat` storage, external buffers, ROI views and a
  [documented subset of Core and Imgproc](doc/opencv-core-imgproc-api-coverage.md).
- Image file I/O, optional window display and prepared pipelines for writing
  image data into model input tensors.
- Automatic CPU dispatch with scalar fallback. [P10](doc/p10-performance.md)
  covers changes to blending, color conversions, resize, affine warps,
  box filtering and adaptive thresholding.

See the [release notes](doc/release-notes-0.1.0.md) for integration,
compatibility limits and measured performance.
