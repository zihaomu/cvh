# Preparing a model input

Build the [model input example](../examples/model_input.cpp) with the
[quick start](../README.md). Run `model_input` from the example build
directory. It creates a black NV12 frame in memory and verifies RGB values
after preprocessing. No camera, model or network connection is required.

1. Describe 640×480 NV12 as limited-range BT.601 with centered chroma. The Y
   and interleaved UV planes use separate byte counts and strides. Keep both
   buffers alive until execution returns.
2. Request float RGB in NCHW order with shape `{1,3,224,224}`. The recipe
   uses linear interpolation, zero mean and standard deviation 255 per
   channel. The active image is 224×168 with 28 rows of padding above and
   below. Expect zero for black and `114 / 255` for the normalized padding.
3. Call `prepare()` once for fixed descriptors. Allocate the output and one
   `PipelineWorkspace` per concurrent execution. Reuse the immutable plan
   and pass the workspace view to `tryRun`. Check the returned status before
   reading the tensor. Rebuild the plan if the descriptors change.
4. Obtain the actual padding and scale from `plan.transform()` before
   mapping detections back. Subtract the padding, divide by the scale and
   clip results to the source bounds. Keep the same rounding convention as
   the training pipeline.

The sample prints caller buffer sizes, prepared table bytes and workspace bytes. Handle size alone
excludes plan-owned tables. The [allocation smoke test](../test/smoke/cvh_pipeline_zero_allocation_smoke.cpp)
counts allocations during prepared execution separately from setup. For
packed inputs and layout alternatives see the [Pipeline tests](../test/pipeline/pipeline_test.cpp).
