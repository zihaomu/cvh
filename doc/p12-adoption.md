# P12 · Adopting cvh in a C++ application

The [release checklist](p11-release.md) owns the publication decision.
Keep the 8% regression check and the frozen correctness and Pipeline checks.
Use independent consumers and record the cost of a dependency that is
already available to the application developer.

| Step | State | Exit criteria |
| --- | --- | --- |
| P12.1 · Deployment | [Harness verified on M5](../benchmark/deployment/README.md) · cross-host report pending | Compare identical applications built with cvh, static OpenCV and shared OpenCV. Verify outputs, inspect actual runtime dependencies and count bundled libraries once. |
| P12.2 · Build and memory | [Runner implemented](../benchmark/deployment/README.md#build-cost-and-memory) · measurements pending | Measure clean and incremental consumer builds, compiler peak memory and runtime peak memory. Keep repeated raw samples and build metadata. |
| P12.3 · Getting started | [Quick start](../README.md#quick-start) written · smoke tests pending | Run the documented example from a checkout without OpenCV. Lead with integration, deployment trade-offs and a runnable example. |
| P12.4 · Object detection | M5 inference verified · cross-platform tests pending | Run a pinned YOLO model with optional ONNX Runtime, validate preprocessing, decode and suppress boxes, and save an annotated image. Keep the default build independent of both runtimes. |

## P12.1 · Runtime payload

The first macOS arm64 Release check packaged six working programs. Both
OpenCV builds matched the complete cvh crop. On the linear resize path,
19,393 of 150,528 float inputs differed from cvh by one U8 level before
scaling. Keep the byte comparison and the numerical contract separate.
The deployment report below will use the same binaries as the cost study.

## P12.2 · Cost to build and run

Collect three rotations on each host, after the performance suites finish.
Validate exact target files and compiler settings, measure compiler and
runtime RSS independently and verify each application after relinking.
Keep the raw order alongside the medians. No threshold selects a winner.

The first macOS run stopped when Make 3.81 skipped an incremental
compilation. The copied source and object timestamps were 59 ms apart
within the same second. Wait 1.01 seconds before touching the source,
outside timing, and still require one compiler RSS record. Discard the
incomplete attempt.

## P12.3 · Quick start

Run the first README commands on a checkout without any optional dependency.
The Mat consumer must print `parent=90 copy=20`. Then build all three examples
and check `mat`, `image` and `model_input` from the same build directory.

## P12.4 · Detection

The [YOLOX-Nano example](yolox.md) runs independently of the classifier.
Both optimization modes on M5 produced the same three classes, boxes and
annotated PNG on the pinned input. It uses cvh resize and writes planar
BGR values into the runtime tensor. No model files ship with the headers.

The [first ARM64 check](https://github.com/zihaomu/cvh/actions/runs/52115975374)
reproduced all three boxes. Its missing-image test exposed a platform
difference in file equivalence checks. Validate input availability before
testing aliases and preserve an existing PNG on both missing-input paths.
