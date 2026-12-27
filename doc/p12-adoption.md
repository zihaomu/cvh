# P12 · Adopting cvh in a C++ application

The [release checklist](p11-release.md) owns the publication decision.
Keep the 8% regression check and the frozen correctness and Pipeline checks.
Use independent consumers and record the cost of a dependency that is
already available to the application developer.

| Step | State | Exit criteria |
| --- | --- | --- |
| P12.1 · Deployment | In progress | Compare identical applications built with cvh, static OpenCV and shared OpenCV. Verify outputs, inspect actual runtime dependencies and count bundled libraries once. |
| P12.2 · Build and memory | In progress | Measure clean and incremental consumer builds, compiler peak memory and runtime peak memory. Keep repeated raw samples and build metadata. |
| P12.3 · Getting started | In progress | Run the documented example from a checkout without OpenCV. Lead with integration, deployment trade-offs and a runnable example. |
| P12.4 · Object detection | In progress | Run a pinned YOLO model with optional ONNX Runtime, validate preprocessing, decode and suppress boxes, and save an annotated image. Keep the default build independent of both runtimes. |
