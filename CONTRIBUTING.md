# Contributing to cvh

Start with [the repository conventions](AGENTS.md) and the
[coverage inventory](doc/opencv-core-imgproc-api-coverage.md). For behavior
changes, include a small failing example, a test with an independent expected
result and, where applicable, a pinned OpenCV differential case. Keep OpenCV
linkage in comparison targets. Verify both scalar and optimized paths.

A typical local test run uses a Release build with tests enabled.

```sh
cmake -S . -B build-dev-release -DCVH_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-dev-release --parallel 2
ctest --test-dir build-dev-release --output-on-failure
./scripts/check_docs.sh
git diff --check
```

Include the toolchain, architecture, test counts, skips and any performance
tradeoffs in the change description. Follow the [CI guide](doc/ci.md) for
sanitizers and the [benchmark guide](benchmark/readme.md) for measurements.
Keep previously published data intact. Preserve applicable notices and the
[Apache 2.0 license](LICENSE).
