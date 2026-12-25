# Contributing to cvh

Start by checking the [API inventory](doc/opencv-core-imgproc-api-coverage.md)
and [module tests](test/readme.md). For a bug report, include the commit,
compiler, OS, input type and dimensions, channel count, row stride and a
minimal example showing the expected and observed results. Report suspected
vulnerabilities [privately](SECURITY.md).

## Prepare a change

1. Keep compute code header-only and preserve the scalar fallback. Test
   boundaries, non-contiguous ROIs, tails and each affected dispatch path.
   Use OpenCV as an independent reference in comparison targets only.
2. Run the [affected tests](test/readme.md#build-and-run) and relevant
   [CI checks](doc/ci.md). For documentation changes update
   [the index](doc/README.md), run `./scripts/check_docs.sh` and run
   `git diff --check`.
3. For performance changes, include [reproducible measurements](benchmark/readme.md)
   from the same host and build settings. Record the baseline, observed
   dispatch, repeated timings and checksums. Preserve previous dated results.
4. Open a focused pull request describing the use case, results, limitations
   and platforms you could test. Call out any remaining gaps.
