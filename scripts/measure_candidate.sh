#!/usr/bin/env bash
# Only the upstream and Pipeline measurements require a pinned OpenCV build.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${1:?Usage: measure_candidate.sh baseline-commit ignored-output-dir [--pipeline-only|--internal-only]}"
out="${2:?Supply a new output directory}"
scope="${3:-}"
case "$scope" in
    --internal-only) ;;
    ''|--pipeline-only) : "${CVH_OPENCV_DIR:?Set CVH_OPENCV_DIR to the reference checkout}" ;;
    *) echo "Unknown measurement option $scope" >&2; exit 2 ;;
esac
if (( $# > 3 )); then echo 'Select only one measurement scope.' >&2; exit 2; fi
ref=$(git rev-parse "$1^{commit}")
build="${CVH_COMPARE_BUILD_DIR:-build-perf-candidate}"
if [[ -n "$(git status --porcelain)" || -e "$out" ]]; then
    echo 'Use a clean source revision and a new evidence directory.' >&2
    exit 2
fi
mkdir -p "$out"
export CVH_COMPARE_BUILD_DIR="$build" CVH_COMPARE_SKIP_OPENCV_SETUP=1
export CVH_COMPARE_BUILD_OPENCV=0 CVH_COMPARE_THREADS=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export CVH_BENCHMARK_CVH_COMMIT="$(git rev-parse HEAD)"
export CVH_BENCHMARK_CVH_DIRTY=false
if [[ $(uname -s) == Darwin ]]; then
    cpu=$(sysctl -n machdep.cpu.brand_string)
else
    cpu=$(awk -F ': ' '/model name/ {print $2; exit}' /proc/cpuinfo)
fi
export CVH_BENCHMARK_CPU_MODEL="$cpu"
digest() { shasum -a 256 | awk '{print "sha256:"$1}'; }
export CVH_BENCHMARK_CVH_SOURCE_STATE="$(git ls-files -s | digest)"
if [[ "$scope" == --internal-only ]]; then
    export CVH_BENCHMARK_CMAKE_OPTIONS='Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=OFF CVH_BUILD_TESTS=OFF'
else
    upstream="$CVH_OPENCV_DIR/build-slim"
    export CVH_BENCHMARK_OPENCV_COMMIT="$(git -C "$CVH_OPENCV_DIR" rev-parse HEAD)"
    export CVH_BENCHMARK_OPENCV_DIRTY=false
    if [[ -n "$(git -C "$CVH_OPENCV_DIR" status --porcelain)" ]]; then
        export CVH_BENCHMARK_OPENCV_DIRTY=true
    fi
    export CVH_BENCHMARK_OPENCV_SOURCE=opencv/opencv CVH_BENCHMARK_OPENCV_BUILD_DIR=build-slim
    export CVH_BENCHMARK_CMAKE_OPTIONS='Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF'
    export CVH_BENCHMARK_NUMERIC_CONTRACT=pipeline-normalize-exact-divide
    export CVH_BENCHMARK_OPENCV_SOURCE_STATE="$({ git -C "$CVH_OPENCV_DIR" ls-files -s; git -C "$CVH_OPENCV_DIR" diff --binary; } | digest)"
    export CVH_BENCHMARK_OPENCV_BUILD_STATE="$(cat "$upstream"/CMakeCache.txt "$upstream"/lib/libopencv_{core,imgproc}.a | digest)"
    export CVH_BENCHMARK_MANIFEST_STATE="$(digest < benchmark/pipeline_model_input_cases.csv)"
fi
{
    echo "baseline=$ref"
    env | grep '^CVH_BENCHMARK_' | sort
    uname -srm
    if [[ $(uname -s) == Darwin ]]; then
        pmset -g batt
        pmset -g therm
        uptime
    else
        echo "available_cpus=$(nproc)"
        echo "runner=${RUNNER_NAME:-local}"
        if [[ -r /sys/fs/cgroup/cpu.max ]]; then echo "quota=$(cat /sys/fs/cgroup/cpu.max)"; fi
    fi
    c++ --version
    cmake --version
} > "$out/environment.txt"
if [[ "$scope" == --pipeline-only ]]; then
    cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCVH_ENABLE_OPTIMIZATION=ON \
        -DCVH_BUILD_BENCHMARKS=ON -DCVH_BUILD_TESTS=OFF -DCVH_ENABLE_OPENCV_COMPARE=ON \
        -DOpenCV_DIR="$upstream"
elif [[ -z "$scope" ]]; then
    # Fail fast on upstream numerical differences before the longer internal suites.
    for mode in auto ui scalar; do
        CVH_COMPARE_OUTPUT_MD="$out/$mode.en.md" CVH_COMPARE_OUTPUT_META="$out/$mode.meta.json" \
            benchmark/opencv_compare/run_compare.sh --profile full --impls "$mode" \
                --warmup 2 --iters 10 --repeats 5 --output "$out/$mode.csv"
    done
fi
if [[ "$scope" != --pipeline-only ]]; then
    # A completed report can block the gate (1). An incomplete run must fail collection.
    status=0
    benchmark/internal/run_header_regression.sh --baseline-ref "$ref" --suite all \
        --profile stable --p8-stable --warmup 2 --iters 20 --repeats 5 \
        --keep-worktree --output-dir "$out/internal" || status=$?
    if (( status > 1 )); then exit "$status"; fi
    runs=("$out"/internal/*)
    if (( ${#runs[@]} != 1 )) || [[ ! -s "${runs[0]}/meta.json" ]]; then
        echo 'Missing completed internal run metadata.' >&2
        exit 2
    fi
    internal="${runs[0]}"
    for suite in core_mat imgproc; do
        if [[ ! -s "$internal/${suite}_summary.json" || ! -s "$internal/${suite}_report.md" ]]; then
            echo "Missing first-session $suite report." >&2
            exit 2
        fi
    done
    cp "$internal/binaries.sha256" "$out/binaries.sha256"
    shasum -a 256 -c "$out/binaries.sha256"
    echo "internal gate=$status" >> "$out/environment.txt"
    # Reuse the two Release binaries. Alternate execution order and retain the
    # original gate for each pair, including noisy runs and changed checksums.
    for session in 2 3 4 5 6; do
        if [[ $session == 4 ]]; then
            more=$(python3 -B benchmark/internal/evidence.py "$internal" --supplement)
            echo "supplement=$more" >> "$out/environment.txt"
            if [[ "$more" == no ]]; then break; fi
        fi
        order=(current baseline)
        if (( session % 2 == 1 )); then order=(baseline current); fi
        for suite in core_mat imgproc; do
            prefix="$internal/${suite}_s$session"
            for side in "${order[@]}"; do
                "$internal/build-$side/cvh_benchmark_${suite}_header" --profile stable \
                    --warmup 2 --iters 20 --repeats 5 --output "${prefix}_$side.csv" >/dev/null
            done
            status=0
            python3 benchmark/common/benchmark_report.py internal --suite "$suite" \
                --p8-stable --reference-prefix "$internal/$suite" \
                --revisions "$ref" "$CVH_BENCHMARK_CVH_COMMIT" \
                --baseline "${prefix}_baseline.csv" --current "${prefix}_current.csv" \
                --output-md "${prefix}_report.md" --output-json "${prefix}_summary.json" \
                --max-slowdown 0.08 || status=$?
            if (( status > 1 )); then exit "$status"; fi
            if [[ ! -s "${prefix}_summary.json" || ! -s "${prefix}_report.md" ]]; then
                echo "Missing session $session $suite report." >&2
                exit 2
            fi
            echo "$suite session $session gate=$status" >> "$out/environment.txt"
        done
    done
    shasum -a 256 -c "$out/binaries.sha256"
    if [[ "$scope" == --internal-only ]]; then exit 0; fi
fi
cmake --build "$build" --target cvh_benchmark_pipeline_compare --parallel 2
bin="$build/cvh_benchmark_pipeline_compare"
export CVH_BENCHMARK_BINARY_STATE="$(digest < "$bin")"
for n in 1 2 3; do
    command=("$bin" --profile stable --cache-mode both --warmup 20 --iters 50
             --repeats 15 --threads 1 --session "$n" --ring-mib 64 --output "$out/pipeline-$n.csv")
    CVH_BENCHMARK_COMMAND="${command[*]}" "${command[@]}"
done
python3 scripts/report_pipeline_proof.py "$out"/pipeline-{1,2,3}.csv \
    --output-csv "$out/pipeline-aggregate.csv" --output-md "$out/pipeline.en.md"
