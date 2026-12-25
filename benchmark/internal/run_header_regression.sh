#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPORT_SCRIPT="${ROOT_DIR}/benchmark/common/benchmark_report.py"

BASELINE_REF=""
SUITE="all"
PROFILE="quick"
BUILD_TYPE="Release"
OUTPUT_DIR="${ROOT_DIR}/benchmark/results/internal"
WARMUP=""
ITERS=""
REPEATS=""
MAX_SLOWDOWN="0.08"
KEEP_WORKTREE=0
PAIRS=""
CONTROL=false

usage() {
  cat <<USAGE
Usage: $(basename "$0") (--baseline-ref <git-ref> | --control) [options]

Options:
  --suite core_mat|imgproc|all
  --profile quick|stable|full|micro
  --build-type Release|RelWithDebInfo|Debug
  --output-dir <path>
  --warmup N
  --iters N
  --repeats N
  --max-slowdown FLOAT
  --pairs N  (stable defaults to six, other profiles to one)
  --control  (time the current binary against itself)
  --keep-worktree
  --help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --baseline-ref)
      BASELINE_REF="$2"
      shift 2
      ;;
    --suite)
      SUITE="$2"
      shift 2
      ;;
    --profile)
      PROFILE="$2"
      shift 2
      ;;
    --build-type)
      BUILD_TYPE="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --warmup)
      WARMUP="$2"
      shift 2
      ;;
    --iters)
      ITERS="$2"
      shift 2
      ;;
    --repeats)
      REPEATS="$2"
      shift 2
      ;;
    --max-slowdown)
      MAX_SLOWDOWN="$2"
      shift 2
      ;;
    --pairs)
      PAIRS="$2"
      shift 2
      ;;
    --control)
      CONTROL=true
      shift
      ;;
    --keep-worktree)
      KEEP_WORKTREE=1
      shift
      ;;
    --help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown arg: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "$CONTROL" == true ]]; then
  [[ -z "$BASELINE_REF" ]] || { echo "Use --control alone" >&2; exit 2; }
  BASELINE_REF=HEAD
fi

if [[ -z "${BASELINE_REF}" ]]; then
  echo "--baseline-ref is required" >&2
  usage >&2
  exit 2
fi

if [[ "${SUITE}" != "core_mat" && "${SUITE}" != "imgproc" && "${SUITE}" != "all" ]]; then
  echo "Unsupported --suite=${SUITE}" >&2
  exit 2
fi

if [[ "${PROFILE}" == "micro" ]]; then
  BENCH_PROFILE="quick"
else
  BENCH_PROFILE="${PROFILE}"
fi

if [[ -z "$PAIRS" ]]; then
  PAIRS=1
  if [[ "$BENCH_PROFILE" == stable ]]; then PAIRS=6; fi
fi
[[ "$PAIRS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid pair count" >&2; exit 2; }
if [[ "$BENCH_PROFILE" == stable ]]; then
  [[ "$BUILD_TYPE" == Release ]] || { echo "Stable requires Release" >&2; exit 2; }
  WARMUP="${WARMUP:-2}"
  ITERS="${ITERS:-20}"
  REPEATS="${REPEATS:-5}"
fi

CURRENT_COMMIT="$(git -C "$ROOT_DIR" rev-parse HEAD)"
CURRENT_DIRTY_JSON=false
CURRENT_LABEL="${CURRENT_COMMIT:0:12}"
if [[ -n "$(git -C "$ROOT_DIR" status --porcelain)" ]]; then
  CURRENT_DIRTY_JSON=true
  CURRENT_LABEL="$CURRENT_LABEL-dirty"
fi
BASELINE_COMMIT="$(git -C "$ROOT_DIR" rev-parse --verify "$BASELINE_REF^{commit}")"
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
WORK="$OUTPUT_DIR/${BASELINE_COMMIT:0:12}_to_${CURRENT_LABEL}_${BUILD_TYPE}_headers"
BASELINE_WORKTREE="$WORK/baseline-worktree"
BASELINE_BUILD="$WORK/build-baseline"
CURRENT_BUILD="$WORK/build-current"
mkdir -p "$WORK"
RUN_DIR="$(mktemp -d "$WORK/${BENCH_PROFILE}-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
echo "header_regression: output_dir=$RUN_DIR"

configure_build() {
  cmake -S "$1" -B "$2" -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DCVH_ENABLE_OPTIMIZATION=ON -DCVH_BUILD_TESTS=OFF -DCVH_BUILD_BENCHMARKS=ON >/dev/null
}

# Both builds use the current harness, including its per-case sampling rules.
# Never copy files into, or force-remove, an existing checkout.
if [[ "$CONTROL" == true ]]; then
  BASELINE_BUILD="$CURRENT_BUILD"
else
  if [[ ! -e "$BASELINE_WORKTREE/.git" ]]; then
    git -C "$ROOT_DIR" worktree add --detach "$BASELINE_WORKTREE" "$BASELINE_COMMIT" >/dev/null
    if [[ "$KEEP_WORKTREE" != 1 ]]; then
      trap 'git -C "$ROOT_DIR" worktree remove "$BASELINE_WORKTREE"' EXIT
    fi
  fi
  [[ "$(git -C "$BASELINE_WORKTREE" rev-parse HEAD)" == "$BASELINE_COMMIT" &&
     -z "$(git -C "$BASELINE_WORKTREE" status --porcelain)" ]] || {
    echo "Baseline checkout is dirty or points at another commit" >&2
    exit 2
  }
  src="$WORK/baseline-source"
  mkdir -p "$src/benchmark"
  link_input() {
    if [[ ! -L "$2" ]]; then ln -s "$1" "$2"; fi
    [[ "$(readlink "$2")" == "$1" ]]
  }
  link_input "$BASELINE_WORKTREE/include" "$src/include"
  for file in CMakeLists.txt VERSION.txt cmake benchmark/common; do
    link_input "$ROOT_DIR/$file" "$src/$file"
  done
  for file in "$ROOT_DIR"/benchmark/*_header_benchmark.cpp; do
    link_input "$file" "$src/benchmark/${file##*/}"
  done
  configure_build "$src" "$BASELINE_BUILD"
fi
configure_build "$ROOT_DIR" "$CURRENT_BUILD"

suites=("$SUITE")
if [[ "$SUITE" == all ]]; then suites=(core_mat imgproc); fi
for suite in "${suites[@]}"; do
  target="cvh_benchmark_${suite}_header"
  if [[ "$CONTROL" != true ]]; then
    cmake --build "$BASELINE_BUILD" --target "$target" --parallel 2 >/dev/null
  fi
  cmake --build "$CURRENT_BUILD" --target "$target" --parallel 2 >/dev/null
done

python3 - "$RUN_DIR" "$BASELINE_REF" "$BASELINE_COMMIT" "$CURRENT_COMMIT" "$CURRENT_DIRTY_JSON" \
  "$BENCH_PROFILE" "$BUILD_TYPE" "$MAX_SLOWDOWN" "$PAIRS" "$CONTROL" "$SUITE" \
  "$BASELINE_BUILD" "$CURRENT_BUILD" "${suites[@]}" <<'PY'
import hashlib, json, sys
from pathlib import Path
(dest, ref, baseline, head, dirty, profile, build_type, limit, count, control, suite, a, b, *suites) = sys.argv[1:]
meta = dict(mode="internal_regression", baseline_ref=ref, baseline_commit=baseline,
            current_commit=head, current_dirty=dirty == "true", profile=profile,
            build_type=build_type, max_slowdown=limit, pairs=int(count), control=control == "true",
            suite=suite, target_profile="headers", benchmark_schema_version=2,
            order=["AB" if i % 2 == 0 else "BA" for i in range(int(count))])
meta["binaries"] = {s: [hashlib.sha256((Path(d) / f"cvh_benchmark_{s}_header").read_bytes()).hexdigest()
                       for d in (a, b)] for s in suites}
(Path(dest) / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
PY

args=(--profile "$BENCH_PROFILE")
if [[ -n "$WARMUP" ]]; then args+=(--warmup "$WARMUP"); fi
if [[ -n "$ITERS" ]]; then args+=(--iters "$ITERS"); fi
if [[ -n "$REPEATS" ]]; then args+=(--repeats "$REPEATS"); fi
export OMP_NUM_THREADS=1 OMP_DYNAMIC=false OPENBLAS_NUM_THREADS=1
for ((i=1; i<=PAIRS; ++i)); do
  order=(baseline current)
  if ((i % 2 == 0)); then order=(current baseline); fi
  for suite in "${suites[@]}"; do
    for role in "${order[@]}"; do
      build="$BASELINE_BUILD"
      if [[ "$role" == current ]]; then build="$CURRENT_BUILD"; fi
      "$build/cvh_benchmark_${suite}_header" "${args[@]}" \
        --output "$RUN_DIR/${suite}_s${i}_$role.csv" >/dev/null
    done
  done
done

status=0
for suite in "${suites[@]}"; do
  inputs=()
  if [[ "$CONTROL" == true ]]; then inputs+=(--control); fi
  if [[ "$BENCH_PROFILE" == stable ]]; then inputs+=(--stable); fi
  for ((i=1; i<=PAIRS; ++i)); do
    inputs+=(--baseline "$RUN_DIR/${suite}_s${i}_baseline.csv"
             --current "$RUN_DIR/${suite}_s${i}_current.csv")
  done
  rc=0
  python3 "$REPORT_SCRIPT" internal --suite "$suite" "${inputs[@]}" \
    --max-slowdown "$MAX_SLOWDOWN" --output-md "$RUN_DIR/${suite}_report.md" \
    --output-json "$RUN_DIR/${suite}_summary.json" || rc=$?
  if ((rc > status)); then status=$rc; fi
done
exit "$status"
