#!/usr/bin/env bash
# Compile the same internal harness against a fixed product header snapshot.
set -euo pipefail
cd "$(dirname "$0")/../.."
rev=$(git rev-parse --verify "${1:?Supply a product revision}^{commit}")
suite=${2:-core_mat}
case $suite in core_mat|imgproc) ;; *) exit 2 ;; esac
cxx=${CXX:-c++}
root=${CVH_PAIR_BUILD:-build-perf-paired}
dir="$root/$rev"
src="benchmark/${suite}_header_benchmark.cpp"
target="$dir/cvh_benchmark_${suite}_header"
flags=(-O3 -DNDEBUG -DCVH_BENCHMARK_PAIRED_TIMING=1 -std=c++17 -I"$dir/include" -I"$dir/include/cvh/3rdparty/opencv_intrin")
mkdir -p "$dir"
if [[ ! -f "$dir/headers.rev" ]]; then
    git archive "$rev" include | tar -x -C "$dir"
    echo "$rev" > "$dir/headers.rev"
fi
test "$(cat "$dir/headers.rev")" = "$rev"
{
    echo "revision=$rev"
    echo "compiler=$(command -v "$cxx")"
    "$cxx" --version
    uname -sm
    echo "flags=${flags[*]}"
    shasum -a 256 "$src" benchmark/common/*.h
    find "$dir/include" -type f -exec shasum -a 256 {} + | LC_ALL=C sort | shasum -a 256
} > "$target.config"
if [[ ! -x "$target" ]] || ! cmp -s "$target.config" "$target.built" ||
    ! shasum -a 256 -c "$target.sha256" >/dev/null; then
    "$cxx" "${flags[@]}" "$src" -o "$target.next"
    mv "$target.next" "$target"
    cp "$target.config" "$target.built"
    shasum -a 256 "$target" > "$target.sha256"
fi
echo "$target"
