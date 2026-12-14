#!/usr/bin/env bash
# Package a committed revision and exercise a clean downstream installation.
set -euo pipefail
cd "$(dirname "$0")/.."
revision=$(git rev-parse --verify "HEAD^{commit}")
version=$(git show "$revision:VERSION.txt" | tr -d '[:space:]')
name="cvh-$version-${revision:0:12}"
out="${1:-build-release-archives}"
mkdir -p "$out"
out=$(cd "$out" && pwd)
archive="$out/$name.tar.gz"
if [[ ! -e "$archive" && ! -e "$archive.sha256" ]]; then
    git archive --format=tar.gz --prefix="$name/" -o "$archive" "$revision"
    (cd "$out" && shasum -a 256 "$name.tar.gz" > "$name.tar.gz.sha256")
fi
(cd "$out" && shasum -a 256 -c "$name.tar.gz.sha256")
test "$(gzip -dc "$archive" | { git get-tar-commit-id; cat >/dev/null; })" = "$revision"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/cvh-consumer.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
tar -xzf "$archive" -C "$tmp"
cd "$tmp"
cp -R "$name/examples" consumer
cmake -S "$name" -B package -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$tmp/prefix"
cmake --install package --config Release
# Relocate the install and hide both the source and package build directory.
mv prefix relocated
mv "$name" extracted
mv package package-hidden
cmake -S consumer -B installed -DCMAKE_BUILD_TYPE=Release -DCVH_EXAMPLE_GUI=ON \
    -DCMAKE_PREFIX_PATH="$tmp/relocated" -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF
cmake --build installed --config Release --parallel 2
ctest --test-dir installed -C Release --no-tests=error --output-on-failure
cmake -S consumer -B direct -DCVH_SOURCE="$tmp/extracted" \
    -DCVH_ENABLE_OPTIMIZATION=OFF -DCMAKE_CXX_STANDARD=20 -DCMAKE_BUILD_TYPE=Release
cmake --build direct --config Release --parallel 2
ctest --test-dir direct -C Release --no-tests=error --output-on-failure
echo "Verified $archive"
