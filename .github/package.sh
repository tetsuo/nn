#!/usr/bin/env bash
set -euo pipefail

version=$1
target=$2
src=$(cd "$(dirname "$0")/.." && pwd)
name="nn-$version-$target"
work=$(mktemp -d "$PWD/nn-package.XXXXXX")
trap 'rm -rf "$work"' EXIT
prefix="$work/$name"
mlx=OFF

case "$(uname -sm):$target" in
  "Linux x86_64:linux-x86_64-cpu"|"Linux aarch64:linux-arm64-cpu") ;;
  "Darwin arm64:macos-arm64-cpu") export MACOSX_DEPLOYMENT_TARGET=14.0 ;;
  "Darwin arm64:macos-arm64-metal")
    mlx=ON
    export MACOSX_DEPLOYMENT_TARGET=26.0
    CMAKE_PREFIX_PATH=$(brew --prefix mlx-c)
    export CMAKE_PREFIX_PATH
    ;;
  *) echo "Unsupported host or target: $target" >&2; exit 1 ;;
esac

for shared in OFF ON; do
  build="$work/build-$shared"
  cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib \
    -DNN_VERSION="$version" -DNN_ARCH_FLAGS= -DNN_MLX="$mlx" -DBUILD_SHARED_LIBS="$shared"
  cmake --build "$build" --parallel
  cmake --install "$build"
done

{
  echo "$name"
  git -C "$src" rev-parse HEAD
  cc --version | awk 'NR == 1'
  cmake --version | awk 'NR == 1'
  if [[ $target == linux-* ]]; then
    dpkg-query -W libopenblas-dev
  else
    echo "macOS $MACOSX_DEPLOYMENT_TARGET+"
    if [[ $mlx == ON ]]; then
      for dep in mlx mlx-c; do
        keg=$(brew --prefix "$dep")
        (cd -P "$keg" && echo "$dep ${PWD##*/}")
      done
    fi
  fi
} > "$prefix/build.txt"

mkdir -p dist "$work/unpacked"
tar -czf "dist/$name.tar.gz" -C "$work" "$name"
mv "$prefix" "$work/original"
tar -xzf "dist/$name.tar.gz" -C "$work/unpacked"

cat > "$work/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.23)
project(consumer C)
find_package(nn ${VERSION} EXACT CONFIG REQUIRED)
get_target_property(kind nn::nn TYPE)
if((BUILD_SHARED_LIBS AND NOT kind STREQUAL "SHARED_LIBRARY") OR
   (NOT BUILD_SHARED_LIBS AND NOT kind STREQUAL "STATIC_LIBRARY"))
  message(FATAL_ERROR "Unexpected nn::nn type: ${kind}")
endif()
add_executable(consumer main.c)
target_link_libraries(consumer PRIVATE nn::nn)
if(METAL)
  target_compile_definitions(consumer PRIVATE METAL)
endif()
EOF
cat > "$work/main.c" <<'EOF'
#include <nn.h>
#ifdef METAL
#include <nn_mlx.h>
#endif
int main(void) {
    const float x[] = {1, 2, 3}, w[] = {4, 5, 6};
    float y;
    nn_linear_nobias(&y, x, w, 1, 3, 1);
#ifdef METAL
    nn_mlx_quantized_free(NULL);
#endif
    return y != 32;
}
EOF

for shared in OFF ON; do
  build="$work/consumer-$shared"
  cmake -S "$work" -B "$build" -DCMAKE_PREFIX_PATH="$work/unpacked/$name" \
    -DVERSION="$version" -DBUILD_SHARED_LIBS="$shared" -DMETAL="$mlx"
  cmake --build "$build"
  "$build/consumer"
done
