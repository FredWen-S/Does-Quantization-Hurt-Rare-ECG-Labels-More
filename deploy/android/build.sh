#!/usr/bin/env bash
# Cross-compile ecg_bench for arm64 Android with the NDK, against the official ONNX Runtime AAR.
# The ORT version must match the PC's onnxruntime (used to build and check the INT8 model).
#   bash deploy/android/build.sh            -> deploy/android/out/{ecg_bench,libonnxruntime.so}
set -euo pipefail
ORT_VERSION="${ORT_VERSION:-1.32.0}"
SDK="${ANDROID_SDK:-$LOCALAPPDATA/Android/Sdk}"
NDK="${ANDROID_NDK:-$(ls -d "$SDK"/ndk/* | sort -V | tail -1)}"
CMAKE_BIN="$(ls -d "$SDK"/cmake/* | sort -V | tail -1)/bin"
HERE="$(cd "$(dirname "$0")" && pwd)"
# BUILD_DIR: put it on a short path on Windows; CMake's compiler probes fail past MAX_PATH (260)
WORK="${BUILD_DIR:-$HERE/.build}"
mkdir -p "$WORK" "$HERE/out"

AAR="$WORK/onnxruntime-android-$ORT_VERSION.aar"
if [ ! -f "$AAR" ]; then
  curl -sSfL -o "$AAR" "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/$ORT_VERSION/onnxruntime-android-$ORT_VERSION.aar"
fi
ORT_DIR="$WORK/ort-$ORT_VERSION"
if [ ! -d "$ORT_DIR" ]; then
  mkdir -p "$ORT_DIR" && (cd "$ORT_DIR" && unzip -q "$AAR" 'headers/*' 'jni/arm64-v8a/*')
fi

"$CMAKE_BIN/cmake" -S "$HERE" -B "$WORK/cmake" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$CMAKE_BIN/ninja.exe" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 -DCMAKE_BUILD_TYPE=Release \
  -DORT_DIR="$ORT_DIR" > "$WORK/configure.log"
"$CMAKE_BIN/cmake" --build "$WORK/cmake" > "$WORK/build.log"
cp "$WORK/cmake/ecg_bench" "$ORT_DIR/jni/arm64-v8a/libonnxruntime.so" "$HERE/out/"
echo "built: $HERE/out/ecg_bench (ORT $ORT_VERSION, NDK $(basename "$NDK"))"
