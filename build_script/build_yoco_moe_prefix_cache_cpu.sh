#!/bin/bash
# ==========================================================
# 构建 YOCO-MoE CPU 库和前缀缓存测试工具
#
# 固定基线独立导出、应用补丁，构建 probe 和 runtime 指纹
# 用法: bash build_yoco_moe_prefix_cache_cpu.sh [jobs]，默认 8
# ==========================================================
set -euo pipefail

ORIGINAL_DIR="/home/huangxin/code_list/BitNet"
BITNET_COMMIT="4af06fe908d772c2f7b2d74acee94f448a7c9ed9"
LLAMA_COMMIT="c7a218c6eef1ead0c4b456887d26df7b4b59ba8e"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SOURCE_DIR="$(cd "$SCRIPT_DIR/../benchmark_script" && pwd)/yoco_moe_prefix_cache_cpu"
PATCH="$SOURCE_DIR/yoco_shared_kv.patch"
ROOT="/data2/huangxin/yoco_moe_cache_experiments"
BIN_DIR="$ROOT/bin"
CXX="/usr/bin/clang++"
JOBS=${1-8}
if [[ $# -gt 1 || ! $JOBS =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: Usage: $0 [positive jobs, default 8]"
    exit 1
fi

for FILE in "$PATCH" "$SOURCE_DIR/snapshot_probe.cpp" "$SOURCE_DIR/snapshot_store.hpp" \
            "$SOURCE_DIR/benchmark_stats.hpp" "$SOURCE_DIR/run_sweep.py"; do
    if [ ! -f "$FILE" ]; then
        echo "ERROR: Missing source: $FILE"
        exit 1
    fi
done
PATCH_SHA256="$(sha256sum "$PATCH")"
PATCH_SHA256="${PATCH_SHA256%% *}"
SOURCE_KEY="${BITNET_COMMIT}-${LLAMA_COMMIT}-${PATCH_SHA256}"
SOURCE_COPY="$ROOT/sources/$SOURCE_KEY"
BITNET_DIR="$SOURCE_COPY/BitNet"
LLAMA_DIR="$BITNET_DIR/3rdparty/llama.cpp"
SOURCE_MANIFEST="$SOURCE_COPY/source.sha256"
CPU_BUILD_DIR="$ROOT/builds/$SOURCE_KEY"
LIB_DIR="$CPU_BUILD_DIR/bin"

# 完整相对路径清单也包含指向外层 CPU kernels 的已知源码链接。
source_manifest() {
    (cd "$BITNET_DIR"
     find . \( -type f -o -type l \) -printf '%P\0' | LC_ALL=C sort -z | xargs -0 -r sha256sum)
}

verify_source() {
    local CURRENT_SOURCE
    CURRENT_SOURCE="$(source_manifest)"
    if [[ "$(<"$SOURCE_MANIFEST")" != "$CURRENT_SOURCE" ]]; then
        echo "ERROR: Changed source snapshot; leave it untouched: $SOURCE_COPY"
        exit 1
    fi
    sha256sum --check --strict "$SOURCE_COPY/ready" > /dev/null
}

CMAKE_COMMON=(
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_C_COMPILER=clang
    -DCMAKE_CXX_COMPILER="$CXX"
    -DBUILD_SHARED_LIBS=ON
    -DLLAMA_USE_SYSTEM_GGML=OFF
    -DGGML_CPU=ON
    -DGGML_CUDA=OFF
    -DGGML_BACKEND_DL=OFF
    -DGGML_CPU_ALL_VARIANTS=OFF
    -DGGML_NATIVE=ON
    -DGGML_OPENMP=OFF
    -DBITNET_X86_TL2=OFF
    -DLLAMA_BUILD_COMMON=ON
    -DLLAMA_BUILD_TOOLS=ON
    -DLLAMA_BUILD_EXAMPLES=ON
    -DGGML_AVX=ON
    -DGGML_AVX2=ON
    -DGGML_AVX512=ON
    -DGGML_AVX512_VBMI=ON
    -DGGML_AVX512_VNNI=ON
    -DGGML_AVX512_BF16=ON
    -DGGML_FMA=ON
    -DGGML_F16C=ON
    # 导出目录不查询 git HEAD；版本来自固定基线。
    -DLLAMA_BUILD_COMMIT="$LLAMA_COMMIT"
    -DLLAMA_BUILD_NUMBER=0
    -DGIT_EXECUTABLE=/usr/bin/false
    -DGIT_EXE=OFF
)

echo "========================================================"
echo "  构建 YOCO-MoE CPU 库和前缀缓存测试工具"
echo "  源码:     ${BITNET_DIR}"
echo "  CPU 库:   ${LIB_DIR}"
echo "  补丁:     ${PATCH_SHA256}"
echo "  编译并行数: ${JOBS}"
echo "  输出:     ${BIN_DIR}"
echo "========================================================"

mkdir -p "$ROOT/sources" "$ROOT/builds" "$BIN_DIR"
if [[ -e "$SOURCE_COPY" || -L "$SOURCE_COPY" ]]; then
    if [[ ! -d "$SOURCE_COPY" || -L "$SOURCE_COPY" || ! -d "$BITNET_DIR" || -L "$BITNET_DIR" ||
          ! -s "$SOURCE_MANIFEST" || -L "$SOURCE_MANIFEST" || ! -s "$SOURCE_COPY/ready" || -L "$SOURCE_COPY/ready" ]]; then
        echo "ERROR: Incomplete source snapshot; leave it untouched: $SOURCE_COPY"
        exit 1
    fi
    verify_source
else
    mkdir "$SOURCE_COPY" "$BITNET_DIR"
    git -C "$ORIGINAL_DIR" archive "$BITNET_COMMIT" | tar -x -C "$BITNET_DIR"
    mkdir -p "$LLAMA_DIR"
    git -C "$ORIGINAL_DIR/3rdparty/llama.cpp" archive "$LLAMA_COMMIT" | tar -x -C "$LLAMA_DIR"
    patch --batch --forward --no-backup-if-mismatch -d "$LLAMA_DIR" -p1 < "$PATCH"
    source_manifest > "$SOURCE_MANIFEST"
    sha256sum "$SOURCE_MANIFEST" > "$SOURCE_COPY/ready"
fi

cmake -S "$BITNET_DIR" -B "$CPU_BUILD_DIR" "${CMAKE_COMMON[@]}"
cmake --build "$CPU_BUILD_DIR" --target llama -j"$JOBS"

"$CXX" -std=c++17 -O2 -pthread \
    -I "$LLAMA_DIR/include" -I "$LLAMA_DIR/ggml/include" \
    "$SOURCE_DIR/snapshot_probe.cpp" -L "$LIB_DIR" \
    -Wl,-rpath,"$LIB_DIR" \
    -lllama -lggml -lggml-base -luring -o "$BIN_DIR/yoco-moe-prefix-snapshot"
verify_source

# 记录运行入口实际解析的 liburing；CPU 库不能依赖 CUDA。
DEPENDENCIES="$(LD_LIBRARY_PATH="$LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd "$BIN_DIR/yoco-moe-prefix-snapshot")"
if grep -Eqi 'not found|lib(ggml-cuda|cuda|cudart|cublas|nvrtc)' <<< "$DEPENDENCIES"; then
    echo "ERROR: Missing library or unexpected CUDA dependency."
    exit 1
fi
URING_LIB=""
while read -r NAME ARROW RESOLVED REST; do
    if [[ $NAME == liburing.so* && $ARROW == '=>' ]]; then
        URING_LIB="$RESOLVED"
    fi
done <<< "$DEPENDENCIES"
if [[ ! -f "$URING_LIB" ]]; then
    echo "ERROR: Could not resolve liburing."
    exit 1
fi

printf 'key\tvalue\nsource_dir\t%s\nsource_manifest\t%s\nlib_dir\t%s\nbitnet_commit\t%s\nllama_commit\t%s\npatch_sha256\t%s\n' \
    "$BITNET_DIR" "$SOURCE_MANIFEST" "$LIB_DIR" "$BITNET_COMMIT" "$LLAMA_COMMIT" "$PATCH_SHA256" \
    > "$BIN_DIR/runtime.tsv.tmp"
mv "$BIN_DIR/runtime.tsv.tmp" "$BIN_DIR/runtime.tsv"
# 调参入口不计入构建指纹；实际运行参数由 runner 写入 metadata。
sha256sum \
    "$BIN_DIR/runtime.tsv" "$SOURCE_MANIFEST" "$SOURCE_COPY/ready" "$PATCH" \
    "$BIN_DIR/yoco-moe-prefix-snapshot" "$URING_LIB" "$(readlink -e "$URING_LIB")" \
    "$SOURCE_DIR/snapshot_probe.cpp" "$SOURCE_DIR/snapshot_store.hpp" \
    "$SOURCE_DIR/benchmark_stats.hpp" "$SOURCE_DIR/run_sweep.py" \
    "$SCRIPT_DIR/build_yoco_moe_prefix_cache_cpu.sh" \
    "$LLAMA_DIR"/include/*.h "$LLAMA_DIR"/ggml/include/*.h \
    "$CPU_BUILD_DIR/CMakeCache.txt" \
    "$CPU_BUILD_DIR/3rdparty/llama.cpp/common/build-info.cpp" \
    "$LIB_DIR"/lib{llama,ggml,ggml-base,ggml-cpu}.so* \
    > "$BIN_DIR/runtime.sha256.tmp"
mv "$BIN_DIR/runtime.sha256.tmp" "$BIN_DIR/runtime.sha256"

echo ""
echo "========================================================"
echo "  构建完成！"
echo "  probe:    ${BIN_DIR}/yoco-moe-prefix-snapshot"
echo "  manifest: ${BIN_DIR}/runtime.sha256"
echo "========================================================"
