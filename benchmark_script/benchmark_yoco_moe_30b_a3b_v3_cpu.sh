#!/bin/bash
# YOCO-MoE-30B-A3B-V3: F16 vs I2_S CPU Benchmark
# Standard YOCO (no universal loop): 20 layers (10 self + 10 cross)
# 31.77B total params, ~3.45B active (top-8/128 experts)
#
# Usage: bash benchmark_yoco_moe_30b_a3b_v3_cpu.sh [threads] [numa_node]
# Examples:
#   bash benchmark_yoco_moe_30b_a3b_v3_cpu.sh 8
#   bash benchmark_yoco_moe_30b_a3b_v3_cpu.sh 8 0
# Quick check:
#   PROMPT_TOKENS=8 GEN_TOKENS=2 REPETITIONS=1 BATCH_SIZE=8 UBATCH_SIZE=8 bash benchmark_yoco_moe_30b_a3b_v3_cpu.sh 4

set -e

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${MODEL_DIR:-/home/v-huanxin/model_list/yoco-moe-30b-a3b-v3}"
F16_MODEL="${MODEL_DIR}/yoco-moe-30b-a3b-v3-bitnet-f16/ggml-model-f16.gguf"
I2S_MODEL="${MODEL_DIR}/yoco-moe-30b-a3b-v3-bitnet-i2s/ggml-model-i2_s.gguf"
BENCH="${BENCH:-${SCRIPT_DIR}/../build_script/build_bin_yoco_moe/bin/llama-bench}"
THREADS=${1:-4}
NUMA_NODE=${2:-""}
# PROMPT_TOKENS=${PROMPT_TOKENS:-128,256,512,1024,2048,4096,8192,16384,32768,65536}
# GEN_TOKENS=${GEN_TOKENS:-16,256,1024,2048}
PROMPT_TOKENS=${PROMPT_TOKENS:-128,256,512,1024}
GEN_TOKENS=${GEN_TOKENS:-16,32,64,128,256}
REPETITIONS=${REPETITIONS:-3}
BATCH_SIZE=${BATCH_SIZE:-2048}
UBATCH_SIZE=${UBATCH_SIZE:-512}

# Build CPU affinity prefix
TASKSET=""
if [ "$NUMA_NODE" = "all" ]; then
    TASKSET="numactl --interleave=0,1"
    echo "CPU Pinning: ALL NUMA nodes (interleaved memory)"
elif [ -n "$NUMA_NODE" ]; then
    TASKSET="numactl --cpunodebind=$NUMA_NODE --membind=$NUMA_NODE"
    CPUS=$(numactl --hardware 2>/dev/null | grep "node $NUMA_NODE cpus:" | sed 's/.*cpus: //')
    echo "CPU Pinning: NUMA node $NUMA_NODE (cores: $CPUS)"
fi

echo "========================================================"
echo "  YOCO-MoE-30B-A3B-V3: F16 vs I2_S Benchmark"
echo "  Config: 20 layers (10 self + 10 cross)"
echo "  d_model=3072, head=32, cross_head=32, kv_head=8"
echo "  head_dim=128, diff_v3=True, yoco_window=512"
echo "  MoE: 128 experts, top-8, ffn_dim=1280"
echo "  Total params: ~31.77B, Active: ~3.45B"
echo "  Threads: $THREADS"
[ -n "$NUMA_NODE" ] && echo "  CPU Affinity: NUMA node $NUMA_NODE"
echo "========================================================"
echo

# Check models exist
for m in "$F16_MODEL" "$I2S_MODEL"; do
    if [ ! -f "$m" ]; then
        echo "ERROR: Model not found: $m"
        echo "Run generate_yoco_moe_30b_a3b_v3_models.py first."
        exit 1
    fi
done

# Check bench binary
if [ ! -x "$BENCH" ]; then
    echo "ERROR: llama-bench not found or not executable: $BENCH"
    echo "Run build_script/build_yoco_moe_models.sh first."
    exit 1
fi

echo "--- Model Sizes ---"
echo "  F16:  $(du -h "$F16_MODEL" | cut -f1)"
echo "  I2_S: $(du -h "$I2S_MODEL" | cut -f1)"
echo

echo "--- F16 Benchmark ---"
$TASKSET "$BENCH" -m "$F16_MODEL" -t "$THREADS" \
    -p "$PROMPT_TOKENS" -n "$GEN_TOKENS" -r "$REPETITIONS" \
    -ngl 0 -b "$BATCH_SIZE" -ub "$UBATCH_SIZE"

# echo
# echo "--- I2_S Benchmark ---"
# $TASKSET $BENCH -m $I2S_MODEL -t $THREADS -p 128,256,512,1024 -n 16,32,64,128,256 -r 3 -ngl 0 || echo "⚠ I2_S benchmark failed."·

echo
echo "--- I2_S Benchmark ---"
$TASKSET "$BENCH" -m "$I2S_MODEL" -t "$THREADS" \
    -p "$PROMPT_TOKENS" -n "$GEN_TOKENS" -r "$REPETITIONS" \
    -ngl 0 -b "$BATCH_SIZE" -ub "$UBATCH_SIZE"

echo
echo "Done."

# 4线程
# numactl --physcpubind=0-3 --membind=0 bash /home/v-huanxin/code_list/bitnet-moe-script/benchmark_script/benchmark_yoco_moe_30b_a3b_v3_cpu.sh 4

# 8线程
# numactl --physcpubind=0-7 --membind=0 bash /home/v-huanxin/code_list/bitnet-moe-script/benchmark_script/benchmark_yoco_moe_30b_a3b_v3_cpu.sh 8

# 12线程
# numactl --physcpubind=0-11 --membind=0 bash /home/v-huanxin/code_list/bitnet-moe-script/benchmark_script/benchmark_yoco_moe_30b_a3b_v3_cpu.sh 12

# 16线程
# numactl --physcpubind=0-15 --membind=0 bash /home/v-huanxin/code_list/bitnet-moe-script/benchmark_script/benchmark_yoco_moe_30b_a3b_v3_cpu.sh 16

# 32线程
# numactl --physcpubind=0-31 --membind=0 bash /home/v-huanxin/code_list/bitnet-moe-script/benchmark_script/benchmark_yoco_moe_30b_a3b_v3_cpu.sh 32
