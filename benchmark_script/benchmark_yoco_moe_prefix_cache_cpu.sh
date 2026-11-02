#!/bin/bash
# YOCO-MoE-30B-A3B-V3: Prefix Cache CPU Benchmark
# Enable the desired model groups below; independent tables, no decode forwards.
#
# Usage: bash benchmark_yoco_moe_prefix_cache_cpu.sh [threads] [numa_node] [repetitions] [warmup]
# Examples:
#   bash benchmark_yoco_moe_prefix_cache_cpu.sh 4
#   bash benchmark_yoco_moe_prefix_cache_cpu.sh 4 0 3 1

set -e

MODEL_DIR="/data3/huangxin/model_list/yoco-moe-30b-a3b-v3"
F16_MODEL="${MODEL_DIR}/yoco-moe-30b-a3b-v3-bitnet-f16/ggml-model-f16.gguf"
I2S_MODEL="${MODEL_DIR}/yoco-moe-30b-a3b-v3-bitnet-i2s/ggml-model-i2_s.gguf"
BENCH="/data2/huangxin/yoco_moe_cache_experiments/bin/yoco-moe-prefix-snapshot"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RUNNER="${SCRIPT_DIR}/yoco_moe_prefix_cache_cpu/run_sweep.py"
THREADS=${1-8}
NUMA_NODE=${2:-none}
REPETITIONS=${3-3}
WARMUP=${4-1}
# Prefill_PROMPTS="128,256,512,1024,2048,4096,8192,16384,32768,65536,131077,262144"
Prefill_PROMPTS="128,256,512,1024,2048,4096,8192,16384,32768,65536"

if [[ $# -gt 4 || ! $THREADS =~ ^[1-9][0-9]*$ || ! $NUMA_NODE =~ ^(none|all|0|[1-9][0-9]*)$ ||
      ! $REPETITIONS =~ ^[1-9][0-9]*$ || ! $WARMUP =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: Usage: $0 [positive threads] [none|all|nonnegative numa_node] [repetitions] [warmup]"
    exit 1
fi
for COUNT in "$THREADS" "$REPETITIONS" "$WARMUP" "${NUMA_NODE//[a-z]/}"; do
    if [[ ${#COUNT} -gt 10 ]] || (( ${COUNT:-0} > 2147483647 )); then
        echo "ERROR: Argument exceeds the supported integer range."
        exit 1
    fi
done
if (( REPETITIONS > 1000 || WARMUP > 1000 )); then
    echo "ERROR: repetitions and warmup must be in [1, 1000]"
    exit 1
fi

echo "========================================================"
echo "  YOCO-MoE-30B-A3B-V3: Prefix Cache CPU Benchmark"
echo "  NUMA: $NUMA_NODE (runner owns CPU/memory binding)"
echo "  Threads: $THREADS"
echo "  Prompt tokens: $Prefill_PROMPTS"
echo "  Repetitions: $REPETITIONS; warmup: $WARMUP"
echo "  Performance only; logits/token correctness is NOT checked"
echo "========================================================"
echo

# Check benchmark tools; the runner checks only the selected model group.
if [ ! -x "$BENCH" ] || [ ! -f "$RUNNER" ]; then
    echo "ERROR: Prefix snapshot benchmark tools are missing."
    echo "Run build_script/build_yoco_moe_prefix_cache_cpu.sh first."
    exit 1
fi

# echo
# echo "--- F16 Long Sequence Benchmark ---"
# python3 -I "$RUNNER" --probe "$BENCH" \
#     --f16-model "$F16_MODEL" \
#     --threads "$THREADS" --numa-node "$NUMA_NODE" --pp-lengths "$Prefill_PROMPTS" \
#     --repetitions "$REPETITIONS" --warmup "$WARMUP" --performance-only

echo
echo "--- I2_S Long Sequence Benchmark ---"
python3 -I "$RUNNER" --probe "$BENCH" \
    --i2s-model "$I2S_MODEL" \
    --threads "$THREADS" --numa-node "$NUMA_NODE" --pp-lengths "$Prefill_PROMPTS" \
    --repetitions "$REPETITIONS" --warmup "$WARMUP" --performance-only

echo
echo "Done."
