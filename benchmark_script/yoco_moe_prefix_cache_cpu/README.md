# YOCO-MoE CPU prefix-cache performance benchmark

沿用 `qwen36_prefix_cache_cuda` 的脚本结构和三模式：**recompute / dram / io-uring-direct**。当前默认按用户要求做 **performance-only 粗略性能测试**，使用原有 F16/I2_S 模型，不转换或替换模型。

## 1. 构建

```bash
bash /home/huangxin/code_list/bitnet-moe-script/build_script/build_yoco_moe_prefix_cache_cpu.sh 8
```

`[jobs]` 默认 8。此脚本构建 CPU 库和 probe，不加载模型、不执行 benchmark。需要 CMake、Clang、liburing 开发头文件/库，以及支持参考 AVX-512 配置的 CPU；不依赖 CUDA。

为兼容原 I2_S 格式，独立源码基线使用 BitNet `4af06fe908d772c2f7b2d74acee94f448a7c9ed9` 和 llama.cpp `c7a218c6eef1ead0c4b456887d26df7b4b59ba8e`。只在独立副本应用 `yoco_shared_kv.patch`，不修改原 BitNet 工作区、旧脚本或 CUDA 构建。

产物位于 `/data2/huangxin/yoco_moe_cache_experiments/`：

- `sources/<基线和补丁摘要>/BitNet/`：独立源码与外层 CPU kernels。
- `builds/<同一标识>/`：独立 CPU 库；允许增量构建。
- `bin/yoco-moe-prefix-snapshot`：下面 `BENCH` 指向的可执行程序。
- `bin/runtime.tsv`、`bin/runtime.sha256`：源码/库路径、版本和构建指纹。

已有源码副本必须通过完整指纹检查才能复用，不自动覆盖或删除被修改的副本。只调整 benchmark wrapper 中的线程、NUMA、长度、重复次数或模型组不需要重编译；修改核心代码、runner、补丁或 build 脚本后需重新构建。不要在测试中途重建。

## 2. 使用原模型测试

入口 `benchmark_yoco_moe_prefix_cache_cpu.sh` 使用：

```bash
MODEL_DIR="/data3/huangxin/model_list/yoco-moe-30b-a3b-v3"
F16_MODEL="${MODEL_DIR}/yoco-moe-30b-a3b-v3-bitnet-f16/ggml-model-f16.gguf"
I2S_MODEL="${MODEL_DIR}/yoco-moe-30b-a3b-v3-bitnet-i2s/ggml-model-i2_s.gguf"
BENCH="/data2/huangxin/yoco_moe_cache_experiments/bin/yoco-moe-prefix-snapshot"
```

`BENCH` 是上述 build 脚本生成的二进制，不能把它改成 build 脚本本身。入口不依赖新转换模型，也不会调用转换工具。

```bash
# [threads] [numa_node] [repetitions] [warmup]
bash /home/huangxin/code_list/bitnet-moe-script/benchmark_script/benchmark_yoco_moe_prefix_cache_cpu.sh 4
bash /home/huangxin/code_list/bitnet-moe-script/benchmark_script/benchmark_yoco_moe_prefix_cache_cpu.sh 8 0 3 1
```

默认 `4 / none / 3 / 1`；NUMA 支持 `none`、空字符串、节点编号或 `all`。runner 对 probe 使用节点绑定或 `--interleave=all`。F16 分组默认注释，I2_S 默认开启；取消/增加对应注释即可选择，各组独立输出表格，仅检查所选模型。

CPU 配置：GPU layers=0、KQV/operator offload 关闭、batch=2048、ubatch=512、F16 K/V、CPU flash attention。只支持标准 YOCO-MoE v3，不支持 YOCO-U。

默认长度按原顺序保留重复项：

```text
128,256,512,1024,2048,4096,8192,16384,32768,65536,131077,262144,128,256,512,1024,2048
```

每模型 17 个 case、三模式，共 **51 行汇总**。`ppN` 是完整输入，`P=N-1,S=1,D=0`；只将 context 向上对齐到 256，不改变输入或标签。`pp131077` 使用 context131328，`pp262144` 不再追加生成前向。重复长度使用独立编号目录，不覆盖日志、不去重，也不代表跨 case 缓存命中。

## 3. Performance-only 口径

wrapper 默认传入 `--performance-only`：

- 执行真实 prefill、前缀快照保存、DRAM/SSD 加载、状态恢复和 suffix 前向。
- 跳过 logits 读取、有限性/精度对比和 token 采样，不做 decode。
- 保留模型/runtime 指纹、快照身份与 CRC、字节数、恢复位置、容量和运行错误检查。
- 原生 trial 标记为 `measured_unverified`；metadata 写入 `validation_mode=performance_only`、`model_parity=not_checked_performance_only`。
- `sampled_output_count=0`；TTFT、采样时间、输出/decode 速率和 parity 为 NA，不冒充精度通过或真实首 token 延迟。

结果表报告：

- **prefill latency ms**：从请求开始到同步 prefill 完成，包含 clear、查找/校验、恢复和实际前向，不是 TTFT。
- **prefill eval t/s**：只计实际执行 token，重算为 P+S，缓存恢复为 S。
- **effective prompt t/s**：按完整 P+S 计算，并包含缓存恢复成本。
- 逐 trial 均值及样本标准差。

DRAM/SSD 各准备一次前缀快照；每次请求前执行不同 B 干扰；各模式先等量 warmup，再轮换顺序测量。capture/export/store/fsync 成本单独记录，不混入 hit request 耗时。性能模式不建立精度 golden。

**这是当前模型和后端计算/缓存路径的粗略耗时，不是正确推理的性能保证。** 原 I2_S 在早先严格检查中出现过非有限 logits；当前不以此阻止粗测，也不声称数值正确。去掉 `--performance-only` 可进入严格 logits/token 检查，但不能因此假设原模型或缓存一致性已通过。超过配置窗口4096的长输入同样不代表长上下文质量验证。

## 4. 缓存和日志

私有 YOCO 补丁使用现有 interleaved-SWA cache：10 个 self 层使用窗口，cross 层共用一个完整历史 KV 槽；不新增通用 memory 子系统。public 完整序列状态 API 保存/恢复两部分状态。不是 server、LRU、活跃 KV 分页或跨 case 调度器。

每次 runner 创建 `runs/sweep.XXXXXXXX/`：

- `summary.tsv`：宽格式耗时表，性能模式使用 `prefill_latency_mean_ms/stddev_ms`。
- `metadata.tsv`：完整有序长度、CPU 参数、模型组、验证模式和指纹。
- `index.tsv`：started/pass/failed；这里 pass 只表示该项耗时记录完整并发布，不表示精度通过。
- `cases/001-I2_S-pp128/`、`logs/001-I2_S-pp128.log` 等：各项原生数据、快照及日志。

SSD 读取使用 `io_uring+O_DIRECT`，绕过 OS page cache；不是原始 SSD 延迟，设备缓存不受控，无 buffered fallback。写入使用 buffered+fsync 和原子发布。默认 blob8 GiB、每 store16 GiB、磁盘保留16 GiB；各 case 文件保留，磁盘占用会累计。任何加载、导入或容量错误仍立即停止。

## 5. 小规模验证

只测一个长度，无需修改默认17项列表：

```bash
python3 -I /home/huangxin/code_list/bitnet-moe-script/benchmark_script/yoco_moe_prefix_cache_cpu/run_sweep.py \
    --probe /data2/huangxin/yoco_moe_cache_experiments/bin/yoco-moe-prefix-snapshot \
    --i2s-model /data3/huangxin/model_list/yoco-moe-30b-a3b-v3/yoco-moe-30b-a3b-v3-bitnet-i2s/ggml-model-i2_s.gguf \
    --threads 4 --numa-node none --pp-lengths 128 --repetitions 1 --warmup 1 --performance-only
```

无模型测试：`test_snapshot_store.cpp` 覆盖存储/统计，`python3 -I -B test_run_sweep.py [fixture_parent]` 覆盖调度和严格/性能模式输出。它们不等同于模型精度验证；`test_yoco_state.cpp` 是单独的严格诊断工具，不由性能入口自动执行。
