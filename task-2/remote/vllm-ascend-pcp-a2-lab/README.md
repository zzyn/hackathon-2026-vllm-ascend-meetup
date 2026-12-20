# vLLM-Ascend PCP A2 四卡实操脚本集

本仓库包含在 4 × Ascend 910B2（Atlas 800I A2，64 GiB HBM）上开展 **Prefill Context Parallelism（PCP）** 实操的全部参考脚本与裁剪模型配置，适用环境为 `vllm 0.34.0` + `vllm-ascend 0.34.0rc1` + `CANN 9.3.0`。

所有实验脚本均展开为**独立、可直接复制替换运行的完整命令**，无跨脚本环境变量传递。

---

## 一、目录结构与脚本位置

```text
.
├── K31-L47-E32-dummy/                          # 裁剪后的 dummy 模型配置与分词器文件
├── common/
│   ├── aisbench_adapter.py                     # 精确 Token ID 合成请求适配器
│   └── configs/
│       ├── warmup_1k.py                        # 1K × 4 并发预热配置
│       └── prefill_32k.py                      # 32K × 4 并发压测配置（输出 1 token）
└── experiments/
    ├── exp1-pcp-batch-tuning/                  # 实验一：PCP Batch 性能调优（1k / 4k / 8k）
    │   ├── serve-pcp4-1k.sh                    #   PCP4+EP4，max-num-batched-tokens=1024
    │   ├── serve-pcp4-4k.sh                    #   PCP4+EP4，max-num-batched-tokens=4096
    │   ├── serve-pcp4-8k.sh                    #   PCP4+EP4，max-num-batched-tokens=8192
    │   └── bench.sh                            #   1K×4 预热 + 32K×4 压测命令
    └── exp2-pcp-vs-tp/                         # 实验二：同配置 PCP 与 TP 对比（4k）
        ├── serve-pcp4.sh                       #   PCP4+EP4，max-num-batched-tokens=4096
        ├── serve-tp4.sh                        #   TP4+EP4，max-num-batched-tokens=4096
        └── bench.sh                            #   1K×4 预热 + 32K×4 压测命令
```

---

## 二、实验内容说明

两组实验统一使用 **`1K × 4` 预热 + `32K × 4` 并发压测（输出 1 token）**。

### 实验一：PCP Batch 性能调优（`experiments/exp1-pcp-batch-tuning/`）

- **实验目标**：固定 `PCP=4`、`EP=4` 及模型/显存基础参数，依次测试 `--max-num-batched-tokens` 为 **`1024`（1k）、`4096`（4k）、`8192`（8k）** 三个档位。
- **观察重点**：记录各档位启动日志中的单卡模型权重（`Model loading`）、峰值激活（`peak activation`）、可用 KV Cache 容量（`Available KV cache`），以及压测得到的 `Input Token Throughput` 与 `Avg TTFT`，结合实测数据寻找 A2 四卡上 PCP 的最优 Batch 预算。

### 实验二：同配置 PCP 与 TP 对比（`experiments/exp2-pcp-vs-tp/`）

- **实验目标**：在完全相同的 `--max-num-batched-tokens 4096` 与基础推理参数下，仅切换并行维度（`--prefill-context-parallel-size 4` vs `--tensor-parallel-size 4`），对比 **`PCP4 + EP4`** 与 **`TP4 + EP4`** 的表现。
- **观察重点**：对比两种策略在单卡模型权重占用、可用 KV Cache 并发倍率以及 32K 长序列 Prefill 吞吐与首 Token 延时（TTFT）上的差异与适用场景。

---

## 三、快速运行步骤

仓库已内置 `K31-L47-E32-dummy/`；确保本机 `aisbench-client` 目录位于仓库根目录下后，按以下两步执行：

1. **终端一（启动服务）**：打开对应实验目录的 `serve-*.sh`，复制整条 `vllm serve` 命令；按本组分配替换 `ASCEND_RT_VISIBLE_DEVICES`（如 `0,1,2,3` 或 `4,5,6,7`）与 `--port`（如 `19341` 或 `19342`）后在仓库根目录运行，等待日志出现 `Application startup complete.`。
2. **终端二（预热与压测）**：打开对应实验目录的 `bench.sh`，依次复制 1K 预热命令与 32K 压测命令在仓库根目录执行（若服务端端口非 `19341`，先将 `common/configs/warmup_1k.py` 与 `common/configs/prefill_32k.py` 中的 `host_port` 改为相同端口）。
3. **切换实验**：在终端一按 `Ctrl+C` 停止当前 `vllm serve` 并等待进程完全退出后，再复制下一组启动命令。

---

## 四、配置项含义说明

### 4.1 环境变量

| 变量名 | 示例值 | 含义与作用 |
| --- | --- | --- |
| `ASCEND_RT_VISIBLE_DEVICES` | `0,1,2,3` | 指定当前服务可见的 4 张 NPU 卡号（4 卡独立容器内一般为 `0,1,2,3`；同机共享环境按分配替换） |
| `PYTHONPATH` | `./common:./aisbench-client` | 仅压测端设置，让 `ais_bench` 加载 `common/aisbench_adapter.py` 与本地 `aisbench-client` |
| `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` | `1` | 强制离线加载本地 `./K31-L47-E32-dummy` 配置，避免访问外网 HuggingFace Hub |
| `VLLM_WORKER_MULTIPROC_METHOD` | `spawn` | 指定多进程 Worker 启动方式为 `spawn`，避免 NPU 上下文在 `fork` 下初始化异常 |
| `VLLM_SSM_CONV_STATE_LAYOUT` | `SD` | 适配 K3.1 混合架构中 KDA 线性注意力层的卷积状态内存布局 |
| `HCCL_OP_EXPANSION_MODE` | `AIV` | 将 HCCL 集合通信算子展开到 AI Vector Core 执行，提升多卡通信效率 |
| `HCCL_BUFFSIZE` | `128` | 设置 HCCL 通信缓冲区大小为 128 MB，控制多卡通信显存开销 |
| `OMP_NUM_THREADS` | `1` | 限制每个进程 OpenMP 线程数为 1，避免多 Worker 间 CPU 线程争抢 |
| `PYTORCH_NPU_ALLOC_CONF` | `expandable_segments:True` | 开启 PyTorch NPU 可扩展显存段分配，降低长序列运行期 HBM 碎片率 |
| `TORCH_DEVICE_BACKEND_AUTOLOAD` | `0` | 仅在压测端设置，避免 `ais_bench` 客户端进程额外初始化 NPU 后端占用显存 |

### 4.2 `vllm serve` 核心参数

| 参数 | 示例值 | 含义与作用 |
| --- | --- | --- |
| `--host` / `--port` | `127.0.0.1` / `19341` | 推理服务监听地址与端口，同机多组并行时各自使用不冲突端口 |
| `--served-model-name` | `kimi-k31-l47-e32` | 对外暴露的模型别名，与 `ais_bench` 配置中的 `model` 字段保持一致 |
| `--prefill-context-parallel-size` | `4` | 开启 Prefill Context Parallelism（PCP=4），沿序列维并行切分长 Prompt 计算 |
| `--tensor-parallel-size` | `4` | 开启 Tensor Parallelism（TP=4），沿权重与注意力头维度切分模型（实验二对照用） |
| `--enable-expert-parallel` | 开关 | 开启 MoE Expert Parallelism（EP），专家并行组跨越 `DP × PCP × TP`（本例 4 卡对应 `EP=4`） |
| `--max-num-batched-tokens` | `1024` / `4096` / `8192` | 单步调度允许处理的最大 Token 预算（Chunked Prefill 单 chunk 上限），直接影响峰值激活显存与吞吐 |
| `--max-num-seqs` | `32` | 单步最大并发序列数上限 |
| `--max-model-len` | `131200` | 服务支持的最大上下文总长度（128K 级别） |
| `--load-format dummy` | `dummy` | 使用随机初始化的虚拟权重启动，用于无真实权重包下的纯架构与性能实测 |
| `--quantization ascend` | `ascend` | 启用 Ascend 量化推理路径（配合模型配置中的 W4A8 量化描述） |
| `--trust-remote-code` | 开关 | 允许加载 `K31-L47-E32-dummy/` 中自带的自定义模型与分词器 Python 代码 |
| `--tokenizer-mode kimi_k3` | `kimi_k3` | 指定 Kimi K3 专用分词器模式 |
| `--language-model-only` | 开关 | 仅加载语言模型骨干，跳过视觉编码器以节省显存 |
| `--gpu-memory-utilization` | `0.85` | vLLM 预留给模型权重、激活与 KV Cache 的设备显存占比（留出 15% 余量给系统与通信） |
| `--block-size` | `768` | PagedAttention KV Cache 块大小，匹配 K3.1 混合注意力层对齐要求 |
| `--kv-cache-dtype` / `--attention_config.indexer_kv_dtype` | `int8` | 将主 KV Cache 与 DSA 稀疏注意力 Indexer KV 均压缩为 `int8`，显著提升 64 GiB 卡的 KV 容量 |
| `--enforce-eager` | 开关 | 以 Eager 模式运行，便于 PCP 场景快速启动与稳定验证 |
| `--additional-config` | `'{"enable_cpu_binding":false}'` | 关闭自动 CPU 绑核，避免单台 8 卡机两组并行时争抢相同 CPU 核心（注：`vllm-ascend 0.34.0rc1` 默认已开启 PCP 权重切分，vLLM V1 默认已开启 Chunked Prefill 与 Prefix Caching） |

### 4.3 `ais_bench` 压测配置与参数

| 项目 | 示例值 | 含义与作用 |
| --- | --- | --- |
| `common/configs/warmup_1k.py` | `length=1024, count=4, salt=0` | 生成 4 条独立随机 Token ID 的 1K 请求用于预热，种子与压测集隔离 |
| `common/configs/prefill_32k.py` | `length=32768, count=4, salt=32768001512` | 生成 4 条独立 32K 长度精确 Token ID 请求，客户端并发 `batch_size=4`，生成 `max_out_len=1` token，专测 Prefill 吞吐与 TTFT |
| `host_port`（配置文件内） | `19341` | 压测目标端口，需与 `vllm serve --port` 一致 |
| `-m perf` | `perf` | 以性能基准测试模式运行 `ais_bench` |
| `--num-prompts` | `4` | 本次发送的请求总条数 |
| `--num-warmups 0` | `0` | 禁用 `ais_bench` 内部复用同种子样本的自动预热，改由独立的 `warmup_1k.py` 完成预热 |
| `-w` | `results/...` | 压测日志与性能汇总 CSV/JSON 的输出目录 |
