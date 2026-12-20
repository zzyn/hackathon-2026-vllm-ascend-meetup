# 任务一实测结果：用 Recipes 在昇腾 A2 双卡上部署 Qwen3.8-27B (W8A8)

- 实测日期：2026-12-20（容器时间）
- 结论：**✅ 通过。** 服务在 2 张 910B 上以 TP2 方式启动成功；`/health` 返回 200；对话接口正常回答，`finish_reason` 为 `stop`；重跑一遍也通过了。
- 原始数据：`zzyn/serve.log`（重跑那一次的完整服务日志）；启动和验证脚本是 `serve.sh`、`verify.sh`、`rerun.sh`

## 1. 环境

| 检查项 | 结果 |
|---|---|
| Python | 3.12.13 |
| 计算卡 | 2 × 910B2（物理卡号 NPU 2、NPU 4，每张约 64 GiB），状态 OK，空闲 |
| vLLM | 0.34.0+empty（vllm-ascend 插件） |
| 共享内存 `/dev/shm` | 48G，未占用 |
| transformers / modelscope | 5.19.0（要求 ≥ 5.8.0）/ 1.37.1（要求 ≥ 1.18.1） |
| 模型权重 | `/model/Qwen3.8-27B-w8a8`，29G，10 个 safetensors 分片，附带 `quant_model_description.json`（ModelSlim W8A8） |

## 2. 部署配置

Recipes 页面的选项：Hardware **A2（Ascend 910B）** · Variant **W8A8 (ASCEND)** · Strategy **Tensor Parallel** · Preset **A2 Python frontend**

相对 Recipes 生成的命令只改了两处：

| 项 | Recipes 原值 | 实际使用 |
|---|---|---|
| 模型 | `Eco-Tech/Qwen3.8-27B-w8a8` | `/model/Qwen3.8-27B-w8a8`（本地权重） |
| 地址 | `--host 0.0.0.0` | `--host 127.0.0.1` |

其余参数原样保留：`--tensor-parallel-size 2` · `--served-model-name qwen3.8` · `--max-model-len 262144` · `--max-num-seqs 32` · `--max-num-batched-tokens 16384` · `--gpu-memory-utilization 0.9` · `--dtype bfloat16` · `--reasoning-parser qwen3` · `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` · `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` · `--additional-config '{"enable_cpu_binding":true}'` · `--mm-encoder-tp-mode data` 等。环境变量也照抄：`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`、`HCCL_BUFFSIZE=512`、`HCCL_OP_EXPANSION_MODE=AIV`、`VLLM_USE_MODELSCOPE=True`。

没有加 `--quantization ascend`。vLLM 通过 `quant_model_description.json` 自动识别了 W8A8 量化，权重正常加载。

## 3. 启动过程（重跑那次，01:56:47 到 02:01:51，约 5 分钟）

| 阶段 | 时间 | 耗时 |
|---|---|---|
| 解析参数，启动 API Server | 01:56:47 | - |
| 初始化 EngineCore（TP2 + MTP） | 01:57:40 | - |
| 加载权重 | 01:58:50（TP0）/ 01:58:56（TP1） | 38.97 s / 44.53 s（其中主模型权重 17.30 s，MTP 草稿头 1.81 s） |
| 编译、分配 KV cache、捕获计算图 | 02:01:13～02:01:27 | 引擎初始化共 152.70 s，其中编译占 107.38 s |
| 开始服务 | 02:01:51 | `Starting vLLM server on http://127.0.0.1:8000` |

捕获计算图（ACL graph）：主模型 FULL 模式 20 个尺寸，MTP 草稿模型 prefill 20 个尺寸、decode 15 个尺寸。日志里的 `ACL graph replay is active` 说明图模式生效了。

## 4. 显存（单卡）

可用显存 = 60.96 GiB × 0.9 = 54.86 GiB

| 指标 | TP0 | TP1 |
|---|---|---|
| 模型权重 | 14.56 GiB | 14.56 GiB |
| peak activation | 3.46 GiB | 1.42 GiB |
| 非 torch 显存 | 0.51 GiB | 0.49 GiB |
| NPU 计算图显存 | 0.59 GiB | 0.61 GiB |
| KV cache | 36.33 GiB | 38.40 GiB |

- 整个引擎的 KV cache 容量是 **1,063,896 tokens**，按每条请求 262,144 tokens 算，最大并发 **4.06**。
- TP0 的 peak activation 比 TP1 多约 2 GiB，可能是 rank 0 额外承担了采样等工作；所以 TP0 的 KV cache 也少一些。
- 两张卡的权重合计约 29.1 GiB，和磁盘上 29G 的权重大小一致。

## 5. 接口验证

### `/health`

```
HTTP/1.1 200 OK
server: uvicorn
```

### 对话接口（`verify.sh`：`model=qwen3.8`，`max_tokens=512`，提问「用三句话介绍一下 vLLM-Ascend。」）

下表是第一次启动后 01:48:57 那次验证的返回内容。重跑那次的验证请求也返回了 HTTP 200，但服务日志里没有保存回复内容。

| 字段 | 结果 |
|---|---|
| HTTP 状态 | 200 OK |
| `model` | `qwen3.8` |
| `system_fingerprint` | `vllm-0.34.0-tp2`（确认是 TP2） |
| `finish_reason` | `stop`（正常结束，没有被截断） |
| tokens | prompt 63 · completion 318（其中思考过程 217 个）· total 381 |
| `content` | 按要求用三句话介绍了 vLLM-Ascend：它是 vLLM 的昇腾适配版本；继承了 PagedAttention 和连续批处理；可以通过 OpenAI 兼容 API 提供服务 |
| `reasoning` | 思考过程单独放在 `reasoning` 字段（注意字段名是 `reasoning`，不是 `reasoning_content`） |

`max_tokens` 必须改到 512 的原因：这次回答的思考过程就用了 217 个 token。如果按 Recipes 默认的 32，token 会全部花在思考上，`content` 为空，`finish_reason` 为 `length`。

### MTP 投机解码（重跑那次的验证请求）

| 指标 | 值 |
|---|---|
| 草稿 / 接受 tokens | 339 / 204 |
| 平均接受率 | **60.2%** |
| 平均每步接受长度 | 2.81 tokens |
| 逐位置接受率 | 0.770 / 0.558 / 0.478 |
| 生成吞吐（10 s 窗口平均） | 19.4 tokens/s |

## 6. 运行中的提示（都不影响结果）

| 提示 | 说明 |
|---|---|
| `NPU Triton causal_conv1d_update is unavailable ... falling back to the PyTorch implementation` | Qwen3.8 线性注意力层的一个 Triton 算子在当前环境里不可用，退回了 PyTorch 实现。功能正常，但可能影响性能，值得反馈给 vllm-ascend |
| `No available shared memory broadcast block found in 60 seconds`（出现 2 次） | 编译期间 EngineCore 在等 worker，属正常现象 |
| triton `FutureWarning`、`kv-cache-dtype 'fp8' already exists` | 版本兼容提示 |
| `resource_tracker: leaked semaphore / shared_memory` | 进程退出时的 Python 多进程提示 |

## 7. 过程记录

1. 第一次启动：01:47 启动完成；01:48:57 验证通过（`/health` 200，对话正常）；01:50:50 服务收到停止信号，正常关闭。很可能是前台运行的终端被中断或关掉了。
2. 重跑：用 `rerun.sh` 依次停旧服务、检查环境、启动、等就绪、验证。02:01:51 就绪，接着验证通过。
3. 遇到的小问题：`ssh.md` 里 `ssh-p` 少了空格；日志文件名被误写成 `server.lgo`。两处都已改正。
