# 任务二执行计划：vLLM-Ascend PCP 在 A2 四卡上的实操

来源：`Meetup上海站-任务2指南.pdf` → 仓库 https://github.com/pisceskkk/vllm-ascend-pcp-a2-lab（本地克隆在 `vllm-ascend-pcp-a2-lab/`）

环境要求：4 × Ascend 910B2（64 GiB HBM）· vllm 0.34.0 · vllm-ascend 0.34.0rc1 · CANN 9.3.0

## 进度

- [x] 第 0 步：拿到 4 卡容器并登录（4× 910B2，物理卡号 0/1/6/7，均空闲）
- [x] 第 1 步：检查环境（NPU count 4 / vllm 0.34.0+empty / vllm-ascend 0.34.0rc1 / shm 48G；仓库 dac1678 与本地一致）
- [x] 第 2 步：准备仓库和 aisbench-client（容器已预置）
- [x] 第 3 步：实验一 PCP4 batch 调优（1k / 4k / 8k）：最优档为 4k，结论见「实验结论」
- [x] 第 4 步：实验二 PCP4 和 TP4 对比（4k）：PCP4 prefill 快约 10%，TP4 的 KV cache 多约 37%，结论见「实验结论」
- [ ] 第 5 步：整理结果、收尾（结果已整理，原始日志在 `remote/`；**还差：举手请现场老师验收**）

---

## 第 0 步：拿到 4 卡容器并登录

- 任务一的容器只有 2 张卡（NPU 2、4），**跑不了任务二**。向现场老师确认任务二用的 4 卡容器
- 登录：`ssh -p 40000 root@39.174.138.111`（密码见根目录 `ssh.md`）
- 如果还是任务一的容器：先 `pkill -f "vllm serve"` 停掉任务一的服务，再确认卡数

## 第 1 步：检查环境

| # | 检查项 | 命令 | 应该看到 |
|---|---|---|---|
| 1 | 计算卡 | `npu-smi info` | **4 张** 910B2，没有进程在跑 |
| 2 | vLLM | `vllm --version` | 0.34.0 |
| 3 | vllm-ascend | `pip show vllm-ascend \| grep Version` | 0.34.0rc1 |
| 4 | 共享内存 | `df -h /dev/shm` | 有足够空间 |
| 5 | 端口 | `ss -ltn \| grep 19341` | 没有输出（端口空闲） |

## 第 2 步：准备仓库和 aisbench-client

> 实测：容器里已预置仓库 `/vllm-workspace/vllm-ascend-pcp-a2-lab`，`aisbench-client` 也已在其根目录，**无需 clone / 软链**，只需把 `run_all.sh` 传上去。下面的 clone / find 步骤仅作备用。

```bash
cd ~/zzyn   # 或其他工作目录
git clone https://github.com/pisceskkk/vllm-ascend-pcp-a2-lab.git
cd vllm-ascend-pcp-a2-lab
```

容器连不上 GitHub 时，在 Mac 本机执行：

```bash
scp -P 40000 -r task-2/vllm-ascend-pcp-a2-lab root@39.174.138.111:~/zzyn/
```

**aisbench-client 不在仓库里**，需要放到仓库根目录。先在容器里找：

```bash
find / -maxdepth 4 -type d -name "aisbench-client" 2>/dev/null
ln -s <找到的路径> ./aisbench-client
```

找不到的话，问现场老师要。

把 `run_all.sh` 放到仓库根目录（在 Mac 本机执行）：

```bash
scp -P 40000 task-2/run_all.sh root@39.174.138.111:/vllm-workspace/vllm-ascend-pcp-a2-lab/
```

## 第 3 步：实验一 PCP4 batch 调优

固定 PCP=4、EP=4，依次测试 `--max-num-batched-tokens` 为 1024 / 4096 / 8192。

**方式 A：一键跑完（推荐）**

```bash
cd /vllm-workspace/vllm-ascend-pcp-a2-lab
bash run_all.sh pcp4-1k pcp4-4k pcp4-8k
```

**方式 B：手动跑（按 README）**

终端一，启动服务：

```bash
bash experiments/exp1-pcp-batch-tuning/serve-pcp4-1k.sh
```

等日志出现 `Application startup complete.`。

终端二，预热并压测：

```bash
bash experiments/exp1-pcp-batch-tuning/bench.sh
```

压测完回到终端一按 `Ctrl+C`，等进程完全退出后，换 `serve-pcp4-4k.sh`、`serve-pcp4-8k.sh` 重复上面的步骤。

### 一键重跑

```bash
cd /vllm-workspace/vllm-ascend-pcp-a2-lab
bash rerun.sh              # 停掉旧任务、归档旧结果到 archive/<时间>/、后台重跑全部 4 组
bash rerun.sh pcp4-1k      # 只重跑指定组
tail -f run_all.out
```

## 第 4 步：实验二 PCP4 和 TP4 对比

`--max-num-batched-tokens` 都是 4096，只切换并行方式。PCP4 4k 的参数和实验一的 `pcp4-4k` 完全一样，可以直接复用那次的结果。

```bash
bash run_all.sh tp4-4k
```

想完整重跑实验二：

```bash
bash run_all.sh pcp4-4k tp4-4k
```

## 第 5 步：整理结果、收尾

- 汇总在 `results/summary.txt`，服务日志在 `logs/serve-*.log`，压测日志在 `logs/bench-*.log`
- 填下面的结果表
- 完成后**举手示意现场老师**；任务一、任务二和问卷都完成后，去签到处领礼品和餐券

### 结果记录

四组压测都是 4/4 成功、0 失败。原始数据在 `remote/logs/`、`remote/results/`。

| 配置 | 单卡权重（Model loading） | peak activation | Available KV cache | Input Token Throughput | Avg TTFT |
|---|---|---|---|---|---|
| PCP4+EP4 · 1k | 26.62 GiB | 1.57 GiB | 23.11 GiB（1,973,355 tokens，131K 请求并发 15.04x） | 2161.27 token/s | 37964.7 ms（min 15249.3 / median 38006.9 / max 60595.7） |
| PCP4+EP4 · 4k | 26.64 GiB | 5.06 GiB | 19.59 GiB（1,673,469 tokens，131K 请求并发 12.76x） | 2496.78 token/s | 32843.4 ms（min 13239.5 / median 32844.3 / max 52445.4） |
| PCP4+EP4 · 8k | 26.67 GiB | 9.72 GiB | 14.90 GiB（1,271,836 tokens，131K 请求并发 9.69x） | 1814.05 token/s | 46695.7 ms（min 17931.8 / median 48323.8 / max 72203.7） |
| TP4+EP4 · 4k | 19.30 GiB | 4.66 GiB | 26.90 GiB（2,300,016 tokens，131K 请求并发 17.53x） | 2269.74 token/s | 36125.4 ms（min 14554.9 / median 36124.9 / max 57697.1） |

要回答的问题：

1. 实验一：batch 越大，peak activation 越高、KV cache 越少，吞吐和 TTFT 怎么变？A2 四卡上哪一档最优？
2. 实验二：PCP4 和 TP4 的单卡权重、KV cache 容量、32K prefill 吞吐和 TTFT 分别差多少？各自适合什么场景？

## 实验结论

测试条件：4 × 910B2 · PCP4 / TP4 + EP4 · K3.1 dummy（W4A8，47 层）· KV int8 · `gpu-memory-utilization 0.85`（单卡 51.81 GiB）· 负载为 1K×4 预热 + 32K×4 并发、每条输出 1 token。所有数据都是在 2026-12-20 实测，每组只跑了一次。

### 实验一：PCP4 的 batch 预算调优

| batch 预算 | 单卡权重 | peak activation | KV cache | 吞吐 | Avg TTFT | TTFT 最快 / 最慢 |
|---|---|---|---|---|---|---|
| 1k | 26.62 GiB | 1.57 GiB | 23.11 GiB | 2161 token/s | 38.0 s | 15.2 / 60.6 s |
| **4k** | 26.64 GiB | 5.06 GiB | 19.59 GiB | **2497 token/s** | **32.8 s** | 13.2 / 52.4 s |
| 8k | 26.67 GiB | 9.72 GiB | 14.90 GiB | 1814 token/s | 46.7 s | 17.9 / 72.2 s |

**结论：A2 四卡上，PCP4 的 `--max-num-batched-tokens` 选 4096 最合适。**

1. **显存：激活多占的部分，全部从 KV cache 里扣。** 三档的单卡权重都在 26.6 GiB 左右，和 batch 预算无关。peak activation 随预算变大：1k 到 8k 预算是 8 倍，激活涨了约 6.2 倍（1.57 到 9.72 GiB）。可用显存总量是固定的，所以 KV cache 从 23.11 GiB 降到 14.9 GiB，少了约 36%。各档都满足：权重 + 激活 + 非 torch 占用（约 0.53 GiB）+ KV cache ≈ 51.81 GiB。
2. **性能先变好再变差，4k 是拐点。**
   - 1k 到 4k：吞吐高了约 15.5%，平均 TTFT 短了约 13.5%。1k 每一步只处理 1024 个 token，分到每张卡才 256 个，卡算不满，调度和通信的固定开销占比大。
   - 4k 到 8k：吞吐反而低了约 27%，平均 TTFT 长了约 42%，KV cache 还少了 4.7 GiB，三档里最差。具体为什么变慢，这组数据看不出来，需要分析 profiling 数据才能确认。
3. **在三档里，4 条并发请求基本都是排队一条接一条完成的。** 每档的 TTFT 都大致呈 1×、2×、3×、4× 的阶梯，例如 4k 是 13、26、39、52 秒。最快那条的 TTFT 约等于单条 32K 请求单独做完 prefill 的时间。也就是说，在 32K 的长请求下，单步 batch 预算决定的是单条请求的 prefill 速度，并发 4 条并不能缩短总时间。
4. **怎么取舍**：只看 32K 长序列的 prefill 性能，选 4k。如果更在意 KV cache 容量，也就是能同时保留更多上下文，可以选 1k，它的 KV cache 多 18%，性能只差约 13%～15%。不建议用 8k：显存用得更多，性能反而更差。

### 实验二：PCP4 和 TP4 对比（4k）

| 指标 | PCP4+EP4 · 4k | TP4+EP4 · 4k | 差异 |
|---|---|---|---|
| 单卡权重 | 26.64 GiB | **19.30 GiB** | TP 少 7.34 GiB（-27.6%） |
| peak activation | 5.06 GiB | 4.66 GiB | TP 少 0.40 GiB |
| 非 torch 显存 | 0.53 GiB | 0.96 GiB | TP 多 0.43 GiB |
| KV cache | 19.59 GiB（1,673,469 tokens） | **26.90 GiB（2,300,016 tokens）** | TP 多 37.3% |
| 131K 请求最大并发 | 12.76x | **17.53x** | TP 多 37.4% |
| Input Token Throughput | **2496.78 token/s** | 2269.74 token/s | PCP 高 10.0% |
| Avg TTFT | **32.84 s** | 36.13 s | PCP 短 9.1% |
| 最快 TTFT（≈ 单条 32K 请求的 prefill 时间） | **13.24 s** | 14.55 s | PCP 快 9.0% |
| 最慢 TTFT | **52.45 s** | 57.70 s | PCP 快 9.1% |
| 压测总耗时 | **52.5 s** | 57.7 s | PCP 快 9.1% |

**结论：PCP4 的长序列 prefill 更快，TP4 省显存、KV cache 容量更大。两者是在用显存换 prefill 速度。**

1. **显存：TP4 明显更省。** TP 把注意力和稠密层的权重按 4 份切开。PCP 是沿序列维切分计算，单卡的权重多出 7.34 GiB（26.64 对 19.30 GiB）。同样 0.85 的显存利用率下，这部分差距几乎全部转成了 KV cache：TP4 多出约 63 万 tokens 的 KV 容量，131K 请求的最大并发从 12.76 提高到 17.53。TP4 的非 torch 显存多了 0.43 GiB，可能是 TP 通信缓冲占用更多，影响不大。
2. **性能：PCP4 的 32K prefill 稳定快约 9%～10%。** 吞吐、平均 TTFT、最快和最慢 TTFT、压测总耗时，五项都差 9%～10%，差距很一致。最快那条请求的 TTFT 约等于单条 32K 请求单独做完 prefill 的时间，PCP4 是 13.2 秒，TP4 是 14.6 秒，说明单条长请求的 prefill 本身就是 PCP 更快。原因推测是 PCP 沿序列维切分，每张卡算的序列更短；TP 每层都要做 all-reduce。这一点没有 profiling 数据验证。
3. **两者的排队现象一样。** TTFT 都是 1×、2×、3×、4× 的阶梯，4 条请求都是基本依次完成，并行方式不改变这一点。
4. **适用场景：**
   - **选 PCP**：长 prompt、对首 token 延迟敏感的场景，例如长文档问答、RAG、长上下文 prefill，或者 PD 分离部署中的 prefill 节点。
   - **选 TP**：显存紧张、需要保留更多 KV cache 的场景，例如高并发、多轮对话的长会话，或者以 decode 为主的负载。TP4·4k 的 KV cache 也是四组里最大的。
   - 拿 TP4·4k 和实验一比：它的 prefill 性能介于 PCP4·4k 和 PCP4·1k 之间（吞吐 2270，比 1k 的 2161 高），KV cache 却比所有 PCP 档位都大。

### 总结

- **A2 四卡、32K 长序列 prefill：选 PCP4+EP4，`--max-num-batched-tokens 4096`。** 四组里吞吐最高（2497 token/s）、TTFT 最短（32.8 s）。
- batch 预算不是越大越好：8k 档的激活显存翻倍，性能反而最差。
- 如果更在意 KV cache 容量和并发，选 TP4+EP4·4k：性能只差约 10%，KV cache 多约 37%。

---

## 关键参数速查

| 参数 | 值 | 说明 |
|---|---|---|
| `ASCEND_RT_VISIBLE_DEVICES` | `0,1,2,3` | 4 卡独立容器不用改；同机共享时按分配改（如 `4,5,6,7`）。`run_all.sh` 里用 `DEVICES=` 覆盖 |
| `--port` | `19341` | 改端口时，`common/configs/*.py` 里的 `host_port` 也要改成同一个值。`run_all.sh` 里用 `PORT=` 覆盖，会自动同步配置 |
| `--prefill-context-parallel-size 4` 和 `--tensor-parallel-size 4` | | 实验二唯一的变量 |
| `--max-num-batched-tokens` | 1024 / 4096 / 8192 | 实验一唯一的变量 |
| `--load-format dummy` | | 用随机权重，不需要下载真实模型 |
| `--served-model-name` | `kimi-k31-l47-e32` | 要和压测配置里的 `model` 一致 |

## 可能遇到的问题

- **`ais_bench` 找不到**：确认 `./aisbench-client` 在仓库根目录，并且命令里带了 `PYTHONPATH=./common:./aisbench-client`
- **压测连接被拒**：服务还没就绪，或者端口和 `host_port` 不一致
- **下一组启动时 OOM 或 HCCL 报错**：上一组的进程还没完全退出。执行 `npu-smi info` 确认 4 张卡上都没有进程，再启动
- **压测端占用了 NPU 显存**：确认命令里带了 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`
- **离线加载失败**：启动脚本里已经设置了 `HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1`，模型路径用的是相对路径 `./K31-L47-E32-dummy`，必须在仓库根目录执行
