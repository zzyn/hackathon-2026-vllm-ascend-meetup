# vLLM-Ascend PCP 在 A2 四卡上的实测结论

> 任务二：Prefill Context Parallelism（PCP）batch 调优，以及 PCP 和 TP 的对比
> 实测日期：2026-12-20 · 参考脚本：https://github.com/pisceskkk/vllm-ascend-pcp-a2-lab （commit `dac1678`）

## 一句话结论

- **A2 四卡上的 32K 长序列 prefill，选 PCP4+EP4，`--max-num-batched-tokens 4096`。** 四组配置里它的吞吐最高（2497 token/s），平均 TTFT 最短（32.8 s）。
- **batch 预算不是越大越好。** 8k 档的激活显存约是 4k 的 2 倍，吞吐却比 4k 低 27%。
- **PCP 和 TP 各有所长。** PCP4 的 prefill 比 TP4 快约 10%。TP4 单卡权重少 7.3 GiB，KV cache 多约 37%。

## 测试条件

| 项目 | 配置 |
|---|---|
| 硬件 | 4 × Ascend 910B2（Atlas 800I A2，每张 64 GiB HBM） |
| 软件 | vllm 0.34.0 · vllm-ascend 0.34.0rc1 · CANN 9.3.0 |
| 模型 | K31-L47-E32-dummy（裁剪后的 Kimi K3.1 MoE，47 层、32 专家，W4A8，用随机权重 `--load-format dummy`） |
| 公共参数 | EP4 · KV cache int8 · `--gpu-memory-utilization 0.85`（每张卡 51.81 GiB）· `--max-model-len 131200` · `--enforce-eager` |
| 负载 | 先用 1K × 4 预热，再做 32K × 4 并发压测，每条输出 1 token（只测 prefill） |
| 结果有效性 | 四组压测都是 4/4 成功、0 失败；每组只跑了一次 |

## 全部结果

| 配置 | 单卡权重 | peak activation | KV cache | KV tokens（131K 请求最大并发） | 吞吐 | Avg TTFT | TTFT 最快 / 最慢 |
|---|---|---|---|---|---|---|---|
| PCP4 · 1k | 26.62 GiB | 1.57 GiB | 23.11 GiB | 1,973,355（15.04x） | 2161 token/s | 38.0 s | 15.2 / 60.6 s |
| **PCP4 · 4k** | 26.64 GiB | 5.06 GiB | 19.59 GiB | 1,673,469（12.76x） | **2497 token/s** | **32.8 s** | 13.2 / 52.4 s |
| PCP4 · 8k | 26.67 GiB | 9.72 GiB | 14.90 GiB | 1,271,836（9.69x） | 1814 token/s | 46.7 s | 17.9 / 72.2 s |
| TP4 · 4k | **19.30 GiB** | 4.66 GiB | **26.90 GiB** | **2,300,016（17.53x）** | 2270 token/s | 36.1 s | 14.6 / 57.7 s |

每张卡的显存满足：权重 + peak activation + 非 torch 显存 + KV cache ≈ 51.81 GiB。非 torch 显存在 PCP 下约 0.53 GiB，在 TP 下约 0.96 GiB。

## 实验一：PCP4 的 batch 预算调优

**结论：选 4k。吞吐和 TTFT 随 batch 预算变化不是单调的，先变好再变差，4k 是拐点。**

1. **激活显存多占的部分，全部从 KV cache 里扣。** 单卡权重和 batch 预算无关，三档都在 26.6 GiB 左右。batch 预算从 1k 加到 8k（8 倍），peak activation 从 1.57 GiB 涨到 9.72 GiB（约 6.2 倍），KV cache 从 23.11 GiB 降到 14.90 GiB（少约 36%）。
2. **从 1k 到 4k，性能提高。** 吞吐高约 15.5%，平均 TTFT 短约 13.5%。1k 档每一步只处理 1024 个 token，分到每张卡才 256 个，卡算不满，调度和通信的固定开销占比大。
3. **从 4k 到 8k，性能变差。** 吞吐低约 27%，平均 TTFT 长约 42%，KV cache 还少了 4.7 GiB。具体为什么变慢，这组数据看不出来，需要分析 profiling 数据才能确认。
4. **怎么选：**
   - 只看 32K prefill 性能：选 4k。
   - 更在意 KV cache 容量：选 1k。它的 KV cache 比 4k 多 18%，吞吐低约 13%，TTFT 长约 16%。
   - 不建议选 8k：显存用得最多，性能反而最差。

## 实验二：PCP4 和 TP4 对比（batch 预算都是 4k）

| 指标 | PCP4+EP4 | TP4+EP4 | 差异 |
|---|---|---|---|
| 单卡权重 | 26.64 GiB | **19.30 GiB** | TP 少 7.34 GiB（-27.6%） |
| KV cache | 19.59 GiB | **26.90 GiB** | TP 多 37.3% |
| 131K 请求最大并发 | 12.76x | **17.53x** | TP 多 37.4% |
| 吞吐 | **2497 token/s** | 2270 token/s | PCP 高 10.0% |
| Avg TTFT | **32.8 s** | 36.1 s | PCP 短 9.1% |
| 单条 32K 请求的 prefill 时间（最快 TTFT） | **13.2 s** | 14.6 s | PCP 快 9.0% |

**结论：PCP 的长序列 prefill 更快，TP 更省显存、KV cache 容量更大。选哪个，取决于更看重 prefill 速度还是 KV 容量。**

1. **显存：TP4 明显更省。** TP 把注意力和稠密层的权重按 4 份切开，单卡权重比 PCP 少 7.34 GiB。在同样的显存利用率下，这部分差距几乎全部转成了 KV cache：多出约 63 万 tokens，131K 请求的最大并发从 12.76 提高到 17.53。
2. **性能：PCP4 稳定快约 9%～10%。** 吞吐、平均 TTFT、最快和最慢 TTFT、压测总耗时，五项的差距都在 9%～10% 之间，很一致。最快那条请求的 TTFT 约等于单条 32K 请求单独做完 prefill 的时间，说明单条长请求本身就是 PCP 更快。推测原因是 PCP 沿序列维切分，每张卡处理的序列更短，而 TP 每层都要做 all-reduce；这一点没有 profiling 数据验证。
3. **适用场景：**
   - **PCP**：长 prompt、对首 token 延迟敏感的场景，例如长文档问答、RAG、长上下文 prefill，或者 PD 分离部署中的 prefill 节点。
   - **TP**：显存紧张、需要更多 KV cache 的场景，例如高并发、多轮对话的长会话，或者以 decode 为主的负载。

## 共同现象：4 条并发请求基本是排队完成的

四组配置的 TTFT 都是 1×、2×、3×、4× 的阶梯。例如 PCP4·4k 的 4 条请求分别在约 13、26、39、52 秒拿到首 token。在 32K 长请求下，batch 预算和并行方式决定的是单条请求 prefill 的快慢，并发 4 条并不会缩短总耗时。

## 局限

- 每组只跑了一次，没有统计波动范围。PCP4 和 TP4 之间约 10% 的差距、三档 batch 之间的差距都比较大，结论方向比较可靠；但个位数百分比的差异，需要多跑几轮才能确认。
- 用的是随机权重，只能反映性能，不能反映模型精度。
- 负载只测了 32K × 4、每条输出 1 token 这一种 prefill 场景。decode 性能、其他序列长度和并发数都没有测。
- 关于性能差异的原因（8k 为什么变慢、PCP 为什么比 TP 快），都是推测，没有 profiling 数据支撑。
