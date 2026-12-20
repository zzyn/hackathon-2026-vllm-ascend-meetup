# 任务一执行计划：基于 Recipes 在昇腾 A2 双卡容器部署 Qwen3.8-27B (W8A8)

来源：`Meetup上海站-任务1指南.pdf`

## 进度

- [x] 第 0 步：准备
- [x] 第 1 步：检查容器环境（Python 3.12.13 / 2× 910B2（NPU 2、4）/ vLLM 0.34.0+empty / shm 48G）
- [x] 第 2 步：在 Recipes 页面选配置（改好的命令见 `serve.sh`，验证脚本见 `verify.sh`）
- [x] 第 3 步：改命令并启动服务（12-20 01:47 Application startup complete，日志 `~/serve.log`）
- [x] 第 4 步：验证接口（/health 200；对话 finish_reason=stop，completion 318 tokens，其中 reasoning 217）
- [ ] 第 5 步：收尾

---

## 第 0 步：准备

- 连接 Wi-Fi「48F会议室」，密码 `88888888`
- 扫 PDF 第 2 页右下角的二维码，打开「模型配置页」（vLLM Recipes 官网）
- 用 SSH 登录个人容器（每位开发者分到两张 NPU）

## 第 1 步：检查容器环境

| # | 检查项 | 命令 | 应该看到 |
|---|---|---|---|
| 1 | Python | `python3 -V` | 3.12.13 |
| 2 | 计算卡 | `npu-smi info` | **只有两张 NPU**（最关键） |
| 3 | vLLM | `vllm --version` | 0.34.0+empty |
| 4 | 共享内存 | `df -h /dev/shm` | 48 GiB |

```bash
python3 -V
npu-smi info
vllm --version
df -h /dev/shm
```

## 第 2 步：在 Recipes 页面选配置
https://recipes.vllm.ai/Qwen/Qwen3.8-27B?hardware=ascend_910b&frontend=python
1. 硬件（Hardware）：**A2**
2. 权重（Variant）：**W8A8 (ASCEND)**，约 39 GB
3. 策略（Strategy）：**Tensor Parallel**
4. 预设（Preset）：**A2 Python frontend**
5. 点「Copy page」右边的箭头，选 **View as Markdown**
6. 复制 `## Serve` 下面的**第一段** Bash 代码：从第一行 `export` 复制到代码块结尾

## 第 3 步：改命令并启动服务

- **不要执行** Install 和 Docker equivalent 两部分（环境已经预装好）
- 四行 `export` 原样保留：

  ```bash
  export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
  export HCCL_BUFFSIZE=512
  export HCCL_OP_EXPANSION_MODE=AIV
  export VLLM_USE_MODELSCOPE=True
  ```

- 在 `vllm serve` 命令里改这几处：

  | 项 | 原值 | 改为 |
  |---|---|---|
  | 模型 | `Eco-Tech/Qwen3.8-27B-w8a8` | `/model/Qwen3.8-27B-w8a8` |
  | 地址 | `--host 0.0.0.0` | `--host 127.0.0.1` |
  | 端口 | `--port 8000` | 一般不改。8000 被占用时换一个端口，cURL 里的端口也要跟着改 |

- 下面这些**必须保留**：
  - `--tensor-parallel-size 2`
  - `--served-model-name qwen3.8`（客户端也用这个名字）
  - 其余参数照 Recipes 原样保留
  - 卡号不用改（容器只能看到分配给你的两张卡）
- 执行命令，等日志显示服务启动完成

## 第 4 步：验证接口（另开一个终端）

1. 检查健康状态：

   ```bash
   curl -i http://127.0.0.1:8000/health
   ```

   返回 **HTTP 200** 才往下做。

2. 复制 Recipes 页面上的 cURL 请求，把 **`max_tokens` 从 32 改成 512**，`model` 用 `qwen3.8`，然后发一个问题，看回复是否正常。

## 第 5 步：收尾

- 完成后**举手示意现场老师**确认
- 任务一、任务二和问卷调查都完成后，去签到处领实操礼品和餐券

## 可能遇到的问题

- **端口冲突**：换端口时，serve 命令和 cURL 两处要一起改
- **看到超过两张卡**：先找现场老师确认，不要自己改卡号
- **cURL 报错说模型不存在**：请求里的 `model` 必须是 `qwen3.8`，和 `--served-model-name` 一致
- **PDF 截图里的 serve 命令只显示到 `--port 8000 \`**：后面的参数以 Recipes 页面为准，完整复制，不要删

## 来自 config.md（Recipes 的 Markdown 页面）的补充

- 启动前先确认本地权重目录里有 `config.json`：`ls /model/Qwen3.8-27B-w8a8`
- 启动时报上下文太长或 KV cache 不够：改用 A2 官方的短窗口预设，把 `--max-model-len 262144` 改成 `133120`
- 加载权重时报量化相关错误：加上 `--quantization ascend`（Variant 说明里写了需要这个参数，但 Serve 命令里没有）
- transformers 需要 >= 5.8.0。容器是预装好的，只需检查版本，不要装：`python3 -c "import transformers; print(transformers.__version__)"`
- 回复里 `finish_reason` 是 `length`、`content` 为空：把 `max_tokens` 调到 512（我们已经改了）
- 思考过程在返回结果的 `reasoning` 字段（实测是 `reasoning`，不是文档写的 `reasoning_content`），最终回答在 `content` 字段
- 只有容器能看到的 NPU 多于分配给你的两张时，才需要设置 `ASCEND_RT_VISIBLE_DEVICES`（第 1 步已确认只有两张，不用设）
- 客户端的 `model` 字段用 `qwen3.8`，不要用文档示例里的 `Qwen/Qwen3.8-27B`
