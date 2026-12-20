#!/usr/bin/env bash
# 任务一：在双卡 910B 容器中启动 Qwen3.8-27B (W8A8)
# 来源：vLLM Recipes（A2 / W8A8 (ASCEND) / Tensor Parallel / A2 Python frontend）
# 相对 Recipes 原命令的修改：
#   1. 模型 ID Eco-Tech/Qwen3.8-27B-w8a8 -> 本地路径 /model/Qwen3.8-27B-w8a8
#   2. --host 0.0.0.0 -> 127.0.0.1
# 端口被占用时修改 PORT，并同步修改 curl 的端口

PORT=${PORT:-8000}

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=512
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_MODELSCOPE=True

vllm serve /model/Qwen3.8-27B-w8a8 \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --data-parallel-size 1 \
  --served-model-name qwen3.8 \
  --max-num-seqs 32 \
  --max-model-len 262144 \
  --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --mm-processor-cache-gb 0 \
  --mm-processor-cache-type shm \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_cpu_binding":true}' \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.9 \
  --tensor-parallel-size 2 \
  --reasoning-parser qwen3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --mm-encoder-tp-mode data
