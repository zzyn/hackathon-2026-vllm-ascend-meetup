#!/usr/bin/env bash
# 在仓库根目录直接复制下方命令执行；按本组分配替换 ASCEND_RT_VISIBLE_DEVICES 与 --port
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
VLLM_SSM_CONV_STATE_LAYOUT=SD \
HCCL_OP_EXPANSION_MODE=AIV \
HCCL_BUFFSIZE=128 \
OMP_NUM_THREADS=1 \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
vllm serve ./K31-L47-E32-dummy \
  --host 127.0.0.1 \
  --port 19341 \
  --served-model-name kimi-k31-l47-e32 \
  --prefill-context-parallel-size 4 \
  --enable-expert-parallel \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 32 \
  --max-model-len 131200 \
  --load-format dummy \
  --quantization ascend \
  --trust-remote-code \
  --tokenizer-mode kimi_k3 \
  --language-model-only \
  --gpu-memory-utilization 0.85 \
  --block-size 768 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --enforce-eager \
  --additional-config '{"enable_cpu_binding":false}'
