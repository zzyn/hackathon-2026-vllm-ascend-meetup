#!/usr/bin/env bash
# 任务一：验证对话接口（在另一个终端执行）
PORT=${PORT:-8000}

echo "== /health =="
curl -i "http://127.0.0.1:${PORT}/health"
echo

echo "== chat (max_tokens=512) =="
curl -s "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8",
    "messages": [{"role": "user", "content": "用三句话介绍一下 vLLM-Ascend。"}],
    "max_tokens": 512
  }'
echo
