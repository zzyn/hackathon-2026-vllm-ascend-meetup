#!/usr/bin/env bash
# 任务一：完整重跑（停旧服务 -> 环境检查 -> 启动 -> 等待就绪 -> 验证）
# 在容器里执行：cd ~/zzyn && bash rerun.sh
set -u
cd "$(dirname "$0")"
PORT=${PORT:-8000}
export PORT

echo "== 1. 停掉旧服务 =="
pkill -f "vllm serve" && echo "已发送停止信号" || echo "没有运行中的 vllm serve"
for i in $(seq 1 30); do
  pgrep -f "vllm serve" >/dev/null || break
  sleep 2
done
pgrep -f "vllm serve" >/dev/null && { echo "旧进程仍在，强制结束"; pkill -9 -f "vllm serve"; sleep 5; }

echo "== 2. 环境检查 =="
python3 -V
vllm --version 2>/dev/null | tail -n 1
df -h /dev/shm | tail -n 1
npu-smi info | grep -E "910B|No running"
ls /model/Qwen3.8-27B-w8a8/config.json

echo "== 3. 启动服务（日志 serve.log）=="
nohup bash ./serve.sh > serve.log 2>&1 &
echo "serve pid: $!"

echo "== 4. 等待 /health 返回 200（最多 15 分钟）=="
for i in $(seq 1 180); do
  code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:${PORT}/health")
  [ "$code" = "200" ] && { echo "服务就绪（约 $((i*5)) 秒）"; break; }
  if ! pgrep -f "vllm serve" >/dev/null; then
    echo "服务进程已退出，最后 40 行日志："; tail -n 40 serve.log; exit 1
  fi
  sleep 5
done
[ "$code" = "200" ] || { echo "超时未就绪，最后 40 行日志："; tail -n 40 serve.log; exit 1; }

echo "== 5. 验证接口 =="
bash ./verify.sh
