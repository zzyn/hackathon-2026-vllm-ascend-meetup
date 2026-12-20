#!/usr/bin/env bash
# 任务二：一键重跑
#   停掉正在跑的 run_all.sh / ais_bench / vllm serve -> 归档旧的 logs、results -> 后台重新跑 run_all.sh
# 用法（在容器内仓库根目录）：
#   bash rerun.sh                    # 重跑全部 4 组
#   bash rerun.sh pcp4-1k            # 只重跑指定组（参数原样传给 run_all.sh）
#   DEVICES=0,1,2,3 PORT=19341 bash rerun.sh
set -u
cd "$(dirname "$0")"
[ -f run_all.sh ] || { echo "缺少 run_all.sh"; exit 1; }

echo "== 1. 停掉旧任务 =="
pkill -f "bash run_all.sh" && echo "已停止 run_all.sh" || echo "没有运行中的 run_all.sh"
pkill -f "ais_bench.benchmark" && echo "已停止 ais_bench" || true
pkill -f "vllm serve" && echo "已发送 vllm serve 停止信号" || echo "没有运行中的 vllm serve"
for i in $(seq 1 60); do pgrep -f "vllm serve" >/dev/null || break; sleep 2; done
if pgrep -f "vllm serve" >/dev/null; then
  echo "vllm 进程仍在，强制结束"; pkill -9 -f "vllm serve"
fi
sleep 10   # 等 HBM 释放
npu-smi info | grep -E "No running|^\| [0-9]+ +[0-9]+ +\|" || true

echo "== 2. 归档旧结果 =="
ts=$(date +%Y%m%d-%H%M%S)
if [ -e logs ] || [ -e results ] || [ -e run_all.out ]; then
  mkdir -p "archive/$ts"
  for d in logs results run_all.out; do [ -e "$d" ] && mv "$d" "archive/$ts/"; done
  echo "旧结果已移到 archive/$ts/"
else
  echo "没有旧结果"
fi

echo "== 3. 后台重新运行 =="
nohup bash run_all.sh "$@" > run_all.out 2>&1 &
echo "run_all.sh pid: $!，参数：${*:-全部 4 组}"
echo "看进度：tail -f run_all.out"
sleep 3
tail -n 5 run_all.out
