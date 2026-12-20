#!/usr/bin/env bash
# 任务二：依次跑完全部实验（启动 -> 等就绪 -> 预热 -> 32K 压测 -> 抓指标 -> 停服务）
# 用法（在容器内仓库根目录）：
#   bash run_all.sh                     # 跑全部 4 组：pcp4-1k pcp4-4k pcp4-8k tp4-4k
#   bash run_all.sh pcp4-4k tp4-4k      # 只跑指定组
# 可选环境变量：DEVICES=0,1,2,3  PORT=19341
set -u
cd "$(dirname "$0")"
DEVICES=${DEVICES:-0,1,2,3}
PORT=${PORT:-19341}

declare -A SERVE=(
  [pcp4-1k]=experiments/exp1-pcp-batch-tuning/serve-pcp4-1k.sh
  [pcp4-4k]=experiments/exp1-pcp-batch-tuning/serve-pcp4-4k.sh
  [pcp4-8k]=experiments/exp1-pcp-batch-tuning/serve-pcp4-8k.sh
  [tp4-4k]=experiments/exp2-pcp-vs-tp/serve-tp4.sh
)
RUNS=("$@"); [ ${#RUNS[@]} -eq 0 ] && RUNS=(pcp4-1k pcp4-4k pcp4-8k tp4-4k)

[ -d aisbench-client ] || { echo "缺少 ./aisbench-client，先把它放到仓库根目录"; exit 1; }

# 端口不是 19341 时同步修改压测配置
if [ "$PORT" != "19341" ]; then
  sed -i "s/host_port=[0-9]*/host_port=${PORT}/" common/configs/warmup_1k.py common/configs/prefill_32k.py
fi

stop_server() {
  pkill -f "vllm serve ./K31-L47-E32-dummy" || return 0
  for i in $(seq 1 60); do pgrep -f "vllm serve ./K31-L47-E32-dummy" >/dev/null || break; sleep 2; done
  pgrep -f "vllm serve ./K31-L47-E32-dummy" >/dev/null && pkill -9 -f "vllm serve ./K31-L47-E32-dummy"
  sleep 10   # 等 HBM 释放
}

mkdir -p logs results
SUMMARY=results/summary.txt
for name in "${RUNS[@]}"; do
  src=${SERVE[$name]:-}
  [ -n "$src" ] || { echo "未知实验名：$name"; continue; }
  echo "################ $name ($src) ################"
  stop_server

  # 生成替换了卡号和端口的启动脚本
  tmp=logs/serve-$name.sh
  sed -e "s/ASCEND_RT_VISIBLE_DEVICES=[0-9,]*/ASCEND_RT_VISIBLE_DEVICES=${DEVICES}/" \
      -e "s/--port [0-9]*/--port ${PORT}/" "$src" > "$tmp"
  log=logs/serve-$name.log
  nohup bash "$tmp" > "$log" 2>&1 &
  echo "启动中，日志：$log"

  ok=0
  for i in $(seq 1 240); do   # 最多 20 分钟
    if grep -q "Application startup complete" "$log"; then ok=1; break; fi
    pgrep -f "vllm serve ./K31-L47-E32-dummy" >/dev/null || break
    sleep 5
  done
  if [ $ok -ne 1 ]; then
    echo "!! $name 启动失败，最后 40 行日志："; tail -n 40 "$log"
    echo "== $name: 启动失败 ==" >> "$SUMMARY"; stop_server; continue
  fi
  echo "服务就绪"

  out=results/$name
  PYTHONPATH=./common:./aisbench-client TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    python3 -m ais_bench.benchmark.cli.main common/configs/warmup_1k.py \
    -m perf --num-prompts 4 --num-warmups 0 -w "$out/warmup" 2>&1 | tee "logs/bench-$name-warmup.log" | tail -n 5
  PYTHONPATH=./common:./aisbench-client TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    python3 -m ais_bench.benchmark.cli.main common/configs/prefill_32k.py \
    -m perf --num-prompts 4 --num-warmups 0 -w "$out/32k" 2>&1 | tee "logs/bench-$name-32k.log"

  {
    echo "== $name =="
    grep -iE "Model loading|peak activation|Available KV cache|KV cache size|Maximum concurrency" "$log" | sed 's/^/  [serve] /'
    grep -iE "Input Token Throughput|TTFT" "logs/bench-$name-32k.log" | sed 's/^/  [bench] /'
  } >> "$SUMMARY"
  stop_server
done

echo; echo "########## 汇总（$SUMMARY）##########"; cat "$SUMMARY"
