#!/usr/bin/env bash
# 在仓库根目录直接复制下方命令执行；若服务端端口非 19341，同步修改对应配置中的 host_port

# 1. 1K×4 并发预热（每个新服务执行一次）
PYTHONPATH=./common:./aisbench-client TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  python3 -m ais_bench.benchmark.cli.main common/configs/warmup_1k.py \
  -m perf --num-prompts 4 --num-warmups 0 -w results/exp1-pcp-batch-tuning/warmup

# 2. 32K×4 并发压测
PYTHONPATH=./common:./aisbench-client TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  python3 -m ais_bench.benchmark.cli.main common/configs/prefill_32k.py \
  -m perf --num-prompts 4 --num-warmups 0 -w results/exp1-pcp-batch-tuning/32k
