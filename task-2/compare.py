#!/usr/bin/env python3
"""对比两轮 run_all.sh 的 results/summary.txt。
用法：python3 compare.py remote/results/summary.txt remote-run2/results/summary.txt
"""
import re
import sys


def parse(path):
    data, cur = {}, None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"== (\S+?)(: .*)? ==", line)
        if m:
            cur = m.group(1)
            data[cur] = {"failed": bool(m.group(2))}
            continue
        if cur is None:
            continue
        d = data[cur]
        if (m := re.search(r"Model loading took ([\d.]+) GiB", line)) and "weights" not in d:
            d["weights"] = float(m.group(1))
        if (m := re.search(r"([\d.]+) GiB for peak activation", line)) and "peak" not in d:
            d["peak"] = float(m.group(1))
        if (m := re.search(r"Available KV cache memory: ([\d.]+) GiB", line)) and "kv_gib" not in d:
            d["kv_gib"] = float(m.group(1))
        if m := re.search(r"NPU KV cache size: ([\d,]+) tokens.*?([\d.]+)x", line):
            d["kv_tokens"] = int(m.group(1).replace(",", ""))
            d["conc"] = float(m.group(2))
        if "TTFT" in line:
            nums = [float(x) for x in re.findall(r"([\d.]+) ms", line)]
            if len(nums) >= 4:
                d["ttft_avg"], d["ttft_min"], d["ttft_max"], d["ttft_med"] = nums[:4]
        if m := re.search(r"Input Token Throughput\s*│\s*total\s*│\s*([\d.]+)", line):
            d["tput"] = float(m.group(1))
    return data


FIELDS = [
    ("weights", "单卡权重 GiB", 2),
    ("peak", "peak activation GiB", 2),
    ("kv_gib", "KV cache GiB", 2),
    ("kv_tokens", "KV tokens", 0),
    ("conc", "131K 并发", 2),
    ("tput", "吞吐 token/s", 1),
    ("ttft_avg", "Avg TTFT ms", 1),
    ("ttft_min", "Min TTFT ms", 1),
    ("ttft_max", "Max TTFT ms", 1),
]


def main(a, b):
    r1, r2 = parse(a), parse(b)
    for name in [n for n in r1 if n in r2] + [n for n in r2 if n not in r1]:
        x, y = r1.get(name, {}), r2.get(name, {})
        print(f"\n### {name}")
        if x.get("failed") or y.get("failed") or not x or not y:
            print(f"- 第一轮：{'失败/缺失' if x.get('failed') or not x else '正常'}；第二轮：{'失败/缺失' if y.get('failed') or not y else '正常'}")
        print("| 指标 | 第一轮 | 第二轮 | 差异 |")
        print("|---|---|---|---|")
        for key, label, nd in FIELDS:
            v1, v2 = x.get(key), y.get(key)
            f = (lambda v: "-" if v is None else (f"{v:,.0f}" if nd == 0 else f"{v:.{nd}f}"))
            diff = "-"
            if v1 is not None and v2 is not None and v1:
                diff = f"{(v2 - v1) / v1 * 100:+.1f}%"
            print(f"| {label} | {f(v1)} | {f(v2)} | {diff} |")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
