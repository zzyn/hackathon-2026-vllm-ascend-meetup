# Long-context inference on Ascend NPUs

My work from the **vLLM-Ascend Meetup, Shanghai (2026-12-20)**: two hands-on tasks on Huawei Ascend 910B2 NPUs. I was the first to finish.

| Task | Hardware | Result |
|---|---|---|
| 1. Serve Qwen3.8-27B (W8A8) from the vLLM Recipes A2 preset | 2 × 910B2 | Serving in about 5 minutes; 1.06M tokens of KV cache; 2.81 tokens per decode step with MTP |
| 2. Prefill Context Parallelism (PCP) vs tensor parallelism (TP) on 32K prompts | 4 × 910B2 | PCP4 with a 4k batch budget prefills 10% faster; TP4 keeps 37% more KV cache |

## Task 1: Qwen3.8-27B on 2 NPUs

![Task 1 summary](docs/img/vllm-ascend-deploy.webp)

- **Setup.** The Recipes A2 Python preset (TP2, MTP speculative decoding with 3 draft tokens, full-decode graph mode), with two changes: local weights and `--host 127.0.0.1`. W8A8 was picked up from `quant_model_description.json` without `--quantization ascend`.
- **Why `max_tokens` has to go up.** The meetup guide says to raise the Recipe's sample `max_tokens` from 32 to 512. The reason shows in the response: the model's reasoning alone took 217 tokens, so at 32 the answer would come back empty with `finish_reason: length`. At 512 it finished normally (318 tokens, `finish_reason: stop`).
- **Memory adds up.** Each card holds 14.56 GiB of weights; the two together match the 29 GB checkpoint on disk. Card 0 has 2 GiB more peak activation than card 1 (3.46 vs 1.42 GiB), so it gets 2 GiB less KV cache. Total KV cache: 1,063,896 tokens, or 4.06 full 262K-token requests.
- **MTP.** 60.2% of drafted tokens accepted, 2.81 tokens per decode step on average.
- **Worth reporting.** A Triton kernel for Qwen3.8's linear-attention layers is unavailable and falls back to PyTorch, which the log says stalls graph capture at decode (see the end of this page).

Scripts: [`task-1/zzyn/serve.sh`](task-1/zzyn/serve.sh), [`verify.sh`](task-1/zzyn/verify.sh), and [`rerun.sh`](task-1/zzyn/rerun.sh), which stops, checks, starts, waits and verifies in one go. Full write-up (Chinese): [`task-1/results.md`](task-1/results.md).

## Task 2: PCP vs TP on 4 NPUs

![PCP vs TP](docs/img/vllm-ascend-pcp.webp)

Model: Kimi K3.1 MoE trimmed to 47 layers and 32 experts, W4A8, random weights (`--load-format dummy`), EP4, int8 KV cache, `--gpu-memory-utilization 0.85`. Load: 1K × 4 warm-up, then 4 concurrent 32K prompts with 1 output token each, so only prefill is measured.

| Config | Weights / card | Peak activation | KV cache | Throughput | Avg TTFT |
|---|---|---|---|---|---|
| PCP4 · 1k | 26.62 GiB | 1.57 GiB | 23.11 GiB | 2,161 token/s | 38.0 s |
| **PCP4 · 4k** | 26.64 GiB | 5.06 GiB | 19.59 GiB | **2,497 token/s** | **32.8 s** |
| PCP4 · 8k | 26.67 GiB | 9.72 GiB | 14.90 GiB | 1,814 token/s | 46.7 s |
| TP4 · 4k | **19.30 GiB** | 4.66 GiB | **26.90 GiB** | 2,270 token/s | 36.1 s |

**Findings**

1. **The batch budget has a sweet spot at 4k.** From 1k to 4k, throughput rises 15.5%: at 1k each card only gets 256 tokens per step, so fixed scheduling and communication costs dominate. From 4k to 8k it drops 27%, and the extra activation memory comes straight out of the KV cache.
2. **PCP is faster, TP holds more.** PCP4 is 9–10% ahead on every latency and throughput metric. TP4 splits the attention and dense weights four ways, saving 7.3 GiB per card, which becomes 37% more KV cache.
3. **Concurrent long prompts are prefilled one at a time.** First tokens arrive at about 13, 26, 39 and 52 s, the same staircase in all four configs. With 32K prompts, the parallel layout sets how fast one prompt is prefilled; sending four at once doesn't shorten the total.

![TTFT staircase](docs/img/vllm-ascend-ttft.webp)

**When to pick which:** PCP for long prompts where time to first token matters (long-document QA, RAG, the prefill pool in a disaggregated setup). TP when memory is tight or decode dominates (many concurrent long sessions).

**Limits.** One run per config; random weights, so performance only, not accuracy; prefill only, at a single length and concurrency. The reasons behind the 8k slowdown and the PCP advantage are inferred, not confirmed with profiling.

**How it was run.** [`task-2/run_all.sh`](task-2/run_all.sh) runs every config unattended: start the server, wait until ready, warm up, run the 32K load, collect the metrics, stop. Pass config names to run a subset. [`task-2/compare.py`](task-2/compare.py) diffs two runs' summaries. Raw logs and per-request timings are in [`task-2/remote/`](task-2/remote/). Full write-up (Chinese): [`task-2/conclusion.md`](task-2/conclusion.md).

## Environment

vllm 0.34.0 · vllm-ascend 0.34.0rc1 · CANN 9.3.0 · Atlas 800I A2 (910B2, 64 GiB HBM each). Task 2 uses the lab repo [pisceskkk/vllm-ascend-pcp-a2-lab](https://github.com/pisceskkk/vllm-ascend-pcp-a2-lab) at `dac1678`.
