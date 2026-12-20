from mmengine.config import read_base
from aisbench_adapter import ExactTokenAPI, FixedRequests

with read_base():
    from ais_bench.benchmark.configs.datasets.synthetic.synthetic_gen_tokenid import synthetic_datasets
    from ais_bench.benchmark.configs.models.vllm_api.vllm_api_general_stream import models
    from ais_bench.benchmark.configs.summarizers.perf.default_perf import summarizer

datasets = synthetic_datasets
datasets[0].pop("config", None)
datasets[0].update(type=FixedRequests, length=32768, count=4, salt=32768001512)
models[0].update(
    type=ExactTokenAPI,
    path="./K31-L47-E32-dummy",
    model="kimi-k31-l47-e32",
    host_ip="127.0.0.1",
    host_port=19341,  # 若服务端使用其他端口（如 19342），同步修改此处
    request_rate=0,
    batch_size=4,
    retry=1,
    trust_remote_code=True,
    max_out_len=1,
    generation_kwargs=dict(temperature=0, ignore_eos=True, add_special_tokens=False),
)
