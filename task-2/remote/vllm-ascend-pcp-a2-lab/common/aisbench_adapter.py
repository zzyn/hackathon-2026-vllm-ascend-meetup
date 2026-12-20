"""Exact token-ID synthetic prompt adapter for AISBench."""

from datasets import Dataset
import numpy as np

from ais_bench.benchmark.datasets.base import BaseDataset
from ais_bench.benchmark.models import VLLMCustomAPI


class FixedRequests(BaseDataset):
    @staticmethod
    def load(length, count, salt, **kwargs):
        return Dataset.from_list([
            {"question": f"{length}:{salt + index}", "answer": ""}
            for index in range(count)
        ])


class ExactTokenAPI(VLLMCustomAPI):
    async def get_request_body(self, input_data, max_out_len, output, **kwargs):
        body = await super().get_request_body(input_data, max_out_len, output, **kwargs)
        length, seed = map(int, input_data.strip().split(":"))
        body["prompt"] = np.random.default_rng(seed).integers(1000, 150000, length).tolist()
        return body
