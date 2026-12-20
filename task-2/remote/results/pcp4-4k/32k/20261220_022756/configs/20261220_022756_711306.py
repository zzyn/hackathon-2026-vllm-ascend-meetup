cli_args=dict(
    {'agent': None,
    'agent_api_key': None,
    'agent_dataset_path': None,
    'agent_deps': None,
    'agent_env': None,
    'agent_import_path': None,
    'agent_kwarg': None,
    'agentx_bin': None,
    'agentx_dataset_path': None,
    'agentx_dataset_variant': None,
    'agentx_duration': None,
    'agentx_env': [
        ],
    'agentx_extra_arg': None,
    'agentx_python': None,
    'agentx_run_mode': None,
    'agentx_trace_limit': None,
    'api_base': None,
    'api_key': None,
    'batch_size': None,
    'cfg_time_str': '20261220_022756',
    'config': 'common/configs/prefill_32k.py',
    'config_dir': 'configs',
    'cooldown': None,
    'custom_dataset_data_type': None,
    'custom_dataset_infer_method': None,
    'custom_dataset_meta_path': None,
    'custom_dataset_path': None,
    'dataset': None,
    'dataset_abbr': None,
    'datasets': None,
    'debug': False,
    'delete/__no_delete': None,
    'dir_time_str': '20261220_022756',
    'disable_verification': None,
    'dry_run': False,
    'dump_eval_details': False,
    'dump_extract_rate': False,
    'endpoint': None,
    'env_file': None,
    'environment': None,
    'exclude_task_name': None,
    'extra_docker_compose': None,
    'force_build/__no_force_build': None,
    'generation_kwargs': None,
    'host_ip': None,
    'host_network': None,
    'host_port': None,
    'include_task_name': None,
    'max_num_workers': 1,
    'max_out_len': None,
    'max_retries': None,
    'max_workers_per_gpu': 1,
    'merge_ds': False,
    'mode': 'perf',
    'model': None,
    'model_abbr': None,
    'model_name': None,
    'models': None,
    'monitor_port': 0,
    'n_attempts': None,
    'n_concurrent': None,
    'n_tasks': None,
    'num_prompts': 4,
    'num_warmups': 0,
    'path': None,
    'pressure': False,
    'pressure_time': 15,
    'purge_exception_cases': False,
    'quiet': None,
    'request_count': None,
    'request_rate': None,
    'response_anomaly': False,
    'response_anomaly_payload_retention': None,
    'retry': None,
    'reuse': None,
    'search': False,
    'spec_decode': False,
    'stream': None,
    'string_config_input': None,
    'string_config_output': None,
    'summarizer': None,
    'timeout_multiplier': None,
    'tokenid_config_prefix_len': None,
    'tokenid_config_request_size': None,
    'trust_remote_code': None,
    'url': None,
    'use_timestamp': None,
    'work_dir': 'results/pcp4-4k/32k',
    'yes': None})
datasets=[
    dict(abbr='synthetic',
        count=4,
        eval_cfg=dict(
            evaluator=dict(
                type='ais_bench.benchmark.datasets.math.MATHEvaluator',
                version='v2'),
            pred_postprocessor=dict(
                type='ais_bench.benchmark.datasets.math.math_postprocess_v2')),
        infer_cfg=dict(
            inferencer=dict(
                type='ais_bench.benchmark.openicl.icl_inferencer.icl_gen_inferencer.GenInferencer'),
            prompt_template=dict(
                template='{question}',
                type='ais_bench.benchmark.openicl.icl_prompt_template.icl_prompt_template.PromptTemplate'),
            retriever=dict(
                prompt_template=dict(
                    template='{question}',
                    type='ais_bench.benchmark.openicl.icl_prompt_template.icl_prompt_template.PromptTemplate'),
                type='ais_bench.benchmark.openicl.icl_retriever.icl_zero_retriever.ZeroRetriever')),
        length=32768,
        reader_cfg=dict(
            input_columns=[
                'question',
                ],
            output_column='answer',
            test_range='[:4]'),
        salt=32768001512,
        type='aisbench_adapter.FixedRequests'),
    ]
infer=dict(
    partitioner=dict(
        out_dir='results/pcp4-4k/32k/20261220_022756/predictions/',
        type='ais_bench.benchmark.partitioners.naive.NaivePartitioner'),
    runner=dict(
        debug=False,
        max_num_workers=1,
        max_workers_per_gpu=1,
        task=dict(
            type='ais_bench.benchmark.tasks.openicl_api_infer.OpenICLApiInferTask'),
        type='ais_bench.benchmark.runners.local.LocalRunner'))
models=[
    dict(abbr='vllm-api-general-stream',
        api_key='',
        attr='service',
        batch_size=4,
        generation_kwargs=dict(
            add_special_tokens=False,
            ignore_eos=True,
            temperature=0),
        host_ip='127.0.0.1',
        host_port=19341,
        max_out_len=1,
        model='kimi-k31-l47-e32',
        path='./K31-L47-E32-dummy',
        request_rate=0,
        retry=1,
        stream=True,
        trust_remote_code=True,
        type='aisbench_adapter.ExactTokenAPI',
        url='',
        use_timestamp=False),
    ]
response_anomaly=dict(
    enabled=False,
    msprobe_config_path=None,
    payload_retention='anomalies',
    payload_storage=dict(
        compression='zstd',
        compression_level=3,
        format='jsonl',
        rows_per_shard=2000))
summarizer=dict(
    calculator=dict(
        stats_list=[
            'Average',
            'Min',
            'Max',
            'Median',
            'P75',
            'P90',
            'P99',
            ],
        type='ais_bench.benchmark.calculators.default_perf_metric_calculator.DefaultPerfMetricCalculator'),
    type='ais_bench.benchmark.summarizers.default_perf.DefaultPerfSummarizer')
synthetic_datasets=[
    dict(abbr='synthetic',
        count=4,
        eval_cfg=dict(
            evaluator=dict(
                type='ais_bench.benchmark.datasets.math.MATHEvaluator',
                version='v2'),
            pred_postprocessor=dict(
                type='ais_bench.benchmark.datasets.math.math_postprocess_v2')),
        infer_cfg=dict(
            inferencer=dict(
                type='ais_bench.benchmark.openicl.icl_inferencer.icl_gen_inferencer.GenInferencer'),
            prompt_template=dict(
                template='{question}',
                type='ais_bench.benchmark.openicl.icl_prompt_template.icl_prompt_template.PromptTemplate'),
            retriever=dict(
                type='ais_bench.benchmark.openicl.icl_retriever.icl_zero_retriever.ZeroRetriever')),
        length=32768,
        reader_cfg=dict(
            input_columns=[
                'question',
                ],
            output_column='answer'),
        salt=32768001512,
        type='aisbench_adapter.FixedRequests'),
    ]
work_dir='results/pcp4-4k/32k/20261220_022756'