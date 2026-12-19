"""AISBench template rendered by aisbench_test.py for custom_chat."""
from ais_bench.benchmark.datasets import CustomDataset
from ais_bench.benchmark.datasets.corpusqa import CorpusQAPromptTemplate
from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.openicl.icl_evaluator import AccEvaluator
from ais_bench.benchmark.openicl.icl_inferencer import GenInferencer
from ais_bench.benchmark.openicl.icl_retriever import ZeroRetriever


datasets = [dict(
    abbr="custom_chat",
    type=CustomDataset,
    path="dataset_path_for_replace",
    reader_cfg=dict(input_columns=["prompt"], output_column="answer"),
    infer_cfg=dict(
        prompt_template=prompt_template_for_replace,
        retriever=dict(type=ZeroRetriever),
        inferencer=dict(type=GenInferencer),
    ),
    eval_cfg=dict(evaluator=dict(type=AccEvaluator), pred_role="BOT"),
)]

models = [dict(
    attr="service", type=VLLMCustomAPIChat, abbr="custom_chat_api",
    **model_config_for_replace,
)]
