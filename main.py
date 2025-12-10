"""命令行入口：运行外部模型基线+检索+推理对比与最佳模型选择."""
from __future__ import annotations

from rag_prototype.data import load_knowledge_base, load_medqa
from rag_prototype.experiments import (
    best_model,
    build_default_components,
    default_reasoner_factories,
    run_experiment,
    visualize_results,
)
from rag_prototype.llms import DEFAULT_BASELINE_MODELS


def main() -> None:
    """加载数据，运行所有组合，并输出最佳模型用于后续消融."""

    samples = load_medqa("medqa.jsonl")
    docs = load_knowledge_base("knowledge.jsonl")

    retrievers = {"none": None, **build_default_components(docs)}
    reasoner_factories = default_reasoner_factories()

    records = run_experiment(
        samples=samples,
        retrievers=retrievers,
        reasoner_factories=reasoner_factories,
        llm_clients=DEFAULT_BASELINE_MODELS,
    )
    print(records)

    best_name, best_score = best_model(records)
    print(f"最佳外部模型: {best_name}，平均准确率: {best_score:.3f}")

    visualize_results(records)


if __name__ == "__main__":
    main()
