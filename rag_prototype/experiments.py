"""实验流程与评估."""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .data import MedQASample
from .llms import DEFAULT_BASELINE_MODELS, LLMClient
from .reasoners import BaseReasoner, RAGReasoner, VerificationCoTReasoner, ZeroShotReasoner
from .retrievers import (
    BM25Retriever,
    BaseRetriever,
    DenseRetriever,
    EntityAwareAdaptiveHybridRetriever,
    HybridRetriever,
)


@dataclass
class SimpleRecord:
    """单条实验记录."""

    model: str
    retriever: str
    reasoner: str
    accuracy: float


class SimpleDataFrame:
    """简化版数据表，避免外部依赖."""

    def __init__(self, records: List[SimpleRecord]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, key: str) -> List:
        return [getattr(row, key) for row in self.records]

    def __iter__(self):  # pragma: no cover - 仅用于打印
        return iter(self.records)

    def __repr__(self) -> str:
        headers = ["model", "retriever", "reasoner", "accuracy"]
        lines = [" | ".join(headers)]
        for row in self.records:
            values = [getattr(row, h) for h in headers]
            lines.append(" | ".join(str(v) for v in values))
        return "\n".join(lines)


ReasonerFactory = Callable[[Optional[BaseRetriever], LLMClient], Optional[BaseReasoner]]


def compute_accuracy(preds: List[str], refs: List[str]) -> float:
    """计算准确率."""

    correct = sum(p == r for p, r in zip(preds, refs))
    return correct / max(1, len(refs))


def run_experiment(
    samples: List[MedQASample],
    retrievers: Dict[str, Optional[BaseRetriever]],
    reasoner_factories: Dict[str, ReasonerFactory],
    llm_clients: Sequence[LLMClient] = DEFAULT_BASELINE_MODELS,
) -> SimpleDataFrame:
    """运行不同模型/检索/推理组合并记录准确率."""

    records: List[SimpleRecord] = []
    for llm in llm_clients:
        for retriever_name, retriever in retrievers.items():
            for reasoner_name, factory in reasoner_factories.items():
                reasoner = factory(retriever, llm)
                if reasoner is None:
                    continue
                preds: List[str] = []
                refs: List[str] = []
                for sample in samples:
                    preds.append(reasoner.answer(sample))
                    refs.append(sample.answer)
                acc = compute_accuracy(preds, refs)
                records.append(SimpleRecord(llm.name, retriever_name, reasoner_name, acc))
    return SimpleDataFrame(records)


def best_model(records: SimpleDataFrame) -> Tuple[str, float]:
    """根据平均准确率选出最佳外部模型."""

    score_sum: Dict[str, float] = {}
    count: Dict[str, int] = {}
    for rec in records:
        score_sum[rec.model] = score_sum.get(rec.model, 0.0) + rec.accuracy
        count[rec.model] = count.get(rec.model, 0) + 1
    best_name = max(score_sum, key=lambda m: score_sum[m] / max(1, count[m]))
    best_score = score_sum[best_name] / max(1, count[best_name])
    return best_name, best_score


def visualize_results(df: SimpleDataFrame, path: str = "results.png") -> None:
    """绘制对比柱状图."""

    plt_spec = importlib.util.find_spec("matplotlib")
    if not plt_spec:  # pragma: no cover - 无法绘图时提示
        print("未安装matplotlib，跳过可视化。")
        return

    import matplotlib.pyplot as plt  # type: ignore

    plt.figure(figsize=(10, 5))
    x = range(len(df))
    plt.bar(x, df["accuracy"], color="steelblue")
    xticks = [f"{m}\n{r}\n{c}" for m, r, c in zip(df["model"], df["retriever"], df["reasoner"])]
    plt.xticks(x, xticks, rotation=25, ha="right")
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("外部模型+检索+推理组合对比")
    plt.tight_layout()
    plt.savefig(path)


def build_default_components(docs) -> Dict[str, BaseRetriever]:
    """组装默认检索器集合，包含创新1."""

    return {
        "bm25": BM25Retriever(docs),
        "dense": DenseRetriever(docs),
        "hybrid": HybridRetriever(docs),
        "entity_hybrid": EntityAwareAdaptiveHybridRetriever(docs),
    }


def default_reasoner_factories() -> Dict[str, ReasonerFactory]:
    """返回支持外部模型的推理器工厂."""

    return {
        "zeroshot": lambda r, llm: ZeroShotReasoner(llm) if r is None else None,
        "rag": lambda r, llm: RAGReasoner(llm, retriever=r) if r else None,
        "cot_verify": lambda r, llm: VerificationCoTReasoner(llm, retriever=r) if r else None,
    }
