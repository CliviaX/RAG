"""简易中文医疗RAG研究原型."""
from __future__ import annotations

import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover
    BM25Okapi = None

# =============================
# 数据结构定义
# =============================


@dataclass
class MedQASample:
    """MedQA题目样本."""

    id: str
    question: str
    options: List[str]
    answer: str


@dataclass
class KnowledgeDocument:
    """知识库文档."""

    doc_id: str
    title: str
    content: str
    meta: Dict[str, str] = field(default_factory=dict)


# =============================
# 工具函数
# =============================


def call_llm(prompt: str) -> str:
    """假设的LLM接口，这里随机返回一个选项字母."""

    letters = re.findall(r"[A-E]", prompt)
    pool = letters if letters else list("ABCDE")
    return random.choice(pool)


# =============================
# 数据加载
# =============================


def load_medqa(path: str) -> List[MedQASample]:
    """加载MedQA数据，默认支持jsonl格式."""

    if not os.path.exists(path):
        # 提供一个极简样例以便快速运行
        dummy = [
            MedQASample(
                id="demo-1",
                question="患者出现头痛伴随发热，下列最可能的诊断是?",
                options=["A. 感冒", "B. 高血压", "C. 糖尿病", "D. 骨折"],
                answer="A",
            ),
            MedQASample(
                id="demo-2",
                question="糖尿病长期并发症不包括哪项?",
                options=["A. 视网膜病变", "B. 足坏疽", "C. 神经病变", "D. 急性阑尾炎"],
                answer="D",
            ),
        ]
        return dummy

    samples: List[MedQASample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            samples.append(
                MedQASample(
                    id=str(record.get("id")),
                    question=record["question"],
                    options=record["options"],
                    answer=record.get("answer", ""),
                )
            )
    return samples


def load_knowledge_base(path: str) -> List[KnowledgeDocument]:
    """加载Huatuo-26M子集，若缺失则生成样例文档."""

    if not os.path.exists(path):
        return [
            KnowledgeDocument(
                doc_id="kb-1",
                title="感冒的症状与治疗",
                content="感冒常见症状为发热、头痛、咽痛，可使用对症治疗与休息。",
            ),
            KnowledgeDocument(
                doc_id="kb-2",
                title="糖尿病并发症",
                content="糖尿病可能出现视网膜病变、神经病变、肾病及足坏疽，需要长期控制血糖。",
            ),
            KnowledgeDocument(
                doc_id="kb-3",
                title="高血压诊断要点",
                content="高血压主要依据血压持续升高，可伴有头痛、眩晕等症状。",
            ),
        ]

    docs: List[KnowledgeDocument] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            docs.append(
                KnowledgeDocument(
                    doc_id=str(record.get("id")),
                    title=record.get("title", ""),
                    content=record.get("content", ""),
                    meta={k: v for k, v in record.items() if k not in {"id", "title", "content"}},
                )
            )
    return docs


# =============================
# 文本预处理与表示
# =============================


def tokenize(text: str) -> List[str]:
    """简单分词，按中文或英文词切分."""

    tokens = re.findall(r"[\u4e00-\u9fa5]+|[A-Za-z0-9_.]+", text)
    return tokens


class HashingEmbedder:
    """轻量级哈希向量编码器，避免依赖外部模型."""

    def __init__(self, dim: int = 128, seed: int = 42) -> None:
        self.dim = dim
        random.seed(seed)

    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        vecs: List[List[float]] = [[0.0 for _ in range(self.dim)] for _ in texts]
        for i, text in enumerate(texts):
            for tok in tokenize(text):
                h = abs(hash(tok)) % self.dim
                vecs[i][h] += 1.0
            norm = math.sqrt(sum(v * v for v in vecs[i])) + 1e-6
            vecs[i] = [v / norm for v in vecs[i]]
        return vecs


# =============================
# 检索模块
# =============================


@dataclass
class RetrievedDoc:
    """检索结果条目."""

    doc: KnowledgeDocument
    score: float


class BaseRetriever:
    """检索器基类."""

    def __init__(self, docs: List[KnowledgeDocument]) -> None:
        self.docs = docs

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedDoc]:
        raise NotImplementedError


class BM25Retriever(BaseRetriever):
    """基于BM25的稀疏检索."""

    def __init__(self, docs: List[KnowledgeDocument]):
        super().__init__(docs)
        corpus = [tokenize(doc.content + " " + doc.title) for doc in docs]
        if BM25Okapi:
            self.model = BM25Okapi(corpus)
        else:
            self.model = None
            self.corpus = corpus
            self.df = self._build_df(corpus)

    def _build_df(self, corpus: List[List[str]]) -> Counter:
        df = Counter()
        for doc in corpus:
            for term in set(doc):
                df[term] += 1
        return df

    def _score_simple(self, query: List[str], doc: List[str]) -> float:
        tf = Counter(doc)
        score = 0.0
        for term in query:
            idf = math.log((1 + len(self.docs)) / (1 + self.df.get(term, 0)))
            score += tf.get(term, 0) * idf
        return score

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedDoc]:
        q_tokens = tokenize(query)
        if BM25Okapi:
            scores = self.model.get_scores(q_tokens)
        else:
            scores = [self._score_simple(q_tokens, doc) for doc in self.corpus]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [RetrievedDoc(self.docs[i], float(scores[i])) for i in ranked]


class DenseRetriever(BaseRetriever):
    """基于哈希向量的稠密检索."""

    def __init__(self, docs: List[KnowledgeDocument], embedder: Optional[HashingEmbedder] = None):
        super().__init__(docs)
        self.embedder = embedder or HashingEmbedder()
        self.doc_matrix = self.embedder.encode([doc.content for doc in docs])

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedDoc]:
        q_vec = self.embedder.encode([query])[0]
        sims = [sum(a * b for a, b in zip(doc_vec, q_vec)) for doc_vec in self.doc_matrix]
        ranked = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[:top_k]
        return [RetrievedDoc(self.docs[i], float(sims[i])) for i in ranked]


class HybridRetriever(BaseRetriever):
    """简单稀疏+稠密混合检索."""

    def __init__(self, docs: List[KnowledgeDocument], alpha: float = 0.5):
        super().__init__(docs)
        self.alpha = alpha
        self.sparse = BM25Retriever(docs)
        self.dense = DenseRetriever(docs)

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedDoc]:
        sparse_docs = {r.doc.doc_id: r for r in self.sparse.retrieve(query, top_k * 2)}
        dense_docs = {r.doc.doc_id: r for r in self.dense.retrieve(query, top_k * 2)}
        scores: Dict[str, float] = defaultdict(float)
        for doc_id, rd in sparse_docs.items():
            scores[doc_id] += self.alpha * rd.score
        for doc_id, rd in dense_docs.items():
            scores[doc_id] += (1 - self.alpha) * rd.score
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        doc_map = {doc.doc_id: doc for doc in self.docs}
        return [RetrievedDoc(doc_map[doc_id], float(score)) for doc_id, score in ranked]


class EntityAwareAdaptiveHybridRetriever(BaseRetriever):
    """创新1：实体感知自适应混合检索."""

    def __init__(self, docs: List[KnowledgeDocument], base_alpha: float = 0.5, boost: float = 0.2):
        super().__init__(docs)
        self.base_alpha = base_alpha
        self.boost = boost
        self.hybrid = HybridRetriever(docs, alpha=base_alpha)

    def _extract_entities(self, text: str) -> List[str]:
        # 简单基于n-gram的伪实体提取
        tokens = tokenize(text)
        return [t for t in tokens if len(t) >= 2]

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedDoc]:
        entities = set(self._extract_entities(query))
        base_results = self.hybrid.retrieve(query, top_k * 2)
        scored: List[Tuple[RetrievedDoc, float]] = []
        for rd in base_results:
            doc_tokens = set(tokenize(rd.doc.content + " " + rd.doc.title))
            overlap = len(entities & doc_tokens)
            adaptive_alpha = min(0.9, self.base_alpha + self.boost * overlap)
            combined_score = adaptive_alpha * rd.score + (1 - adaptive_alpha) * rd.score
            combined_score += overlap * 0.01
            scored.append((rd, combined_score))
        ranked = sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]
        return [RetrievedDoc(item[0].doc, float(item[1])) for item in ranked]


# =============================
# 推理模块
# =============================


class BaseReasoner:
    """推理模块基类."""

    def __init__(self, retriever: Optional[BaseRetriever] = None) -> None:
        self.retriever = retriever

    def answer(self, sample: MedQASample) -> str:
        raise NotImplementedError


class ZeroShotReasoner(BaseReasoner):
    """不使用检索的基线."""

    def answer(self, sample: MedQASample) -> str:
        prompt = f"问题: {sample.question}\n选项: {', '.join(sample.options)}\n请直接给出答案字母。"
        return call_llm(prompt).strip()[0].upper()


class RAGReasoner(BaseReasoner):
    """标准RAG推理，使用检索上下文."""

    def _format_context(self, docs: List[RetrievedDoc]) -> str:
        return "\n".join([f"[{d.doc.title}] {d.doc.content}" for d in docs])

    def answer(self, sample: MedQASample) -> str:
        docs = self.retriever.retrieve(sample.question) if self.retriever else []
        context = self._format_context(docs)
        prompt = (
            f"请结合以下资料回答医学多选题，仅输出选项字母。\n资料:\n{context}\n"
            f"问题: {sample.question}\n选项: {', '.join(sample.options)}"
        )
        return call_llm(prompt).strip()[0].upper()


class VerificationCoTReasoner(BaseReasoner):
    """创新2：检索-验证式链式思考推理."""

    def _cot_prompt(self, sample: MedQASample, context: str) -> str:
        return (
            "你是严谨的医生，先逐条分析证据，再得出答案。"  # type: ignore
            f"\n资料:\n{context}\n问题: {sample.question}\n选项: {', '.join(sample.options)}\n"
            "逐步推理并给出最可能答案字母。"
        )

    def _verification_prompt(self, sample: MedQASample, context: str, draft: str) -> str:
        return (
            "根据新增证据验证先前结论，如冲突则纠正。"  # type: ignore
            f"\n先前推理: {draft}\n补充资料:\n{context}\n"
            f"最终只输出一个选项字母回答问题: {sample.question}"
        )

    def answer(self, sample: MedQASample) -> str:
        initial_docs = self.retriever.retrieve(sample.question) if self.retriever else []
        initial_context = "\n".join([f"{d.doc.title}: {d.doc.content}" for d in initial_docs])
        draft = call_llm(self._cot_prompt(sample, initial_context))

        followup_query = sample.question + " " + draft
        verify_docs = self.retriever.retrieve(followup_query) if self.retriever else []
        verify_context = "\n".join([f"{d.doc.title}: {d.doc.content}" for d in verify_docs])
        final_answer = call_llm(self._verification_prompt(sample, verify_context, draft))
        return final_answer.strip()[0].upper()


# =============================
# 实验与评估
# =============================


def compute_accuracy(preds: List[str], refs: List[str]) -> float:
    correct = sum(p == r for p, r in zip(preds, refs))
    return correct / max(1, len(refs))


ReasonerFactory = Dict[str, Callable[[Optional[BaseRetriever]], Optional[BaseReasoner]]]


class SimpleDataFrame:
    """简化版数据表，避免外部依赖."""

    def __init__(self, records: List[Dict[str, float]]):
        self.records = records

    def __len__(self) -> int:  # pragma: no cover - 简单辅助
        return len(self.records)

    def __getitem__(self, key: str) -> List:
        return [row[key] for row in self.records]

    def __iter__(self):  # pragma: no cover - 仅用于打印
        return iter(self.records)

    def __repr__(self) -> str:
        headers = ["retriever", "reasoner", "accuracy"]
        lines = [" | ".join(headers)]
        for row in self.records:
            lines.append(" | ".join(str(row.get(h, "")) for h in headers))
        return "\n".join(lines)


def run_experiment(
    samples: List[MedQASample],
    retrievers: Dict[str, Optional[BaseRetriever]],
    reasoner_factories: ReasonerFactory,
) -> SimpleDataFrame:
    """运行不同组合并记录准确率."""

    records: List[Dict[str, float]] = []
    for retriever_name, retriever in retrievers.items():
        for reasoner_name, factory in reasoner_factories.items():
            reasoner = factory(retriever)
            if reasoner is None:
                continue
            preds: List[str] = []
            refs: List[str] = []
            for sample in samples:
                answer = reasoner.answer(sample)
                preds.append(answer)
                refs.append(sample.answer)
            acc = compute_accuracy(preds, refs)
            records.append(
                {
                    "retriever": retriever_name,
                    "reasoner": reasoner_name,
                    "accuracy": acc,
                }
            )
    return SimpleDataFrame(records)


def visualize_results(df: SimpleDataFrame, path: str = "results.png") -> None:
    """绘制对比柱状图."""

    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        print("matplotlib缺失，跳过绘图。")
        return

    plt.figure(figsize=(8, 4))
    x = range(len(df))
    plt.bar(x, df["accuracy"], color="steelblue")
    plt.xticks(x, [f"{r}\n{m}" for r, m in zip(df["retriever"], df["reasoner"])]);
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("RAG原型对比")
    plt.tight_layout()
    plt.savefig(path)


# =============================
# 主流程
# =============================


def build_pipeline(kb_path: str = "knowledge.jsonl", medqa_path: str = "medqa.jsonl") -> None:
    """搭建并运行实验."""

    samples = load_medqa(medqa_path)
    docs = load_knowledge_base(kb_path)

    retrievers: Dict[str, BaseRetriever] = {
        "bm25": BM25Retriever(docs),
        "dense": DenseRetriever(docs),
        "hybrid": HybridRetriever(docs),
        "entity_hybrid": EntityAwareAdaptiveHybridRetriever(docs),
    }

    reasoner_factories: ReasonerFactory = {
        "zeroshot": lambda r: ZeroShotReasoner() if r is None else None,
        "rag": lambda r: RAGReasoner(retriever=r) if r else None,
        "cot_verify": lambda r: VerificationCoTReasoner(retriever=r) if r else None,
    }

    results = run_experiment(samples, retrievers={"none": None, **retrievers}, reasoner_factories=reasoner_factories)
    print(results)
    visualize_results(results)


if __name__ == "__main__":
    build_pipeline()
