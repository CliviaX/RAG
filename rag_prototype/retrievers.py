"""检索模块."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import importlib.util

rank_bm25_spec = importlib.util.find_spec("rank_bm25")
if rank_bm25_spec:
    from rank_bm25 import BM25Okapi
else:  # pragma: no cover
    BM25Okapi = None

from .data import KnowledgeDocument, tokenize
from .embeddings import HashingEmbedder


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
