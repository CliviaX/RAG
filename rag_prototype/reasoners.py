"""推理模块，包括基线与创新2."""
from __future__ import annotations

from typing import List, Optional

from .data import MedQASample
from .llms import LLMClient
from .retrievers import BaseRetriever, RetrievedDoc


class BaseReasoner:
    """推理模块基类."""

    def __init__(self, llm: LLMClient, retriever: Optional[BaseRetriever] = None) -> None:
        self.llm = llm
        self.retriever = retriever

    def answer(self, sample: MedQASample) -> str:
        raise NotImplementedError


class ZeroShotReasoner(BaseReasoner):
    """不使用检索的基线."""

    def answer(self, sample: MedQASample) -> str:
        prompt = f"模型: {self.llm.name}\n问题: {sample.question}\n选项: {', '.join(sample.options)}\n请直接给出答案字母。"
        return self.llm.generate(prompt).strip()[0].upper()


class RAGReasoner(BaseReasoner):
    """标准RAG推理，使用检索上下文."""

    def _format_context(self, docs: List[RetrievedDoc]) -> str:
        return "\n".join([f"[{d.doc.title}] {d.doc.content}" for d in docs])

    def answer(self, sample: MedQASample) -> str:
        docs = self.retriever.retrieve(sample.question) if self.retriever else []
        context = self._format_context(docs)
        prompt = (
            f"模型: {self.llm.name}\n请结合以下资料回答医学多选题，仅输出选项字母。\n资料:\n{context}\n"
            f"问题: {sample.question}\n选项: {', '.join(sample.options)}"
        )
        return self.llm.generate(prompt).strip()[0].upper()


class VerificationCoTReasoner(BaseReasoner):
    """创新2：检索-验证式链式思考推理."""

    def _cot_prompt(self, sample: MedQASample, context: str) -> str:
        return (
            f"模型: {self.llm.name}\n你是严谨的医生，先逐条分析证据，再得出答案。"
            f"\n资料:\n{context}\n问题: {sample.question}\n选项: {', '.join(sample.options)}\n"
            "逐步推理并给出最可能答案字母。"
        )

    def _verification_prompt(self, sample: MedQASample, context: str, draft: str) -> str:
        return (
            f"模型: {self.llm.name}\n根据新增证据验证先前结论，如冲突则纠正。"
            f"\n先前推理: {draft}\n补充资料:\n{context}\n"
            f"最终只输出一个选项字母回答问题: {sample.question}"
        )

    def answer(self, sample: MedQASample) -> str:
        initial_docs = self.retriever.retrieve(sample.question) if self.retriever else []
        initial_context = "\n".join([f"{d.doc.title}: {d.doc.content}" for d in initial_docs])
        draft = self.llm.generate(self._cot_prompt(sample, initial_context))

        followup_query = sample.question + " " + draft
        verify_docs = self.retriever.retrieve(followup_query) if self.retriever else []
        verify_context = "\n".join([f"{d.doc.title}: {d.doc.content}" for d in verify_docs])
        final_answer = self.llm.generate(self._verification_prompt(sample, verify_context, draft))
        return final_answer.strip()[0].upper()
