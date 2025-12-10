"""数据与预处理模块."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List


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


def tokenize(text: str) -> List[str]:
    """简单分词，按中文或英文词切分."""

    tokens = re.findall(r"[\u4e00-\u9fa5]+|[A-Za-z0-9_.]+", text)
    return tokens


def load_medqa(path: str) -> List[MedQASample]:
    """加载MedQA数据，默认jsonl，无文件时返回样例."""

    if not os.path.exists(path):
        return [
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
    """加载Huatuo-26M子集，无文件时生成样例文档."""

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
