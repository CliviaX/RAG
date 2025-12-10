"""外部模型客户端与占位实现."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable


# 对外暴露的简单接口，若集成真实LLM可在此替换

def call_llm(prompt: str, model_name: str = "generic") -> str:
    """假设的LLM接口，这里随机返回一个选项字母，带模型名占位."""

    letters = re.findall(r"[A-E]", prompt)
    pool = letters if letters else list("ABCDE")
    random.seed(hash(prompt + model_name))
    return random.choice(pool)


@dataclass
class LLMClient:
    """外部LLM客户端占位."""

    name: str
    generator: Callable[[str, str], str] = call_llm

    def generate(self, prompt: str) -> str:
        """调用底层生成接口，统一封装."""

        return self.generator(prompt, self.name)


DEFAULT_BASELINE_MODELS = [
    LLMClient(name="LLaMA-3"),
    LLMClient(name="Qwen-2"),
    LLMClient(name="GLM-4-9B-Chat"),
]
