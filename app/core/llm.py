"""Chat model providers.

* ``openai``     - ChatOpenAI (generative answers).
* ``extractive`` - an offline BaseChatModel that answers by picking the context sentences
  that best match the question, with citations. Not generative, but it lets the whole
  pipeline run (and be tested) with no API key and zero cost.
"""

from __future__ import annotations

import math
import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.config import Settings
from app.core.rag_chain import NO_ANSWER, QUESTION_MARKER, SOURCE_SEPARATOR
from app.core.text import tokenize

_SOURCE_HEADER_RE = re.compile(r"^\[(\d+)\][^\n]*\n", re.MULTILINE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class ExtractiveChatModel(BaseChatModel):
    max_sentences: int = 2

    @property
    def _llm_type(self) -> str:
        return "extractive"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        answer = self._answer(str(messages[-1].content))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])

    def _answer(self, prompt: str) -> str:
        context, _, question = prompt.rpartition(QUESTION_MARKER)
        q_tokens = set(tokenize(question))
        if not q_tokens:
            return NO_ANSWER

        scored: list[tuple[float, int, str]] = []
        for block in context.split(SOURCE_SEPARATOR):
            header = _SOURCE_HEADER_RE.search(block)
            if not header:
                continue
            source_no = int(header.group(1))
            body = block[header.end() :]
            for sentence in _SENTENCE_SPLIT_RE.split(body):
                s_tokens = set(tokenize(sentence))
                overlap = len(q_tokens & s_tokens)
                if overlap:
                    # Reward overlap, lightly penalise long sentences.
                    scored.append((overlap / math.sqrt(len(s_tokens)), source_no, sentence))

        if not scored:
            return NO_ANSWER
        scored.sort(key=lambda item: item[0], reverse=True)
        picked = scored[: self.max_sentences]
        return " ".join(f"{s.strip().rstrip('.')}. [{n}]" for _, n, s in picked)


def build_llm(settings: Settings) -> BaseChatModel:
    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_chat_model,
            temperature=settings.llm_temperature,
            api_key=settings.openai_api_key,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,  # retries are handled (and logged) by our own retry_async decorator
        )
    return ExtractiveChatModel()
