"""Prompt, LCEL answer chain, context formatting and output validation."""

from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from app.core.vectorstore import RetrievedChunk

NO_ANSWER = "I don't know based on the provided documents."

# The context block format is a contract shared with ExtractiveChatModel (app/core/llm.py).
SOURCE_SEPARATOR = "\n\n---\n\n"
QUESTION_MARKER = "Question:"

SYSTEM_PROMPT = f"""You answer questions about the user's documents.
Rules:
- Use ONLY the numbered sources in the context. Never use outside knowledge.
- Cite every claim with its source number in square brackets, e.g. [1] or [2][3].
- Be concise: at most 5 sentences.
- If the sources do not contain the answer, reply exactly: {NO_ANSWER}"""

HUMAN_PROMPT = "Context:\n{context}\n\n" + QUESTION_MARKER + " {question}"

_CITATION_RE = re.compile(r"\[(\d+)\]")


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.metadata
        header = f"[{i}] source: {meta.get('filename', '?')} | page: {meta.get('page', '?')}"
        blocks.append(f"{header}\n{chunk.content}")
    return SOURCE_SEPARATOR.join(blocks)


def build_answer_chain(llm: BaseChatModel) -> Runnable:
    """LCEL: prompt -> model -> string parser. Input: {"context": str, "question": str}."""
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)])
    return prompt | llm | StrOutputParser()


@dataclass(frozen=True)
class ValidatedAnswer:
    text: str
    citations: list[int]
    grounded: bool  # True when the answer cites at least one real source


def validate_answer(raw: str, n_sources: int) -> ValidatedAnswer:
    """Guard against bad model output: empty text and hallucinated citation numbers."""
    text = raw.strip()
    if not text:
        return ValidatedAnswer(text=NO_ANSWER, citations=[], grounded=False)
    if text.rstrip(".") == NO_ANSWER.rstrip("."):
        return ValidatedAnswer(text=NO_ANSWER, citations=[], grounded=False)

    cited = {int(n) for n in _CITATION_RE.findall(text)}
    valid = sorted(n for n in cited if 1 <= n <= n_sources)
    invalid = cited - set(valid)
    if invalid:
        # Strip citations that point at sources the model was never given.
        text = _CITATION_RE.sub(lambda m: "" if int(m.group(1)) in invalid else m.group(0), text)
        text = re.sub(r"\s+([.,;:])", r"\1", text).strip()
    return ValidatedAnswer(text=text, citations=valid, grounded=bool(valid))
