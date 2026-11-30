from app.core.llm import ExtractiveChatModel
from app.core.rag_chain import NO_ANSWER, build_answer_chain, format_context, validate_answer
from app.core.vectorstore import RetrievedChunk


def _chunks() -> list[RetrievedChunk]:
    solar = {"filename": "s.pdf", "page": 2}
    coffee = {"filename": "c.pdf", "page": 1}
    return [
        RetrievedChunk("Panels should be cleaned twice a year.", 0.8, solar),
        RetrievedChunk("Espresso uses nine bars of pressure.", 0.2, coffee),
    ]


def test_format_context_numbers_sources_with_file_and_page():
    ctx = format_context(_chunks())
    assert ctx.startswith("[1] source: s.pdf | page: 2\nPanels")
    assert "[2] source: c.pdf | page: 1" in ctx


def test_validate_answer_keeps_valid_citations_and_strips_hallucinated_ones():
    result = validate_answer("Clean them twice a year [1][7].", n_sources=2)
    assert result.citations == [1]
    assert "[7]" not in result.text
    assert result.grounded


def test_validate_answer_flags_uncited_answers_as_ungrounded():
    result = validate_answer("Probably twice a year.", n_sources=2)
    assert result.citations == []
    assert not result.grounded


def test_validate_answer_normalises_empty_and_no_answer():
    assert validate_answer("   ", 2).text == NO_ANSWER
    assert validate_answer(NO_ANSWER.rstrip("."), 2).grounded is False


async def test_lcel_chain_with_extractive_model_cites_the_right_source():
    chain = build_answer_chain(ExtractiveChatModel())
    answer = await chain.ainvoke(
        {"context": format_context(_chunks()), "question": "How often should panels be cleaned?"}
    )
    assert "twice a year" in answer
    assert "[1]" in answer


async def test_extractive_model_says_it_does_not_know_when_nothing_matches():
    chain = build_answer_chain(ExtractiveChatModel())
    answer = await chain.ainvoke(
        {"context": format_context(_chunks()), "question": "Who won the 1998 World Cup?"}
    )
    assert answer == NO_ANSWER
