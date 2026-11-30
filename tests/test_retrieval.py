import numpy as np
import pytest
from langchain_core.documents import Document

from app.core.embeddings import HashingEmbeddings
from app.core.ingestion import PdfIngestor, validate_pdf_upload
from app.core.vectorstore import FaissVectorStore
from app.exceptions import FileTooLargeError, InvalidDocumentError, UnsupportedFileTypeError

# ---------------------------------------------------------------- embeddings


def test_hashing_embeddings_are_deterministic_and_unit_length():
    emb = HashingEmbeddings(dim=256)
    a, b = emb.embed_query("solar panels"), emb.embed_query("solar panels")
    assert a == b
    assert np.isclose(np.linalg.norm(a), 1.0)


def test_hashing_embeddings_rank_related_text_higher():
    emb = HashingEmbeddings()
    q = np.array(emb.embed_query("how do solar panels work"))
    related = np.array(emb.embed_query("solar panels convert sunlight"))
    unrelated = np.array(emb.embed_query("espresso needs finely ground coffee"))
    assert q @ related > q @ unrelated


# ---------------------------------------------------------------- ingestion


def test_validate_rejects_wrong_extension():
    with pytest.raises(UnsupportedFileTypeError):
        validate_pdf_upload("notes.txt", b"%PDF-1.4", max_bytes=1000)


def test_validate_rejects_fake_pdf():
    with pytest.raises(UnsupportedFileTypeError):
        validate_pdf_upload("x.pdf", b"not a pdf", max_bytes=1000)


def test_validate_rejects_oversized_file():
    with pytest.raises(FileTooLargeError):
        validate_pdf_upload("x.pdf", b"%PDF-" + b"0" * 100, max_bytes=50)


def test_chunks_keep_page_numbers(solar_pdf):
    ingestor = PdfIngestor(chunk_size=200, chunk_overlap=20)
    pages = ingestor.extract_pages(solar_pdf)
    chunks = ingestor.chunk(pages, doc_id="d1", filename="solar.pdf")
    assert len(pages) == 2
    assert {c.metadata["page"] for c in chunks} == {1, 2}
    assert all(c.metadata["doc_id"] == "d1" for c in chunks)
    page2 = " ".join(c.page_content for c in chunks if c.metadata["page"] == 2)
    assert "cleaned twice a year" in page2


def test_long_pages_are_split_with_overlap(make_pdf):
    lines = [f"Sentence number {i} talks about topic {i}." for i in range(40)]
    ingestor = PdfIngestor(chunk_size=200, chunk_overlap=40)
    chunks = ingestor.chunk(ingestor.extract_pages(make_pdf([lines])), doc_id="d", filename="f")
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 200 for c in chunks)


def test_corrupt_pdf_raises_invalid_document():
    with pytest.raises(InvalidDocumentError):
        PdfIngestor().extract_pages(b"%PDF-1.4 garbage")


def test_pdf_without_text_raises(make_pdf):
    ingestor = PdfIngestor()
    with pytest.raises(InvalidDocumentError, match="No extractable text"):
        ingestor.chunk(ingestor.extract_pages(make_pdf([[]])), doc_id="d", filename="blank.pdf")


# ---------------------------------------------------------------- vector store


def _docs(*texts: str) -> list[Document]:
    return [Document(page_content=t, metadata={"doc_id": "d", "page": 1}) for t in texts]


async def test_store_search_returns_most_relevant_first(tmp_path):
    store = FaissVectorStore(HashingEmbeddings(), tmp_path / "idx")
    await store.add(_docs("solar panels make electricity", "espresso uses coffee"), ["a", "b"])
    hits = await store.search("solar electricity", k=2)
    assert hits[0].content == "solar panels make electricity"
    assert hits[0].score > hits[1].score
    assert -1.0 <= hits[1].score <= hits[0].score <= 1.0 + 1e-6


async def test_store_search_on_empty_index_returns_nothing(tmp_path):
    store = FaissVectorStore(HashingEmbeddings(), tmp_path / "idx")
    assert await store.search("anything", k=3) == []


async def test_store_delete_removes_vectors(tmp_path):
    store = FaissVectorStore(HashingEmbeddings(), tmp_path / "idx")
    await store.add(_docs("one", "two"), ["a", "b"])
    await store.delete(["a"])
    assert store.count() == 1


async def test_store_persists_and_reloads(tmp_path):
    emb = HashingEmbeddings()
    store = FaissVectorStore(emb, tmp_path / "idx")
    await store.add(_docs("solar panels make electricity"), ["a"])
    await store.persist()

    reloaded = FaissVectorStore(emb, tmp_path / "idx")
    reloaded.load()
    assert reloaded.count() == 1
    hits = await reloaded.search("solar", k=1)
    assert hits[0].metadata["doc_id"] == "d"
