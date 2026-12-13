import os

from langchain_core.documents import Document

from utils.retrieval import BM25, DocIndex, HybridRetriever, VectorIndex, tokenize

TEXTS = [
    "The total amount due is 348 rupees",
    "Invoice number INV-2026/01 issued by Amazon",
    "Shipping address in Hyderabad",
    "Marketplace fee of 5 rupees",
    "Gaming mouse with RGB lights",
]
CHUNKS = [Document(page_content=t, metadata={"chunk_id": i}) for i, t in enumerate(TEXTS)]


class MissesExactIds:
    """Fake vector store that ranks the invoice-number chunk last (a typical vector-search miss)."""
    def similarity_search(self, query, k):
        return [CHUNKS[i] for i in (0, 3, 2, 4, 1)][:k]


def make_index():
    return DocIndex(chunks=CHUNKS, vector_store=MissesExactIds(), bm25=BM25([tokenize(t) for t in TEXTS]))


def test_tokenize_keeps_identifiers_together():
    assert tokenize("Invoice INV-2026/01 total 348.00") == ["invoice", "inv-2026/01", "total", "348.00"]


def test_bm25_scores_exact_term_highest():
    scores = BM25([tokenize(t) for t in TEXTS]).get_scores(tokenize("INV-2026/01"))
    assert scores.argmax() == 1 and scores[1] > 0


def test_bm25_unknown_term_scores_zero():
    assert BM25([tokenize(t) for t in TEXTS]).get_scores(["zzz"]).sum() == 0


def test_hybrid_finds_what_vector_search_misses():
    vector = HybridRetriever(index=make_index(), k=2, mode="vector").invoke("invoice INV-2026/01")
    hybrid = HybridRetriever(index=make_index(), k=2).invoke("invoice INV-2026/01")
    assert CHUNKS[1] not in vector
    assert CHUNKS[1] in hybrid


class CountingEmbeddings:
    """Fake embeddings: one dimension per known word, and a count of the API calls a real model would make."""
    VOCAB = ["total", "invoice", "shipping", "fee", "mouse"]

    def __init__(self):
        self.calls = 0

    def _vector(self, text):
        words = tokenize(text)
        return [float(any(w.startswith(v) for w in words)) for v in self.VOCAB]

    def embed_documents(self, texts):
        self.calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        self.calls += 1
        return self._vector(text)


def test_vector_index_returns_nearest_chunks_first():
    index = VectorIndex.from_documents(CHUNKS, CountingEmbeddings())
    assert index.similarity_search("shipping", k=1) == [CHUNKS[2]]
    assert index.similarity_search("mouse", k=2)[0] == CHUNKS[4]


def test_vector_index_never_returns_more_than_it_holds():
    index = VectorIndex.from_documents(CHUNKS, CountingEmbeddings())
    assert len(index.similarity_search("total", k=50)) == len(CHUNKS)


def test_merging_pdfs_reuses_vectors_without_new_embedding_calls(monkeypatch):
    import rag_pipeline

    embeddings = CountingEmbeddings()
    monkeypatch.setattr(rag_pipeline, "get_embeddings_model", lambda: embeddings)

    def one_pdf(name, texts):
        chunks = [Document(page_content=t, metadata={"chunk_id": i, "source": name}) for i, t in enumerate(texts)]
        return DocIndex(chunks=chunks, vector_store=VectorIndex.from_documents(chunks, embeddings),
                        bm25=BM25([tokenize(t) for t in texts]))

    a, b = one_pdf("a.pdf", TEXTS[:3]), one_pdf("b.pdf", TEXTS[3:])
    calls_before = embeddings.calls
    merged = rag_pipeline.merge_indexes([a, b])
    assert embeddings.calls == calls_before
    assert [c.metadata["chunk_id"] for c in merged.chunks] == list(range(len(TEXTS)))
    hit = merged.vector_store.similarity_search("mouse", k=1)[0]
    assert (hit.metadata["source"], hit.page_content) == ("b.pdf", TEXTS[4])


def test_pdf_pages_keep_page_numbers_for_citations():
    from utils.loaders import load_and_split_pdf

    sample = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "sample.pdf")
    chunks = load_and_split_pdf(sample, source_name="sample.pdf")
    assert chunks and chunks[0].metadata["source"] == "sample.pdf"
    assert (chunks[0].metadata["page"], chunks[0].metadata["page_label"]) == (0, "1")
