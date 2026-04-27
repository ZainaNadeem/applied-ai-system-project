import math
from collections import Counter

import pytest

from src.retriever.document_loader import Chunk, load_documents
from src.retriever.vector_store import VectorStore, _cosine_similarity, _tokenize


# ------------------------------------------------------------------ #
# Document loader
# ------------------------------------------------------------------ #

class TestDocumentLoader:
    def test_loads_txt_files(self, tmp_path):
        (tmp_path / "notes.txt").write_text(
            "Neural networks are models.\n\nRAG retrieves data.", encoding="utf-8"
        )
        chunks = load_documents(tmp_path)
        assert len(chunks) >= 2
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_empty_directory_returns_empty_list(self, tmp_path):
        assert load_documents(tmp_path) == []

    def test_chunk_records_source_filename(self, tmp_path):
        (tmp_path / "ml.txt").write_text("Machine learning is a field of AI.", encoding="utf-8")
        chunks = load_documents(tmp_path)
        assert chunks[0].source == "ml.txt"

    def test_chunk_ids_are_sequential(self, tmp_path):
        (tmp_path / "a.txt").write_text("First paragraph.\n\nSecond paragraph.", encoding="utf-8")
        chunks = load_documents(tmp_path)
        assert [c.chunk_id for c in chunks] == list(range(len(chunks)))

    def test_long_paragraph_splits_into_multiple_chunks(self, tmp_path):
        long_para = " ".join(f"word{i}" for i in range(600))
        (tmp_path / "long.txt").write_text(long_para, encoding="utf-8")
        chunks = load_documents(tmp_path, chunk_size=300)
        assert len(chunks) >= 2

    def test_ignores_non_txt_files(self, tmp_path):
        (tmp_path / "notes.md").write_text("# Heading", encoding="utf-8")
        (tmp_path / "data.csv").write_text("a,b,c", encoding="utf-8")
        assert load_documents(tmp_path) == []


# ------------------------------------------------------------------ #
# Tokenizer
# ------------------------------------------------------------------ #

class TestTokenize:
    def test_removes_stop_words(self):
        tokens = _tokenize("the cat is on a mat")
        assert "the" not in tokens and "is" not in tokens
        assert "cat" in tokens and "mat" in tokens

    def test_lowercases_input(self):
        assert "neural" in _tokenize("Neural Networks")

    def test_empty_string_returns_empty_list(self):
        assert _tokenize("") == []

    def test_short_tokens_removed(self):
        tokens = _tokenize("a I go")
        assert "a" not in tokens and "i" not in tokens


# ------------------------------------------------------------------ #
# Vector store
# ------------------------------------------------------------------ #

def _make_store(texts: list[str]) -> VectorStore:
    chunks = [Chunk(text=t, source="test.txt", chunk_id=i) for i, t in enumerate(texts)]
    return VectorStore(chunks)


class TestVectorStore:
    def test_returns_most_relevant_chunk_first(self):
        store = _make_store([
            "Neural networks are deep learning models.",
            "Photosynthesis is a process in plants.",
            "RAG uses retrieval to improve answers.",
        ])
        results = store.search("neural network deep learning")
        assert results[0][0].text.startswith("Neural networks")

    def test_top_k_limits_results(self):
        store = _make_store([f"chunk {i} about learning" for i in range(10)])
        assert len(store.search("learning", top_k=3)) <= 3

    def test_unrelated_query_returns_empty(self):
        store = _make_store(["AI is artificial intelligence."])
        assert store.search("zxqjvwbnm") == []

    def test_scores_are_between_zero_and_one(self):
        store = _make_store(["machine learning algorithms predict outcomes"])
        for _, score in store.search("machine learning"):
            assert 0.0 <= score <= 1.0

    def test_cosine_similarity_identical_vectors(self):
        vec = Counter({"neural": 2, "network": 1})
        assert _cosine_similarity(vec, vec) == pytest.approx(1.0)

    def test_cosine_similarity_orthogonal_vectors(self):
        assert _cosine_similarity(Counter({"cat": 1}), Counter({"dog": 1})) == 0.0

    def test_cosine_similarity_empty_vector_returns_zero(self):
        assert _cosine_similarity(Counter(), Counter({"word": 1})) == 0.0
