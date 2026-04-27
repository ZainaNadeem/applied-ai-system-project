import math
import re
from collections import Counter

from .document_loader import Chunk

_STOP_WORDS = {
    "a", "an", "the", "is", "it", "in", "on", "at", "to", "for", "of",
    "and", "or", "but", "with", "as", "by", "this", "that", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "will", "would", "could", "should", "may", "might",
}


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z]+", text.lower())
    return [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]


def _tf_vector(tokens: list[str]) -> Counter:
    return Counter(tokens)


def _cosine_similarity(vec1: Counter, vec2: Counter) -> float:
    common = set(vec1) & set(vec2)
    numerator = sum(vec1[t] * vec2[t] for t in common)
    mag1 = math.sqrt(sum(v**2 for v in vec1.values()))
    mag2 = math.sqrt(sum(v**2 for v in vec2.values()))
    return numerator / (mag1 * mag2) if mag1 and mag2 else 0.0


class VectorStore:
    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self._vectors = [_tf_vector(_tokenize(c.text)) for c in chunks]

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        q_vec = _tf_vector(_tokenize(query))
        scores = [
            (chunk, _cosine_similarity(q_vec, vec))
            for chunk, vec in zip(self._chunks, self._vectors)
        ]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [(chunk, score) for chunk, score in scores[:top_k] if score > 0]
