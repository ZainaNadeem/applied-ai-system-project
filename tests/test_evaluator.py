import pytest
from unittest.mock import MagicMock

from src.evaluator.confidence_scorer import ConfidenceScorer


def _make_scorer(response_text: str) -> ConfidenceScorer:
    client = MagicMock()
    mock_msg = MagicMock()
    mock_msg.content = [MagicMock(text=response_text)]
    client.messages.create.return_value = mock_msg
    return ConfidenceScorer(client=client, model="claude-sonnet-4-6")


class TestConfidenceScorer:
    def test_parses_valid_json(self):
        scorer = _make_scorer('{"score": 0.85, "reasoning": "Well supported by context"}')
        result = scorer.score("What is RAG?", "RAG retrieves data.", "RAG stands for Retrieval")
        assert result["score"] == pytest.approx(0.85)
        assert "reasoning" in result

    def test_parses_json_inside_markdown_fence(self):
        scorer = _make_scorer('```json\n{"score": 0.6, "reasoning": "Partial support"}\n```')
        result = scorer.score("test", "answer", "context")
        assert result["score"] == pytest.approx(0.6)

    def test_fallback_on_api_exception(self):
        client = MagicMock()
        client.messages.create.side_effect = Exception("network error")
        scorer = ConfidenceScorer(client=client, model="claude-sonnet-4-6")
        result = scorer.score("q", "a", "c")
        assert "score" in result and "reasoning" in result

    def test_fallback_score_is_in_valid_range(self):
        client = MagicMock()
        client.messages.create.side_effect = RuntimeError("fail")
        scorer = ConfidenceScorer(client=client, model="claude-sonnet-4-6")
        result = scorer.score("q", "a", "c")
        assert 0.0 <= result["score"] <= 1.0

    def test_high_confidence_score_parsed(self):
        scorer = _make_scorer('{"score": 0.95, "reasoning": "Exact match with context"}')
        result = scorer.score("q", "a", "c")
        assert result["score"] == pytest.approx(0.95)

    def test_unparseable_response_returns_fallback(self):
        scorer = _make_scorer("This is not JSON at all.")
        result = scorer.score("q", "a", "c")
        assert result["score"] == pytest.approx(0.5)
