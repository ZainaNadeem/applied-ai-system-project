import pytest
from unittest.mock import MagicMock, patch

from src.agent.study_agent import StudyAgent, _extract_text
from src.retriever.document_loader import Chunk
from src.retriever.vector_store import VectorStore


def _text_block(text: str):
    block = MagicMock()
    block.type = "text"
    block.text = text
    return block


def _tool_use_block(name: str, inputs: dict, block_id: str = "tu_001"):
    block = MagicMock()
    block.type = "tool_use"
    block.name = name
    block.id = block_id
    block.input = inputs
    return block


def _make_agent(stop_reason: str = "end_turn", response_text: str = "Test answer") -> tuple[StudyAgent, MagicMock]:
    client = MagicMock()
    mock_response = MagicMock()
    mock_response.stop_reason = stop_reason
    mock_response.content = [_text_block(response_text)]
    client.messages.create.return_value = mock_response

    chunks = [Chunk(text="RAG retrieves relevant information.", source="notes.txt", chunk_id=0)]
    store = VectorStore(chunks)

    scorer_client = MagicMock()
    scorer_msg = MagicMock()
    scorer_msg.content = [MagicMock(text='{"score": 0.8, "reasoning": "Good answer"}')]
    scorer_client.messages.create.return_value = scorer_msg

    agent = StudyAgent(client=client, vector_store=store, model="test-model")
    agent._scorer._client = scorer_client
    return agent, client


# ------------------------------------------------------------------ #
# chat()
# ------------------------------------------------------------------ #

class TestStudyAgentChat:
    def test_returns_answer_and_confidence_keys(self):
        agent, _ = _make_agent(response_text="RAG is great.")
        result = agent.chat("What is RAG?")
        assert "answer" in result and "confidence" in result

    def test_answer_text_is_returned(self):
        agent, _ = _make_agent(response_text="RAG stands for Retrieval-Augmented Generation.")
        result = agent.chat("What is RAG?")
        assert "RAG" in result["answer"]

    def test_rejects_input_over_1000_chars(self):
        agent, _ = _make_agent()
        result = agent.chat("x" * 1001)
        assert "too long" in result["answer"].lower()
        assert result["confidence"]["score"] == 0.0

    def test_api_error_returns_graceful_message(self):
        client = MagicMock()
        import anthropic as _anthropic
        client.messages.create.side_effect = _anthropic.APIStatusError(
            "500", response=MagicMock(status_code=500), body={}
        )
        store = VectorStore([Chunk(text="test", source="t.txt", chunk_id=0)])
        agent = StudyAgent(client=client, vector_store=store, model="test-model")
        result = agent.chat("What is RAG?")
        assert "API error" in result["answer"]

    def test_max_iterations_stops_infinite_tool_loop(self):
        client = MagicMock()
        mock_response = MagicMock()
        mock_response.stop_reason = "tool_use"
        mock_response.content = [_tool_use_block("search_notes", {"query": "RAG"})]
        client.messages.create.return_value = mock_response

        store = VectorStore([Chunk(text="RAG info.", source="notes.txt", chunk_id=0)])
        agent = StudyAgent(client=client, vector_store=store, model="test-model", max_iterations=3)
        result = agent.chat("What is RAG?")
        assert "maximum" in result["answer"].lower()
        assert client.messages.create.call_count == 3


# ------------------------------------------------------------------ #
# Tool execution
# ------------------------------------------------------------------ #

class TestToolExecution:
    def test_search_notes_returns_results_when_found(self):
        agent, _ = _make_agent()
        # query uses "relevant" which is an exact token in the chunk text
        result, ctx = agent._tool_search_notes({"query": "relevant information", "top_k": 2})
        assert "RAG" in result or "relevant" in result.lower()
        assert ctx != ""

    def test_search_notes_no_match_returns_not_found_message(self):
        agent, _ = _make_agent()
        result, ctx = agent._tool_search_notes({"query": "zzzznotfoundxxx"})
        assert "No relevant notes" in result
        assert ctx == ""

    def test_get_quiz_format_returns_string(self):
        agent, _ = _make_agent()
        result, ctx = agent._tool_get_quiz_format({"difficulty": "medium"})
        assert isinstance(result, str) and len(result) > 0
        assert ctx == ""

    def test_get_quiz_format_all_difficulties(self):
        agent, _ = _make_agent()
        for diff in ("easy", "medium", "hard"):
            result, _ = agent._tool_get_quiz_format({"difficulty": diff})
            assert isinstance(result, str)

    def test_get_summary_format_returns_string(self):
        agent, _ = _make_agent()
        result, ctx = agent._tool_get_summary_format({"format_type": "bullets"})
        assert isinstance(result, str) and len(result) > 0
        assert ctx == ""

    def test_unknown_tool_returns_error_string(self):
        agent, _ = _make_agent()
        result, _ = agent._execute_tool("nonexistent_tool", {})
        assert "Unknown tool" in result


# ------------------------------------------------------------------ #
# Helper
# ------------------------------------------------------------------ #

class TestExtractText:
    def test_extracts_text_from_text_block(self):
        response = MagicMock()
        response.content = [_text_block("Hello world")]
        assert _extract_text(response) == "Hello world"

    def test_returns_empty_string_when_no_text_block(self):
        response = MagicMock()
        block = MagicMock(spec=[])  # no 'text' attribute
        response.content = [block]
        assert _extract_text(response) == ""
