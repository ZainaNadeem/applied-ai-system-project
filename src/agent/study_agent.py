from __future__ import annotations

from typing import Any

import anthropic

from ..evaluator.confidence_scorer import ConfidenceScorer
from ..retriever.vector_store import VectorStore
from ..utils.logger import log_event

_TOOLS: list[dict] = [
    {
        "name": "search_notes",
        "description": (
            "Search the study-notes knowledge base for relevant passages. "
            "Always call this first before answering any factual question."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "top_k": {
                    "type": "integer",
                    "description": "Number of passages to return (default 3)",
                    "default": 3,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_quiz_format",
        "description": "Return formatting instructions for a quiz question at a given difficulty.",
        "input_schema": {
            "type": "object",
            "properties": {
                "difficulty": {
                    "type": "string",
                    "enum": ["easy", "medium", "hard"],
                    "description": "Difficulty level",
                }
            },
            "required": ["difficulty"],
        },
    },
    {
        "name": "get_summary_format",
        "description": "Return formatting instructions for a topic summary.",
        "input_schema": {
            "type": "object",
            "properties": {
                "format_type": {
                    "type": "string",
                    "enum": ["bullets", "outline", "eli5"],
                    "description": "bullets = key points list, outline = numbered sections, eli5 = simple language",
                }
            },
            "required": ["format_type"],
        },
    },
]

_SYSTEM_PROMPT = """\
You are StudyBot, an intelligent AI study assistant. You help students learn by:
- Answering questions using retrieved study notes
- Generating quiz questions to test understanding
- Creating structured topic summaries

Workflow rules:
1. ALWAYS call search_notes before answering any factual question.
2. For quiz requests: call search_notes, then get_quiz_format, then write the question.
3. For summary requests: call search_notes, then get_summary_format, then write the summary.
4. Base all answers on retrieved context. Clearly flag anything you are extrapolating.
5. Keep answers educational, structured, and student-friendly.
"""

_QUIZ_FORMATS = {
    "easy": (
        "Write a simple recall question.\n"
        "Format:\nQuestion: <question>\nAnswer: <answer>\nExplanation: <one sentence>"
    ),
    "medium": (
        "Write an application question with four multiple-choice options.\n"
        "Format:\nQuestion: <question>\nA) ... B) ... C) ... D) ...\n"
        "Correct Answer: <letter>\nExplanation: <two sentences>"
    ),
    "hard": (
        "Write an analysis or synthesis question with four multiple-choice options.\n"
        "Format:\nQuestion: <question>\nA) ... B) ... C) ... D) ...\n"
        "Correct Answer: <letter>\nExplanation: <two sentences including a common misconception>"
    ),
}

_SUMMARY_FORMATS = {
    "bullets": "Write a 1-2 sentence overview, then 4-6 bullet points covering the key concepts.",
    "outline": "Write a numbered outline with 3 main sections, each with 2-3 indented sub-points.",
    "eli5": "Explain in simple language a 10-year-old could follow: use one analogy, max 4 sentences.",
}


class StudyAgent:
    def __init__(
        self,
        client: anthropic.Anthropic,
        vector_store: VectorStore,
        model: str = "claude-sonnet-4-6",
        max_iterations: int = 8,
    ) -> None:
        self._client = client
        self._store = vector_store
        self._model = model
        self._max_iterations = max_iterations
        self._scorer = ConfidenceScorer(client, model)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def chat(self, user_message: str) -> dict:
        log_event("user_input", {"message": user_message})

        if len(user_message) > 1000:
            return {
                "answer": "Input too long (max 1 000 characters). Please shorten your message.",
                "confidence": {"score": 0.0, "reasoning": "input rejected — too long"},
            }

        messages: list[dict] = [{"role": "user", "content": user_message}]
        accumulated_context = ""
        iterations = 0

        while iterations < self._max_iterations:
            iterations += 1
            try:
                response = self._client.messages.create(
                    model=self._model,
                    max_tokens=1500,
                    system=_SYSTEM_PROMPT,
                    tools=_TOOLS,
                    messages=messages,
                )
            except anthropic.APIError as exc:
                log_event("api_error", {"error": str(exc)})
                return {
                    "answer": f"API error: {exc}",
                    "confidence": {"score": 0.0, "reasoning": "API call failed"},
                }

            log_event("api_response", {"stop_reason": response.stop_reason, "iteration": iterations})

            if response.stop_reason == "end_turn":
                answer = _extract_text(response)
                confidence = self._scorer.score(user_message, answer, accumulated_context)
                log_event("final_answer", {"answer": answer[:200], "confidence": confidence})
                return {"answer": answer, "confidence": confidence}

            if response.stop_reason == "tool_use":
                messages.append({"role": "assistant", "content": response.content})
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        result, ctx = self._execute_tool(block.name, block.input)
                        accumulated_context += ctx
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": result,
                        })
                messages.append({"role": "user", "content": tool_results})
            else:
                break

        return {
            "answer": "Reached maximum reasoning steps. Please try a simpler question.",
            "confidence": {"score": 0.0, "reasoning": "max iterations exceeded"},
        }

    # ------------------------------------------------------------------ #
    # Tool dispatch
    # ------------------------------------------------------------------ #

    def _execute_tool(self, name: str, inputs: dict) -> tuple[str, str]:
        log_event("tool_call", {"tool": name, "inputs": inputs})
        if name == "search_notes":
            return self._tool_search_notes(inputs)
        if name == "get_quiz_format":
            return self._tool_get_quiz_format(inputs)
        if name == "get_summary_format":
            return self._tool_get_summary_format(inputs)
        return f"Unknown tool: {name}", ""

    def _tool_search_notes(self, inputs: dict) -> tuple[str, str]:
        query = inputs.get("query", "")
        top_k = int(inputs.get("top_k", 3))
        results = self._store.search(query, top_k=top_k)
        if not results:
            return "No relevant notes found for this query.", ""
        parts = [
            f"[Source: {chunk.source} | Relevance: {score:.2f}]\n{chunk.text}"
            for chunk, score in results
        ]
        combined = "\n\n---\n\n".join(parts)
        log_event("retrieval", {"query": query, "num_results": len(results)})
        return combined, combined

    def _tool_get_quiz_format(self, inputs: dict) -> tuple[str, str]:
        difficulty = inputs.get("difficulty", "medium")
        return _QUIZ_FORMATS.get(difficulty, _QUIZ_FORMATS["medium"]), ""

    def _tool_get_summary_format(self, inputs: dict) -> tuple[str, str]:
        format_type = inputs.get("format_type", "bullets")
        return _SUMMARY_FORMATS.get(format_type, _SUMMARY_FORMATS["bullets"]), ""


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _extract_text(response: Any) -> str:
    for block in response.content:
        if hasattr(block, "text"):
            return block.text
    return ""
