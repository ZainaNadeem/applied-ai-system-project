import json
import re

import anthropic

_SCORING_PROMPT = """\
You are evaluating the quality and confidence of an AI-generated answer.

Question: {question}
Available context: {context}
Generated answer: {answer}

Rate the answer's confidence on a scale from 0.0 to 1.0:
- 1.0 = fully supported by context, complete and accurate
- 0.7 = mostly supported, minor gaps
- 0.4 = partially supported or speculative
- 0.1 = little support in context, likely hallucinated

Respond ONLY with valid JSON and nothing else:
{{"score": <float 0.0-1.0>, "reasoning": "<one sentence>"}}"""


class ConfidenceScorer:
    def __init__(self, client: anthropic.Anthropic, model: str) -> None:
        self._client = client
        self._model = model

    def score(self, question: str, answer: str, context: str) -> dict:
        prompt = _SCORING_PROMPT.format(
            question=question[:500],
            context=context[:800],
            answer=answer[:500],
        )
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=150,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text.strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                return json.loads(match.group())
        except Exception as exc:
            return {"score": 0.5, "reasoning": f"Scoring unavailable: {exc}"}
        return {"score": 0.5, "reasoning": "Could not parse scoring response"}
