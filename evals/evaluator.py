"""Scoring logic for the RAG evaluation harness.

Two independent concerns live here:

* Retrieval metrics — pure math on chunk IDs, no API calls.
* Generation metrics — a single LLM-as-judge call per answerable question,
  scoring faithfulness / relevancy / correctness together.

The canned refusal string must match ``rag.pipeline`` exactly so abstention
can be detected without an API call.
"""

import json
import re
from dataclasses import dataclass
from typing import List, Sequence

from rag.retry import retry_with_backoff

# Must stay byte-for-byte identical to the refusal returned by rag.pipeline.
REFUSAL = "The document does not contain information to answer this question."


# --------------------------------------------------------------------------- #
# Retrieval metrics (pure functions, no API calls)
# --------------------------------------------------------------------------- #

def context_precision(retrieved_ids: Sequence[str], expected_ids: Sequence[str]) -> float:
    """Fraction of retrieved chunks that are in the expected set."""
    if not retrieved_ids:
        return 0.0
    expected = set(expected_ids)
    hits = sum(1 for rid in retrieved_ids if rid in expected)
    return hits / len(retrieved_ids)


def context_recall(retrieved_ids: Sequence[str], expected_ids: Sequence[str]) -> float:
    """Fraction of expected chunks that were retrieved."""
    if not expected_ids:
        return 0.0
    retrieved = set(retrieved_ids)
    hits = sum(1 for eid in expected_ids if eid in retrieved)
    return hits / len(expected_ids)


def hit_rate(retrieved_ids: Sequence[str], expected_ids: Sequence[str]) -> float:
    """1.0 if at least one expected chunk was retrieved, else 0.0."""
    retrieved = set(retrieved_ids)
    return 1.0 if any(eid in retrieved for eid in expected_ids) else 0.0


def mrr(retrieved_ids: Sequence[str], expected_ids: Sequence[str]) -> float:
    """Reciprocal rank of the first expected chunk in the retrieved list."""
    expected = set(expected_ids)
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in expected:
            return 1.0 / rank
    return 0.0


# --------------------------------------------------------------------------- #
# Abstention (pure string check, no API call)
# --------------------------------------------------------------------------- #

def declined(answer: str) -> bool:
    """True if the pipeline returned its canned 'cannot answer' refusal."""
    return answer.strip() == REFUSAL


# --------------------------------------------------------------------------- #
# Generation metrics (LLM-as-judge)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class JudgeScores:
    faithfulness: float       # normalized 0..1
    answer_relevancy: float   # normalized 0..1
    answer_correctness: float # normalized 0..1
    reasoning: str


JUDGE_PROMPT = """You are a strict evaluator of a question-answering system.
Score the model answer on three dimensions, each an integer from 1 (worst) to 5 (best):

- faithfulness: is every claim in the model answer supported by the retrieved context? \
Penalize any claim not present in the context.
- answer_relevancy: does the model answer actually address the question?
- answer_correctness: does the model answer match the reference answer in meaning?

Question:
{question}

Reference answer:
{expected}

Retrieved context:
{context}

Model answer:
{actual}

Respond with ONLY a JSON object and nothing else, in exactly this form:
{{"faithfulness": <1-5>, "answer_relevancy": <1-5>, "answer_correctness": <1-5>, "reasoning": "<one short sentence>"}}
"""


def _normalize(raw) -> float:
    """Map a 1-5 Likert integer to 0..1, clamping out-of-range values."""
    score = int(raw)
    score = max(1, min(5, score))
    return (score - 1) / 4


def parse_judge_response(text: str) -> JudgeScores:
    """Parse the judge's JSON reply into normalized scores.

    Raises ValueError if no JSON object or required key is present, so the
    caller can route the question to the ``judge_error`` bucket.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in judge response: {text!r}")
    data = json.loads(match.group(0))
    try:
        return JudgeScores(
            faithfulness=_normalize(data["faithfulness"]),
            answer_relevancy=_normalize(data["answer_relevancy"]),
            answer_correctness=_normalize(data["answer_correctness"]),
            reasoning=str(data.get("reasoning", "")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"malformed judge scores: {data!r}") from exc


@retry_with_backoff(retryable_exceptions=(ConnectionError, TimeoutError))
def _invoke_judge(client, prompt: str) -> str:
    return client.invoke(prompt).content


def judge_answer(client, question: str, expected: str, context: str, actual: str) -> JudgeScores:
    """Run one combined judge call and return normalized scores."""
    prompt = JUDGE_PROMPT.format(
        question=question, expected=expected, context=context, actual=actual
    )
    return parse_judge_response(_invoke_judge(client, prompt))


def retrieved_ids_from_sources(sources: List[dict]) -> List[str]:
    """Ordered chunk IDs of the final context fed to the LLM.

    Retrieval metrics are measured over this set — the context that actually
    reached generation after reranking and compression — so Context Precision
    reflects how clean the delivered context was, not the raw candidate pool.
    """
    return [source["id"] for source in sources]
