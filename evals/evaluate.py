"""RAG evaluation harness CLI.

Runs each golden question through the real pipeline, scores retrieval (pure
math) and generation (one LLM-as-judge call per answered question), and prints
an aggregate report. Designed for a free-tier Gemini key: off-topic and
wrongly-declined questions make zero judge calls, a configurable sleep throttles
requests, and a quota error stops the run cleanly with partial results saved.

Usage:
    python -m evals.evaluate [--limit N] [--sleep S] [--dataset PATH]
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import sleep

from dotenv import load_dotenv

from evals import evaluator
from rag.generation import QuotaExceededError, get_llm_client
from rag.pipeline import build_pipeline
from rag.settings import get_settings

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE / "dataset.json"
RESULTS_PATH = HERE / "results.json"


def _is_quota_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return isinstance(exc, QuotaExceededError) or any(
        needle in message for needle in ("429", "quota", "rate limit")
    )


def evaluate_record(record: dict, pipeline, judge_client) -> dict:
    """Run and score one dataset record. Returns a per-question result dict.

    The returned ``gemini_calls`` field is the number of Gemini calls this
    record actually triggered (query embedding + optional generation + optional
    judge), so the report total is honest rather than assumed.
    """
    question = record["question"]
    expected_answer = record.get("expected_answer") or ""
    expected_ids = record.get("expected_chunk_ids", [])
    is_answerable = record["type"] == "answerable"

    result = pipeline.query(question)
    answer = result.answer
    was_declined = evaluator.declined(answer)

    calls = 1  # query embedding always happens
    if not was_declined:
        calls += 1  # generation only runs when compression kept something

    retrieved_ids = evaluator.retrieved_ids_from_sources(result.sources)

    out = {
        "id": record["id"],
        "type": record["type"],
        "question": question,
        "answer": answer,
        "retrieved_ids": retrieved_ids,
        "expected_chunk_ids": expected_ids,
    }

    if is_answerable:
        out["retrieval"] = {
            "context_precision": evaluator.context_precision(retrieved_ids, expected_ids),
            "context_recall": evaluator.context_recall(retrieved_ids, expected_ids),
            "hit_rate": evaluator.hit_rate(retrieved_ids, expected_ids),
            "mrr": evaluator.mrr(retrieved_ids, expected_ids),
        }
        if was_declined:
            out["outcome"] = "wrongly_declined"
        else:
            context = "\n\n".join(s["chunk"] for s in result.sources)
            try:
                scores = evaluator.judge_answer(
                    judge_client, question, expected_answer, context, answer
                )
                calls += 1  # judge call
                out["outcome"] = "judged"
                out["generation"] = asdict(scores)
            except Exception as exc:  # noqa: BLE001 - judge output is untrusted
                if _is_quota_error(exc):
                    raise
                calls += 1  # a call was still made; it just didn't parse
                out["outcome"] = "judge_error"
                out["judge_error"] = str(exc)
    else:  # off-topic
        out["outcome"] = "correct_abstention" if was_declined else "should_have_declined"

    out["gemini_calls"] = calls
    return out


def _avg(values):
    return sum(values) / len(values) if values else 0.0


def aggregate(results: list) -> dict:
    answerable = [r for r in results if r["type"] == "answerable"]
    offtopic = [r for r in results if r["type"] == "off-topic"]
    judged = [r for r in answerable if r["outcome"] == "judged"]

    retrieval = {
        metric: _avg([r["retrieval"][metric] for r in answerable if "retrieval" in r])
        for metric in ("context_precision", "context_recall", "hit_rate", "mrr")
    }
    generation = {
        metric: _avg([r["generation"][metric] for r in judged])
        for metric in ("faithfulness", "answer_relevancy", "answer_correctness")
    }
    return {
        "counts": {
            "total": len(results),
            "answerable": len(answerable),
            "off_topic": len(offtopic),
            "judged": len(judged),
            "wrongly_declined": sum(1 for r in answerable if r["outcome"] == "wrongly_declined"),
            "judge_errors": sum(1 for r in answerable if r["outcome"] == "judge_error"),
            "offtopic_declined_correctly": sum(
                1 for r in offtopic if r["outcome"] == "correct_abstention"
            ),
            "gemini_calls": sum(r["gemini_calls"] for r in results),
        },
        "retrieval": retrieval,
        "generation": generation,
    }


def print_report(summary: dict) -> None:
    c = summary["counts"]
    ret = summary["retrieval"]
    gen = summary["generation"]
    line = "=" * 60
    print(line)
    print(f"RAG EVALUATION  ({c['total']} Q: {c['answerable']} answerable, {c['off_topic']} off-topic)")
    print(f"Gemini calls (actual): {c['gemini_calls']}")
    print("-" * 60)
    print(f"Retrieval   (over {c['answerable']} answerable)")
    print(f"  Context Precision : {ret['context_precision']:.2f}")
    print(f"  Context Recall    : {ret['context_recall']:.2f}")
    print(f"  Hit Rate          : {ret['hit_rate']:.2f}")
    print(f"  MRR               : {ret['mrr']:.2f}")
    print(f"Generation  (over {c['judged']} answered & judged)")
    print(f"  Faithfulness      : {gen['faithfulness']:.2f}")
    print(f"  Answer Relevancy  : {gen['answer_relevancy']:.2f}")
    print(f"  Answer Correctness: {gen['answer_correctness']:.2f}")
    print("Abstention")
    print(f"  Off-topic declined correctly : {c['offtopic_declined_correctly']}/{c['off_topic']}")
    print(f"  Answerable wrongly declined  : {c['wrongly_declined']}/{c['answerable']}")
    print(f"  Judge errors                 : {c['judge_errors']}")
    print(line)


def parse_args():
    parser = argparse.ArgumentParser(description="Run the RAG evaluation harness.")
    parser.add_argument("--limit", type=int, default=None, help="run only the first N questions")
    parser.add_argument("--sleep", type=float, default=4.0, help="seconds between questions (RPM throttle)")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET), help="path to dataset JSON")
    return parser.parse_args()


def main():
    load_dotenv()
    args = parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    if args.limit is not None:
        dataset = dataset[: args.limit]

    settings = get_settings()
    pipeline = build_pipeline(settings)
    judge_client = get_llm_client(settings)

    results = []
    stopped_early = False
    for i, record in enumerate(dataset):
        print(f"[{i + 1}/{len(dataset)}] {record['id']}: {record['question']}")
        try:
            results.append(evaluate_record(record, pipeline, judge_client))
        except Exception as exc:  # noqa: BLE001
            if _is_quota_error(exc):
                print(f"\n!! Gemini quota exhausted after {len(results)} question(s): {exc}")
                print("   Saving partial results and stopping.")
                stopped_early = True
                break
            results.append({"id": record["id"], "type": record["type"], "error": str(exc)})
        if i < len(dataset) - 1 and args.sleep > 0:
            sleep(args.sleep)

    scored = [r for r in results if "error" not in r]
    summary = aggregate(scored)
    RESULTS_PATH.write_text(
        json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8"
    )
    print()
    print_report(summary)
    print(f"\nFull results written to {RESULTS_PATH}")
    if stopped_early:
        print("NOTE: run stopped early on quota; metrics cover completed questions only.")


if __name__ == "__main__":
    main()
