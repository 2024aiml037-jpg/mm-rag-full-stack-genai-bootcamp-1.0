"""Score saved or live MM-RAG responses using RAGAS."""

import argparse
import asyncio
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
)

from exception.custom_exception import DocumentPortalException
from logger.custom_logger import CustomLogger


HERE = Path(__file__).resolve().parent
THRESHOLDS = {
    "faithfulness": 0.85,
    "answer_relevancy": 0.75,
    "context_precision": 0.80,
    "context_recall": 0.85,
}


def load_cases(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Dataset must be a non-empty JSON array")
    ids = set()
    for case in cases:
        if not isinstance(case, dict) or any(
            not isinstance(case.get(key), str) or not case[key].strip()
            for key in ("id", "question", "reference")
        ):
            raise ValueError("Each case needs a non-blank id, question and reference")
        if case["id"] in ids:
            raise ValueError("Case ids must be unique")
        ids.add(case["id"])
    return cases


def collect_responses(cases: list[dict], args: argparse.Namespace) -> list[dict]:
    if not args.offline:
        from src.generation import MultimodalRAGGenerator

        generator = MultimodalRAGGenerator(
            collection_name=args.collection, max_images=0
        )

    responses = []
    for case in cases:
        if args.offline:
            result = case
        else:
            result = generator.answer_question(
                case["question"], k=args.top_k, include_retrieved_contexts=True
            )
        answer = result.get("answer")
        contexts = result.get("retrieved_contexts")
        if not isinstance(answer, str) or not isinstance(contexts, list) or any(
            not isinstance(context, str) for context in contexts
        ):
            raise ValueError("Each response needs an answer and a list of retrieved contexts")
        responses.append({
            "id": case["id"],
            "user_input": case["question"],
            "reference": case["reference"],
            "response": answer,
            "retrieved_contexts": [context for context in contexts if context.strip()],
        })
    return responses


async def score_responses(responses: list[dict], args: argparse.Namespace) -> list[dict]:
    async with AsyncOpenAI(timeout=60.0) as client:
        llm = llm_factory(args.judge_model, client=client, temperature=0)
        embeddings = embedding_factory("openai", args.embedding_model, client=client)
        metrics = {
            "faithfulness": (Faithfulness(llm), ("response", "retrieved_contexts")),
            "answer_relevancy": (AnswerRelevancy(llm, embeddings), ("response",)),
            "context_precision": (
                ContextPrecisionWithReference(llm), ("reference", "retrieved_contexts")
            ),
            "context_recall": (ContextRecall(llm), ("reference", "retrieved_contexts")),
        }
        rows = []
        for response in responses:
            row = {"id": response["id"]}
            for name, (metric, fields) in metrics.items():
                inputs = {field: response[field] for field in fields}
                if not all(
                    value.strip() if isinstance(value, str) else value
                    for value in inputs.values()
                ):
                    row[name] = None
                    continue
                result = await metric.ascore(user_input=response["user_input"], **inputs)
                value = float(result.value)
                row[name] = value if math.isfinite(value) else None
            rows.append(row)
        return rows


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for name, threshold in THRESHOLDS.items():
        scores = [row[name] for row in rows if row[name] is not None]
        average = mean(scores) if scores else None
        summary[name] = {
            "mean": average,
            "threshold": threshold,
            "scored_cases": len(scores),
            "passed": average is not None and len(scores) == len(rows) and average >= threshold,
        }
    return summary


def write_report(rows: list[dict], args: argparse.Namespace) -> bool:
    summary = summarize(rows)
    passed = all(metric["passed"] for metric in summary.values())
    report = {
        "mode": "offline" if args.offline else "live",
        "dataset": str(args.dataset),
        "judge_model": args.judge_model,
        "embedding_model": args.embedding_model,
        "case_count": len(rows),
        "passed": passed,
        "metrics": summary,
        "cases": rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (args.output / "scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["id", *THRESHOLDS])
        writer.writeheader()
        writer.writerows(rows)
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use saved answers and contexts (no Qdrant)")
    parser.add_argument("--dataset", type=Path, default=HERE / "golden_dataset.json")
    parser.add_argument("--output", type=Path, default=Path("logs/ragas_eval"))
    parser.add_argument("--collection", help="Qdrant collection for live mode")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--judge-model", default="gpt-4.1-mini")
    parser.add_argument("--embedding-model", default="text-embedding-3-small")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    load_dotenv(HERE.parent / ".env")
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY is required even in --offline mode")

    logger = CustomLogger().get_logger(__name__)
    try:
        cases = load_cases(args.dataset)
        rows = asyncio.run(score_responses(collect_responses(cases, args), args))
        passed = write_report(rows, args)
    except Exception as exc:
        error = DocumentPortalException("RAGAS evaluation could not complete", exc)
        logger.error("ragas_evaluation_error", message=error.error_message, error_type=type(exc).__name__)
        return 2

    logger.info("ragas_evaluation_completed", passed=passed, report_dir=str(args.output))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
