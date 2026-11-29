"""
Experiment 9 Evaluation Runner via TH OWL DGX LLM Proxy (Judge: google/gemma-4-26B-A4B-it).

Evaluates the 21 pre-generated Experiment 9 outputs (`qwen2.5:72b` generator,
saved in `data/evaluation/checkpoint_Exp9_all21_backup.json`) using 5 pure-LLM
metrics (ZERO embedding models required — no `nomic-embed-text` used):
  1. Opik `AnswerRelevance` (replaces RAGAS's JSON-penalizing embedding metric)
  2. Opik `GEval` (Chain-of-Thought Tech Scouting Rubric)
  3. RAGAS `faithfulness`
  4. RAGAS `context_precision`
  5. RAGAS `context_recall`

Key design choices for the DGX proxy's observed 10 RPM / 60,000 TPM limits:
  - Uses `RateLimitedChatOpenAI` with a strict 63-second sliding-window limiter
    (<= 9 RPM, <= 48,000 TPM, 6.5s min spacing) + automatic 429 exponential backoff.
  - Evaluates query-by-query with immediate incremental JSON checkpointing so no
    progress is ever lost on interruption.
  - Never overwrites Exp 1–8 files or the Exp 9 generation checkpoint.

Usage (inside Docker container):
    docker exec -it rag-app python -m src.evaluation.evaluate_exp9_dgx --mode both
"""

import argparse
import json
import math
import sys
import types
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv

# --- RAGAS IMPORT BUG FIX ---
mock_vertex = types.ModuleType("langchain_community.chat_models.vertexai")
mock_vertex.ChatVertexAI = None
sys.modules["langchain_community.chat_models.vertexai"] = mock_vertex
# ----------------------------

import nest_asyncio
import src.config as cfg
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.run_config import RunConfig

from src.evaluation.opik_metrics import OpikMetricsSuite
from src.utils.dgx_client import (
    DGXOpikJudgeModel,
    SHARED_DGX_LIMITER,
    build_dgx_chat_model,
)
from src.utils.logger import get_logger

load_dotenv()
nest_asyncio.apply()
logger = get_logger("exp9_dgx_eval")


def _clean_float(val: Any) -> Any:
    if val is None:
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else round(f, 4)
    except Exception:
        return None


def _run_opik_phase(
    samples: List[Dict[str, Any]],
    checkpoint_path: Path,
    csv_path: Path,
    judge_model_name: str,
) -> pd.DataFrame:
    print("\n============================================================")
    print(f"  PHASE A: OPIK EVALUATION (Judge: {judge_model_name})")
    print("  Metrics: AnswerRelevance + GEval (LLM-only, 0 embeddings)")
    print("============================================================")

    results: List[Dict[str, Any]] = []
    if checkpoint_path.exists():
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        print(f"Loaded {len(results)} existing Opik records from {checkpoint_path.name}.")

    scored_map = {
        r["question"]: r
        for r in results
        if r.get("opik_answer_relevance") is not None
        and r.get("opik_geval_relevancy") is not None
    }
    results = list(scored_map.values())

    judge_model = DGXOpikJudgeModel(
        model_name=judge_model_name,
        temperature=0.0,
        timeout=180.0,
    )
    metrics_suite = OpikMetricsSuite(judge_model=judge_model)

    total = len(samples)
    for idx, item in enumerate(samples, start=1):
        q = item["question"]
        if q in scored_map:
            r = scored_map[q]
            print(
                f"  [Opik {idx:02d}/{total}] SKIP (cached) | "
                f"AR={r['opik_answer_relevance']} | GEval={r['opik_geval_relevancy']}"
            )
            continue

        print(f"  [Opik {idx:02d}/{total}] Scoring: {q[:70]}...")
        scores = metrics_suite.evaluate_sample(
            question=q,
            answer=item["answer"],
            contexts=item["contexts"],
            ground_truth=item["ground_truth"],
        )
        print(
            f"    -> AnswerRelevance={scores['opik_answer_relevance']} | "
            f"GEval={scores['opik_geval_relevancy']}"
        )

        record = {
            "question": q,
            "ground_truth": item["ground_truth"],
            "answer": item["answer"],
            "judge_model": judge_model_name,
            "opik_answer_relevance": scores["opik_answer_relevance"],
            "opik_answer_relevance_reason": scores["opik_answer_relevance_reason"],
            "opik_geval_relevancy": scores["opik_geval_relevancy"],
            "opik_geval_reason": scores["opik_geval_reason"],
        }
        results.append(record)
        scored_map[q] = record

        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    ordered = [scored_map[s["question"]] for s in samples if s["question"] in scored_map]
    df = pd.DataFrame(ordered)
    df.to_csv(csv_path, index=False)

    mean_ar = df["opik_answer_relevance"].dropna().mean()
    mean_geval = df["opik_geval_relevancy"].dropna().mean()
    print(f"\n[Opik Complete] Mean AnswerRelevance = {mean_ar:.4f} | Mean GEval = {mean_geval:.4f}")
    print(f"Saved: {csv_path}")
    return df


def _run_ragas_phase(
    samples: List[Dict[str, Any]],
    checkpoint_path: Path,
    csv_path: Path,
    judge_model_name: str,
) -> pd.DataFrame:
    print("\n============================================================")
    print(f"  PHASE B: RAGAS EVALUATION (Judge: {judge_model_name})")
    print("  Metrics: faithfulness, context_precision, context_recall (LLM-only, 0 embeddings)")
    print("============================================================")

    results: List[Dict[str, Any]] = []
    if checkpoint_path.exists():
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        print(f"Loaded {len(results)} existing RAGAS records from {checkpoint_path.name}.")

    metric_cols = ["faithfulness", "context_precision", "context_recall"]
    metric_objs = {
        "faithfulness": faithfulness,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }
    # Preserve existing partial or complete records (stripping legacy answer_relevancy)
    record_map: Dict[str, Dict[str, Any]] = {}
    for r in results:
        r.pop("answer_relevancy", None)
        record_map[r["question"]] = r

    judge_llm = build_dgx_chat_model(
        model_name=judge_model_name,
        temperature=0.0,
        timeout=240.0,
        max_tokens=6144,
    )

    run_config = RunConfig(timeout=600, max_retries=2, max_workers=1)

    total = len(samples)
    for idx, item in enumerate(samples, start=1):
        q = item["question"]
        existing = record_map.get(q)
        missing_cols = [
            col for col in metric_cols
            if existing is None or existing.get(col) is None
        ]

        if not missing_cols:
            print(
                f"  [RAGAS {idx:02d}/{total}] SKIP (complete) | "
                f"F={existing['faithfulness']} CP={existing['context_precision']} CR={existing['context_recall']}"
            )
            continue

        print(f"\n  [RAGAS {idx:02d}/{total}] Scoring missing {missing_cols}: {q[:65]}...")
        single_ds = Dataset.from_dict(
            {
                "question": [q],
                "answer": [item["answer"]],
                "contexts": [item["contexts"]],
                "ground_truth": [item["ground_truth"]],
            }
        )
        run_metrics = [metric_objs[col] for col in missing_cols]
        res = evaluate(
            dataset=single_ds,
            metrics=run_metrics,
            llm=judge_llm,
            run_config=run_config,
            raise_exceptions=False,
        )
        row_df = res.to_pandas().iloc[0]

        record = existing if existing is not None else {
            "question": q,
            "ground_truth": item["ground_truth"],
            "answer": item["answer"],
            "judge_model": judge_model_name,
            "faithfulness": None,
            "context_precision": None,
            "context_recall": None,
        }
        for col in missing_cols:
            record[col] = _clean_float(row_df.get(col))

        print(
            f"    -> Faithfulness={record['faithfulness']} | "
            f"CtxPrec={record['context_precision']} | "
            f"CtxRec={record['context_recall']}"
        )

        record_map[q] = record
        ordered_ckpt = [record_map[s["question"]] for s in samples if s["question"] in record_map]
        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(ordered_ckpt, f, indent=2)

    ordered = [record_map[s["question"]] for s in samples if s["question"] in record_map]
    df = pd.DataFrame(ordered)
    df.to_csv(csv_path, index=False)

    print("\n[RAGAS Complete] Mean Scores:")
    for col in metric_cols:
        valid = df[col].dropna()
        print(f"  - {col:20s}: {valid.mean():.4f} ({len(valid)}/{len(df)} valid)")
    print(f"Saved: {csv_path}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Exp9 saved 21-query outputs via TH OWL DGX proxy (Gemma-4 judge, LLM-only)."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="data/evaluation/checkpoint_Exp9_all21_backup.json",
        help="Path to the 21-query Experiment 9 generation checkpoint JSON.",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=cfg.DGX_JUDGE_MODEL,
        help="DGX proxy model ID for LLM-as-a-Judge.",
    )
    parser.add_argument(
        "--mode",
        choices=["opik", "ragas", "both"],
        default="both",
        help="Which evaluation suite(s) to execute.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on number of queries to evaluate (e.g., 1 for smoke test).",
    )
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Generation checkpoint not found: {ckpt_path}")

    with open(ckpt_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    if args.limit > 0:
        samples = samples[: args.limit]
        print(f"Running SMOKE TEST on first {len(samples)} query(ies)...")
    else:
        print(f"Loaded all {len(samples)} queries from {ckpt_path}.")

    eval_dir = cfg.DATA_DIR / "evaluation"
    opik_ckpt = eval_dir / "checkpoint_Exp9_gemma4_opik.json"
    ragas_ckpt = eval_dir / "checkpoint_Exp9_gemma4_ragas.json"
    opik_csv = eval_dir / "opik_results_Exp9_gemma4_judge.csv"
    ragas_csv = eval_dir / "ragas_results_Exp9_gemma4_judge.csv"
    combined_csv = eval_dir / "ragas_opik_combined_Exp9_gemma4_judge.csv"

    if args.mode in ("opik", "both"):
        _run_opik_phase(samples, opik_ckpt, opik_csv, args.judge_model)

    if args.mode in ("ragas", "both"):
        _run_ragas_phase(samples, ragas_ckpt, ragas_csv, args.judge_model)

    if opik_csv.exists() and ragas_csv.exists():
        odf = pd.read_csv(opik_csv)
        rdf = pd.read_csv(ragas_csv)
        merged = pd.merge(
            rdf[["question", "judge_model", "faithfulness", "context_precision", "context_recall"]],
            odf[["question", "opik_answer_relevance", "opik_geval_relevancy", "opik_answer_relevance_reason", "opik_geval_reason"]],
            on="question",
            how="outer",
        )
        merged.to_csv(combined_csv, index=False)
        print(f"\nCombined RAGAS + Opik table saved to: {combined_csv}")

    print(
        f"\nDGX Proxy Usage Summary: {SHARED_DGX_LIMITER.total_requests} requests | "
        f"~{SHARED_DGX_LIMITER.total_tokens:,} total tokens"
    )


if __name__ == "__main__":
    main()
