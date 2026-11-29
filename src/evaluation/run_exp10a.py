"""
Experiment 10a — Clean DGX Proxy Stack (No Reranker Baseline).

Controlled ablation against Experiment 9:
  - Identical 1,004 structural chunks & metadata from the 22 benchmark documents
    (cloned verbatim from `data/vector_store_exp9` into isolated `data/vector_store_exp10`).
  - Upgraded Embedding Model : `Qwen/embedding-8b` (4096-d, via EMBEDDER_RERANKER_API_KEY)
  - Retrieval Strategy       : Single-stage dense search (`top_k = 15`, NO reranker)
  - Upgraded Generator Model : `Qwen/Qwen3.8-27B` (via DGX_API_KEY)
  - Identical Judge Model    : `google/gemma-4-26B-A4B-it` (5 pure-LLM metrics, 0 embeddings)

Steps (all idempotent & incrementally checkpointed):
  1. `--step index`    : Re-embeds all 1,004 chunks into `data/vector_store_exp10`.
  2. `--step generate` : Retrieves top-15 chunks & generates structured JSON for all 21 queries.
  3. `--step evaluate` : Runs Opik (`AnswerRelevance` + `GEval`) & RAGAS (`F, CP, CR`) with Gemma-4.
  4. `--step all`      : Executes index -> generate -> evaluate end-to-end.

Usage (inside Docker container):
    docker exec rag-app python -m src.evaluation.run_exp10a --step index
    docker exec rag-app python -m src.evaluation.run_exp10a --step generate --limit 1
    docker exec rag-app python -m src.evaluation.run_exp10a --step generate
    docker exec rag-app python -m src.evaluation.run_exp10a --step evaluate
"""

import argparse
import json
import math
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, List

import chromadb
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
from ragas.metrics import context_precision, context_recall, faithfulness
from ragas.run_config import RunConfig

from src.databases.vectorstore.chroma_store import ChromaStore
from src.embeddings.dgx_embedder import DGXEmbedder, EMBED_DGX_LIMITER
from src.evaluation.opik_metrics import OpikMetricsSuite
from src.generation.prompts import build_extraction_prompt
from src.retrieval.retriever import Retriever
from src.schemas.response import FinalOutputSchema
from src.utils.dgx_client import (
    DGXOpikJudgeModel,
    SHARED_DGX_LIMITER,
    _strip_markdown_fences,
    build_dgx_chat_model,
)
from src.utils.logger import get_logger

load_dotenv()
nest_asyncio.apply()
logger = get_logger("exp10a")

EXP_TAG = "Exp10a_qwen38_27b_embed8b_no_rerank"


def _clean_float(val: Any) -> Any:
    if val is None:
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else round(f, 4)
    except Exception:
        return None


def _format_chunk_contexts(context_chunks: List[Dict[str, Any]]) -> List[str]:
    """Matches `evaluate.py` chunk context formatting (document metadata injected once per parent)."""
    chunk_texts: List[str] = []
    seen_docs = set()
    for chunk in context_chunks:
        chunk_id = chunk.get("id", "N/A")
        parent_id = chunk.get("parent_id") or (
            chunk_id.rsplit("_chunk_", 1)[0] if "_chunk_" in chunk_id else chunk_id
        )
        meta = chunk.get("metadata", {}) or {}
        pub_no = meta.get("publication_number") or parent_id
        header_parts = [f"Source ID: {pub_no}"]
        if parent_id not in seen_docs:
            seen_docs.add(parent_id)
            if meta.get("affiliated_institutions"):
                header_parts.append(f"Affiliated Institutions / Assignee: {meta['affiliated_institutions']}")
            if meta.get("abstract") and meta.get("abstract") != "N/A":
                header_parts.append(f"Document Abstract: {meta['abstract']}")
            if meta.get("source") in ("patent", "epo_ops"):
                if meta.get("patent_classifications"):
                    header_parts.append(f"Patent Classifications (IPC/CPC): {meta['patent_classifications']}")
                if meta.get("priority_or_grant_date"):
                    header_parts.append(f"Patent Priority / Grant Date: {meta['priority_or_grant_date']}")
                if meta.get("independent_claims"):
                    header_parts.append(f"Independent Claims Scope:\n{meta['independent_claims']}")
        header_parts.append(chunk["text"])
        chunk_texts.append("\n".join(header_parts))
    return chunk_texts


def step_index(embed_model: str = cfg.DGX_EMBED_MODEL, batch_size: int = 16) -> None:
    """
    Clones all 1,004 clean chunks & metadata verbatim from `data/vector_store_exp9`
    and re-embeds them into isolated `data/vector_store_exp10` using `Qwen/embedding-8b`.
    """
    print("\n============================================================")
    print(f"  EXP 10a — STEP 1: RE-INDEXING WITH {embed_model}")
    print("============================================================")

    src_dir = cfg.DATA_DIR / "vector_store_exp9"
    dst_dir = cfg.VECTOR_STORE_EXP10_DIR

    src_client = chromadb.PersistentClient(path=str(src_dir))
    src_col = src_client.get_collection(name=cfg.COLLECTION_NAME)
    src_data = src_col.get(include=["documents", "metadatas"])

    ids = src_data["ids"]
    docs = src_data["documents"]
    metas = src_data["metadatas"]
    total = len(ids)
    print(f"Loaded {total} clean structural chunks verbatim from {src_dir}.")

    embedder = DGXEmbedder(model_name=embed_model, batch_size=batch_size)
    dst_store = ChromaStore(
        embedder=embedder,
        collection_name=cfg.COLLECTION_NAME,
        persist_dir=str(dst_dir),
    )

    existing_count = dst_store.collection.count()
    if existing_count == total:
        print(f"Target vector store {dst_dir} already has all {existing_count} chunks indexed. Skipping!")
        return

    # Resume-friendly chunk-batch upserting so progress is preserved across any interruption
    existing_ids = set(dst_store.collection.get(include=[])["ids"]) if existing_count > 0 else set()
    pending = [
        {"id": cid, "text": doc, "metadata": meta}
        for cid, doc, meta in zip(ids, docs, metas)
        if cid not in existing_ids
    ]
    print(f"Existing in {dst_dir}: {len(existing_ids)} | Pending to embed: {len(pending)}")

    upsert_batch = batch_size
    for start in range(0, len(pending), upsert_batch):
        chunk_slice = pending[start : start + upsert_batch]
        b_ids = [c["id"] for c in chunk_slice]
        b_texts = [c["text"] for c in chunk_slice]
        b_metas = [dst_store._sanitize_metadata(c["metadata"]) for c in chunk_slice]
        b_vecs = embedder._embed_batch(b_texts)
        dst_store.collection.upsert(
            ids=b_ids,
            embeddings=b_vecs,
            documents=b_texts,
            metadatas=b_metas,
        )
        done = len(existing_ids) + min(start + upsert_batch, len(pending))
        print(f"  [Index] Upserted {done}/{total} chunks into {dst_dir.name} (dim={len(b_vecs[0])})", flush=True)

    final_count = dst_store.collection.count()
    print(
        f"\n[Index Complete] {dst_dir} now holds {final_count}/{total} chunks "
        f"({EMBED_DGX_LIMITER.total_requests} embed requests, ~{EMBED_DGX_LIMITER.total_tokens:,} tokens)."
    )


def _generate_structured(llm: Any, prompt: str) -> FinalOutputSchema:
    """
    Invokes `Qwen/Qwen3.8-27B` with strict FinalOutputSchema validation,
    supporting OpenAI json_schema / json_mode with clean regex JSON fallback.
    """
    schema_hint = (
        "\n\nOUTPUT FORMAT REQUIREMENT:\n"
        "Respond with ONLY a single valid JSON object matching this exact JSON Schema "
        "(no markdown fences, no commentary outside the JSON):\n"
        f"{json.dumps(FinalOutputSchema.model_json_schema(), indent=2)}\n"
    )

    # Attempt 1: Native structured output via LangChain json_schema (vLLM guided decoding)
    try:
        structured = llm.with_structured_output(FinalOutputSchema, method="json_schema")
        res = structured.invoke(prompt)
        if isinstance(res, FinalOutputSchema):
            return res
        return FinalOutputSchema.model_validate(res)
    except Exception as exc1:
        logger.warning(f"json_schema structured output failed ({exc1}); falling back to prompt-guided JSON...")

    # Attempt 2: Direct completion with explicit JSON schema appended + robust extraction
    raw_msg = llm.invoke(prompt + schema_hint)
    raw = _strip_markdown_fences(str(raw_msg.content))
    try:
        return FinalOutputSchema.model_validate_json(raw)
    except Exception:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return FinalOutputSchema.model_validate_json(match.group(0))
        raise


def step_generate(
    csv_path: str,
    embed_model: str = cfg.DGX_EMBED_MODEL,
    gen_model: str = cfg.DGX_GENERATOR_MODEL,
    limit: int = 0,
) -> Path:
    print("\n============================================================")
    print(f"  EXP 10a — STEP 2: GENERATION (Generator: {gen_model}, Embedder: {embed_model})")
    print("  Retrieval: Single-stage dense top_k=15 (NO reranker)")
    print("============================================================")

    df = pd.read_csv(csv_path)
    eval_dir = cfg.DATA_DIR / "evaluation"
    ckpt_path = eval_dir / f"checkpoint_{EXP_TAG}.json"

    processed: List[Dict[str, Any]] = []
    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            processed = json.load(f)
        print(f"Loaded {len(processed)} existing Exp 10a answers from {ckpt_path.name}.")

    done_map = {item["question"]: item for item in processed}

    rows = [
        (idx, str(row["question"]), str(row["ground_truth"]))
        for idx, row in df.iterrows()
        if str(row["question"]).strip() not in ("", "nan")
    ]
    if limit > 0:
        rows = rows[:limit]
        print(f"Running generation on first {len(rows)} query(ies)...")

    pending = [(idx, q, gt) for idx, q, gt in rows if q not in done_map]
    if not pending:
        print("All requested Exp 10a queries are already generated!")
        return ckpt_path

    embedder = DGXEmbedder(model_name=embed_model, batch_size=16)
    store = ChromaStore(
        embedder=embedder,
        collection_name=cfg.COLLECTION_NAME,
        persist_dir=str(cfg.VECTOR_STORE_EXP10_DIR),
    )
    if store.collection.count() == 0:
        raise RuntimeError(
            f"Vector store {cfg.VECTOR_STORE_EXP10_DIR} is empty! Run `--step index` first."
        )
    retriever = Retriever(vector_store=store)

    # Disable Qwen3.8 thinking mode for deterministic structured JSON extraction
    # (prevents greedy-decoding reasoning loops and saves ~7x completion tokens)
    gen_llm = build_dgx_chat_model(
        model_name=gen_model,
        temperature=0.0,
        timeout=240.0,
        max_tokens=4096,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )

    total = len(rows)
    for idx, q, gt in pending:
        print(f"\n  [Gen {idx + 1:02d}/{total}] {q[:75]}...", flush=True)
        chunks = retriever.retrieve(query=q, top_k=cfg.TOP_K_DEFAULT)
        prompt = build_extraction_prompt(query=q, context_chunks=chunks)

        structured_resp = _generate_structured(gen_llm, prompt)
        json_answer = structured_resp.model_dump_json(indent=2)
        chunk_texts = _format_chunk_contexts(chunks)

        print(
            f"    -> Doc: {structured_resp.source_document_id} | "
            f"Findings: {len(structured_resp.perception_findings)} | "
            f"SimTools: {structured_resp.perception_findings[0].simulation_tools_or_solvers if structured_resp.perception_findings else 'N/A'}",
            flush=True,
        )

        record = {
            "question": q,
            "answer": json_answer,
            "contexts": chunk_texts,
            "ground_truth": gt,
            "generator_model": gen_model,
            "embed_model": embed_model,
        }
        done_map[q] = record
        ordered = [done_map[rq] for _, rq, _ in rows if rq in done_map]
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(ordered, f, indent=2)

    print(
        f"\n[Generation Complete] Saved {len(done_map)} answers to {ckpt_path}\n"
        f"  Chat Proxy Usage : {SHARED_DGX_LIMITER.total_requests} reqs | ~{SHARED_DGX_LIMITER.total_tokens:,} tok\n"
        f"  Embed Proxy Usage: {EMBED_DGX_LIMITER.total_requests} reqs | ~{EMBED_DGX_LIMITER.total_tokens:,} tok"
    )
    return ckpt_path


def step_evaluate(
    judge_model_name: str = cfg.DGX_JUDGE_MODEL,
    limit: int = 0,
) -> None:
    eval_dir = cfg.DATA_DIR / "evaluation"
    gen_ckpt = eval_dir / f"checkpoint_{EXP_TAG}.json"
    if not gen_ckpt.exists():
        raise FileNotFoundError(f"Exp 10a generation checkpoint not found: {gen_ckpt}")

    with open(gen_ckpt, "r", encoding="utf-8") as f:
        samples = json.load(f)
    if limit > 0:
        samples = samples[:limit]

    opik_ckpt = eval_dir / f"checkpoint_{EXP_TAG}_gemma4_opik.json"
    ragas_ckpt = eval_dir / f"checkpoint_{EXP_TAG}_gemma4_ragas.json"
    opik_csv = eval_dir / f"opik_results_{EXP_TAG}_gemma4_judge.csv"
    ragas_csv = eval_dir / f"ragas_results_{EXP_TAG}_gemma4_judge.csv"
    combined_csv = eval_dir / f"ragas_opik_combined_{EXP_TAG}_gemma4_judge.csv"

    # --- Phase A: Opik ---
    print("\n============================================================")
    print(f"  EXP 10a — STEP 3A: OPIK EVALUATION (Judge: {judge_model_name})")
    print("============================================================")
    opik_records: List[Dict[str, Any]] = []
    if opik_ckpt.exists():
        with open(opik_ckpt, "r", encoding="utf-8") as f:
            opik_records = json.load(f)
    opik_map = {
        r["question"]: r
        for r in opik_records
        if r.get("opik_answer_relevance") is not None and r.get("opik_geval_relevancy") is not None
    }

    opik_judge = DGXOpikJudgeModel(model_name=judge_model_name, temperature=0.0, timeout=180.0)
    suite = OpikMetricsSuite(judge_model=opik_judge)

    for idx, item in enumerate(samples, start=1):
        q = item["question"]
        if q in opik_map:
            r = opik_map[q]
            print(f"  [Opik {idx:02d}/{len(samples)}] SKIP (cached) | AR={r['opik_answer_relevance']} GEval={r['opik_geval_relevancy']}")
            continue
        print(f"  [Opik {idx:02d}/{len(samples)}] Scoring: {q[:70]}...", flush=True)
        scores = suite.evaluate_sample(
            question=q,
            answer=item["answer"],
            contexts=item["contexts"],
            ground_truth=item["ground_truth"],
        )
        print(f"    -> AnswerRelevance={scores['opik_answer_relevance']} | GEval={scores['opik_geval_relevancy']}", flush=True)
        opik_map[q] = {
            "question": q,
            "ground_truth": item["ground_truth"],
            "answer": item["answer"],
            "judge_model": judge_model_name,
            "opik_answer_relevance": scores["opik_answer_relevance"],
            "opik_answer_relevance_reason": scores["opik_answer_relevance_reason"],
            "opik_geval_relevancy": scores["opik_geval_relevancy"],
            "opik_geval_reason": scores["opik_geval_reason"],
        }
        ordered_opik = [opik_map[s["question"]] for s in samples if s["question"] in opik_map]
        with open(opik_ckpt, "w", encoding="utf-8") as f:
            json.dump(ordered_opik, f, indent=2)

    odf = pd.DataFrame([opik_map[s["question"]] for s in samples if s["question"] in opik_map])
    odf.to_csv(opik_csv, index=False)
    print(
        f"\n[Opik Complete] Mean AnswerRelevance = {odf['opik_answer_relevance'].dropna().mean():.4f} | "
        f"Mean GEval = {odf['opik_geval_relevancy'].dropna().mean():.4f}"
    )

    # --- Phase B: RAGAS (3 pure-LLM metrics, max_tokens=6144) ---
    print("\n============================================================")
    print(f"  EXP 10a — STEP 3B: RAGAS EVALUATION (Judge: {judge_model_name})")
    print("============================================================")
    ragas_records: List[Dict[str, Any]] = []
    if ragas_ckpt.exists():
        with open(ragas_ckpt, "r", encoding="utf-8") as f:
            ragas_records = json.load(f)
    ragas_map = {r["question"]: r for r in ragas_records}

    metric_cols = ["faithfulness", "context_precision", "context_recall"]
    metric_objs = {
        "faithfulness": faithfulness,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }
    judge_llm = build_dgx_chat_model(
        model_name=judge_model_name,
        temperature=0.0,
        timeout=240.0,
        max_tokens=6144,
    )
    run_config = RunConfig(timeout=600, max_retries=2, max_workers=1)

    for idx, item in enumerate(samples, start=1):
        q = item["question"]
        existing = ragas_map.get(q)
        missing = [c for c in metric_cols if existing is None or existing.get(c) is None]
        if not missing:
            print(
                f"  [RAGAS {idx:02d}/{len(samples)}] SKIP (complete) | "
                f"F={existing['faithfulness']} CP={existing['context_precision']} CR={existing['context_recall']}"
            )
            continue
        print(f"\n  [RAGAS {idx:02d}/{len(samples)}] Scoring {missing}: {q[:65]}...", flush=True)
        ds = Dataset.from_dict(
            {
                "question": [q],
                "answer": [item["answer"]],
                "contexts": [item["contexts"]],
                "ground_truth": [item["ground_truth"]],
            }
        )
        res = evaluate(
            dataset=ds,
            metrics=[metric_objs[c] for c in missing],
            llm=judge_llm,
            run_config=run_config,
            raise_exceptions=False,
        )
        row_df = res.to_pandas().iloc[0]
        rec = existing if existing is not None else {
            "question": q,
            "ground_truth": item["ground_truth"],
            "answer": item["answer"],
            "judge_model": judge_model_name,
            "faithfulness": None,
            "context_precision": None,
            "context_recall": None,
        }
        for c in missing:
            rec[c] = _clean_float(row_df.get(c))
        print(
            f"    -> Faithfulness={rec['faithfulness']} | CtxPrec={rec['context_precision']} | CtxRec={rec['context_recall']}",
            flush=True,
        )
        ragas_map[q] = rec
        ordered_ragas = [ragas_map[s["question"]] for s in samples if s["question"] in ragas_map]
        with open(ragas_ckpt, "w", encoding="utf-8") as f:
            json.dump(ordered_ragas, f, indent=2)

    rdf = pd.DataFrame([ragas_map[s["question"]] for s in samples if s["question"] in ragas_map])
    rdf.to_csv(ragas_csv, index=False)

    print("\n[RAGAS Complete] Mean Scores:")
    for c in metric_cols:
        valid = rdf[c].dropna()
        print(f"  - {c:20s}: {valid.mean():.4f} ({len(valid)}/{len(rdf)} valid)")

    merged = pd.merge(
        rdf[["question", "judge_model", "faithfulness", "context_precision", "context_recall"]],
        odf[["question", "opik_answer_relevance", "opik_geval_relevancy", "opik_answer_relevance_reason", "opik_geval_reason"]],
        on="question",
        how="outer",
    )
    merged.to_csv(combined_csv, index=False)
    print(f"\nCombined Exp 10a table saved to: {combined_csv}")
    print(
        f"Total Chat Proxy Usage: {SHARED_DGX_LIMITER.total_requests} reqs | "
        f"~{SHARED_DGX_LIMITER.total_tokens:,} tokens"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 10a runner (Qwen3.8-27B + Qwen/embedding-8b, no reranker).")
    parser.add_argument("--step", choices=["index", "generate", "evaluate", "all"], default="all")
    parser.add_argument("--csv", type=str, default="data/evaluation/ground_truth.csv")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.step in ("index", "all"):
        step_index(batch_size=args.batch_size)
    if args.step in ("generate", "all"):
        step_generate(csv_path=args.csv, limit=args.limit)
    if args.step in ("evaluate", "all"):
        step_evaluate(limit=args.limit)


if __name__ == "__main__":
    main()
