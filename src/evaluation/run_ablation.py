"""
Controlled Ablation Study — Naive RAG vs. Advanced RAG & Chunking Parameters.

Justifies two core architectural choices under Section 6.4 (Ablation Study):
  1. Advanced RAG (pre-chunking cleaning + Markdown structural headers + deduplicated
     document metadata/claims injection) vs. Naive RAG (raw fixed-length splitting, no
     cleaning, no header structure, no metadata/claims injection).
  2. Chunking window parameters:
       - `naive_2500_0`  : Naive RAG baseline (raw text, 2500 chars, 0 overlap, no metadata injection)
       - `adv_2500_0`    : Advanced RAG with 0 overlap (isolates the 250-char overlap)
       - `adv_1000_100`  : Advanced RAG with smaller chunks (1000 chars, 100 overlap; isolates chunk size)
       - `adv_2500_250`  : Our chosen Experiment 10a config (loaded verbatim on the exact same 6 queries)

Evaluation subset: Balanced stratified 6-query slice covering 100% of the 6 perception domains
with an exact 50/50 modality split (3 academic papers + 3 commercial patents):
  - Q02 (Sensor Model Validation — Paper : 10.1109/OJITS.2025.3554452)
  - Q07 (Sim2Real                — Patent: EP 3 410 404 B1)
  - Q11 (Virtual Homologation    — Patent: US 2025/0377264 A1)
  - Q13 (Neural Rendering        — Paper : 10.1109/CVPR52734.2025.01119)
  - Q18 (World Models            — Paper : 10.1109/ICCV51701.2025.02659)
  - Q21 (Driver Monitoring       — Patent: US 2026/0052315 A1)

All runs are strictly isolated under `data/ablation_exp10/` and NEVER modify
`data/vector_store_exp10/`, `data/vector_store_exp9/`, `data/automated_ingestion_test/`,
or any Experiment 1–10a output files.

Usage (inside Docker container):
    docker exec rag-app python -m src.evaluation.run_ablation --step all
"""

import argparse
import csv
import json
import math
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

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
from src.generation.llm_client import GenerationPipeline
from src.generation.prompts import build_extraction_prompt
from src.processing.chunker import StructuralChunker
from src.processing.standardizer import DocumentStandardizer
from src.retrieval.retriever import Retriever
from src.schemas.document import DocumentSchema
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
logger = get_logger("ablation_exp10")

ABLATION_DIR = cfg.DATA_DIR / "ablation_exp10"
# 1-based indices into ground_truth.csv / checkpoint_Exp10a (1 per domain: 3 papers + 3 patents)
STRATIFIED_Q_INDICES = [2, 7, 11, 13, 18, 21]
EXPECTED_DOC_IDS = {
    2: ("10.1109/OJITS.2025.3554452", False),
    7: ("EP 3 410 404 B1", True),
    11: ("US 2025/0377264 A1", True),
    13: ("10.1109/CVPR52734.2025.01119", False),
    18: ("10.1109/ICCV51701.2025.02659", False),
    21: ("US 2026/0052315 A1", True),
}

VARIANTS = {
    "naive_2500_0": {
        "label": "Naive RAG (2500 / 0, Raw Text)",
        "mode": "naive",
        "chunk_size": 2500,
        "chunk_overlap": 0,
    },
    "adv_2500_0": {
        "label": "Advanced RAG — No Overlap (2500 / 0)",
        "mode": "advanced",
        "chunk_size": 2500,
        "chunk_overlap": 0,
    },
    "adv_1000_100": {
        "label": "Advanced RAG — Smaller Chunks (1000 / 100)",
        "mode": "advanced",
        "chunk_size": 1000,
        "chunk_overlap": 100,
    },
}

LIST_FIELDS = [
    "core_technologies_and_buzzwords",
    "evaluated_kpis",
    "simulation_tools_or_solvers",
    "sensor_types",
    "hardware_target_or_deployment_platform",
    "weather_and_environmental_parameters",
]


def _norm_id(raw: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (raw or "").upper())


def _clean_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else round(f, 4)
    except Exception:
        return None


def _is_populated(vals: Any) -> bool:
    if not vals:
        return False
    bad = {
        "none", "n/a", "not explicitly mentioned",
        "not explicitly mentioned in the provided context", "unknown", "",
    }
    return any(str(v).strip().lower() not in bad for v in vals if str(v).strip())


def _load_22_manual_standardized_docs() -> List[Dict[str, Any]]:
    """
    Loads the exact 22 manually curated documents using DocumentStandardizer
    (writing extracted texts ONLY into an isolated temp folder so data/processed_exp9 is untouched).
    """
    manual_dir = cfg.DATA_DIR / "manual_docs"
    tmp_text_dir = ABLATION_DIR / "tmp_texts"
    tmp_text_dir.mkdir(parents=True, exist_ok=True)
    orig_text_dir = cfg.EXTRACTED_TEXT_DIR
    cfg.EXTRACTED_TEXT_DIR = tmp_text_dir

    documents: List[DocumentSchema] = []
    for sub, src_tag in [("papers", "arxiv"), ("patents", "patent")]:
        folder = manual_dir / sub
        for pdf_path in sorted(folder.glob("*.pdf")):
            doc_id = pdf_path.stem
            documents.append(
                DocumentSchema(
                    source=src_tag,
                    id=doc_id,
                    title=doc_id.replace("_", " ").title(),
                    authors=["Manual Upload"],
                    abstract="[No abstract provided. See full text.]",
                    published_date="Unknown",
                    local_path=str(pdf_path.absolute()),
                )
            )

    standardizer = DocumentStandardizer(use_full_text=True)
    std_docs = standardizer.process(documents)
    cfg.EXTRACTED_TEXT_DIR = orig_text_dir
    return std_docs


def _chunk_naive(std_docs: List[Dict[str, Any]], chunk_size: int = 2500, chunk_overlap: int = 0) -> List[Dict[str, Any]]:
    """
    Naive RAG chunker: takes raw PDF text (stripping injected Markdown '#' markers and
    standardized preamble), applies plain RecursiveCharacterTextSplitter with NO pre-chunking
    cleaning, NO header boundaries, NO parent qualification, and NO document-level metadata
    injection (only minimal filename/source stored).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: List[Dict[str, Any]] = []
    for doc in std_docs:
        raw_text = doc["text"]
        if "\nFull Text:\n" in raw_text:
            raw_text = raw_text.split("\nFull Text:\n", 1)[1]
        # Strip injected Markdown '#' headers so Naive RAG sees plain raw PDF text
        plain_text = re.sub(r"(?m)^#+\s+", "", raw_text).strip()
        splits = splitter.split_text(plain_text)
        base_meta = {
            "source": doc["metadata"].get("source", ""),
            "title": doc["metadata"].get("title", doc["id"]),
            "parent_id": doc["id"],
        }
        for idx, text_part in enumerate(splits):
            chunks.append(
                {
                    "id": f"{doc['id']}_naive_{idx}",
                    "parent_id": doc["id"],
                    "text": text_part,
                    "metadata": {**base_meta, "chunk_index": idx},
                }
            )
    return chunks


def _build_naive_prompt(query: str, context_chunks: List[Dict[str, Any]]) -> str:
    """
    Naive RAG prompt: feeds ONLY the raw retrieved text chunks (no deduplicated Abstract,
    Affiliations, IPC/CPC classifications, or Independent Claims Scope headers), using the
    same extraction instructions so the schema comparison is strictly controlled.
    """
    blocks = []
    for i, chunk in enumerate(context_chunks, start=1):
        blocks.append(f"--- [Context Chunk {i}] ---\nContent:\n{chunk.get('text', '')}")
    context_str = "\n\n".join(blocks)

    return (
        "You are an expert AI perception tech scout. Extract exact technical entities from the provided context.\n\n"
        "CRITICAL RULES:\n"
        "1. DO NOT invent filler text or hallucinate entities not supported by the context.\n"
        "2. Focus on the primary target document that directly answers the User Query and populate all schema fields strictly from the provided chunks.\n"
        "3. Only if a list field is completely unmentioned across all chunks, output [\"None\"].\n"
        "4. If the primary document is an academic paper, DO NOT generate a `patent_metadata` object (leave it null/None).\n"
        "5. If the primary document is a patent, populate `patent_metadata` from the provided chunks if present.\n\n"
        f"User Query:\n{query}\n\n"
        f"Context:\n{context_str}\n"
    )


def _format_contexts_for_ragas(chunks: List[Dict[str, Any]], mode: str) -> List[str]:
    if mode == "naive":
        return [c.get("text", "") for c in chunks]
    chunk_texts: List[str] = []
    seen_docs = set()
    for chunk in chunks:
        cid = chunk.get("id", "N/A")
        pid = chunk.get("parent_id") or (cid.rsplit("_chunk_", 1)[0] if "_chunk_" in cid else cid)
        meta = chunk.get("metadata", {}) or {}
        pub_no = meta.get("publication_number") or pid
        header_parts = [f"Source ID: {pub_no}"]
        if pid not in seen_docs:
            seen_docs.add(pid)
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


def _generate_with_prompt(llm: Any, prompt: str) -> FinalOutputSchema:
    schema_hint = (
        "\n\nOUTPUT FORMAT REQUIREMENT:\n"
        "Respond with ONLY a single valid JSON object matching this exact JSON Schema "
        "(no markdown fences, no commentary outside the JSON):\n"
        f"{json.dumps(FinalOutputSchema.model_json_schema(), indent=2)}\n"
    )
    try:
        structured = llm.with_structured_output(FinalOutputSchema, method="json_schema")
        res = structured.invoke(prompt)
        if isinstance(res, FinalOutputSchema):
            return res
        return FinalOutputSchema.model_validate(res)
    except Exception as exc:
        logger.warning(f"json_schema failed ({exc}); falling back to prompt-guided JSON...")
        raw_msg = llm.invoke(prompt + schema_hint)
        raw = _strip_markdown_fences(str(raw_msg.content))
        try:
            return FinalOutputSchema.model_validate_json(raw)
        except Exception:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                return FinalOutputSchema.model_validate_json(match.group(0))
            raise


def _load_stratified_queries() -> List[Dict[str, Any]]:
    with open("data/evaluation/checkpoint_Exp10a_qwen38_27b_embed8b_no_rerank.json", "r", encoding="utf-8") as f:
        exp10_data = json.load(f)
    selected = []
    for q_idx in STRATIFIED_Q_INDICES:
        item = exp10_data[q_idx - 1]
        exp_id, is_pat = EXPECTED_DOC_IDS[q_idx]
        selected.append(
            {
                "q_idx": q_idx,
                "question": item["question"],
                "ground_truth": item["ground_truth"],
                "expected_doc_id": exp_id,
                "is_patent": is_pat,
            }
        )
    return selected


def step_index(variant_names: List[str], batch_size: int = 16) -> None:
    ABLATION_DIR.mkdir(parents=True, exist_ok=True)
    chunk_counts_path = ABLATION_DIR / "chunk_counts.json"
    chunk_counts = json.loads(chunk_counts_path.read_text(encoding="utf-8")) if chunk_counts_path.exists() else {}

    # Check which variants still need indexing before spending time running DocumentStandardizer
    embedder = DGXEmbedder(model_name=cfg.DGX_EMBED_MODEL, batch_size=batch_size)
    std_docs: Optional[List[Dict[str, Any]]] = None

    for vname in variant_names:
        vcfg = VARIANTS[vname]
        vs_dir = ABLATION_DIR / "vector_stores" / vname
        col_name = f"ablation_{vname}"
        store = ChromaStore(embedder=embedder, collection_name=col_name, persist_dir=str(vs_dir))

        if vname in chunk_counts and store.collection.count() == chunk_counts[vname] and chunk_counts[vname] > 0:
            print(f"[Index] {vname} already complete ({store.collection.count()} chunks). Skipping!")
            continue

        if std_docs is None:
            print("Standardizing 22 manual benchmark PDFs once in memory...")
            std_docs = _load_22_manual_standardized_docs()

        print(f"\n============================================================")
        print(f"  ABLATION INDEX: {vname} — {vcfg['label']}")
        print(f"============================================================")
        if vcfg["mode"] == "naive":
            chunks = _chunk_naive(std_docs, chunk_size=vcfg["chunk_size"], chunk_overlap=vcfg["chunk_overlap"])
        else:
            chunker = StructuralChunker(chunk_size=vcfg["chunk_size"], chunk_overlap=vcfg["chunk_overlap"])
            chunks = chunker.chunk(std_docs)

        total = len(chunks)
        chunk_counts[vname] = total
        chunk_counts_path.write_text(json.dumps(chunk_counts, indent=2), encoding="utf-8")

        existing_ids = set(store.collection.get(include=[])["ids"]) if store.collection.count() > 0 else set()
        pending = [c for c in chunks if c["id"] not in existing_ids]
        print(f"  Total chunks: {total} | Already indexed: {len(existing_ids)} | Pending: {len(pending)}", flush=True)

        for start in range(0, len(pending), batch_size):
            sl = pending[start : start + batch_size]
            b_ids = [c["id"] for c in sl]
            b_texts = [c["text"] for c in sl]
            b_metas = [store._sanitize_metadata(c["metadata"]) for c in sl]
            b_vecs = embedder._embed_batch(b_texts)
            store.collection.upsert(ids=b_ids, embeddings=b_vecs, documents=b_texts, metadatas=b_metas)
            done = len(existing_ids) + min(start + batch_size, len(pending))
            print(f"  [{vname}] Upserted {done}/{total} chunks...", flush=True)

        print(f"  [{vname}] Index complete ({store.collection.count()}/{total} chunks).", flush=True)


def step_generate(variant_names: List[str]) -> None:
    queries = _load_stratified_queries()
    embedder = DGXEmbedder(model_name=cfg.DGX_EMBED_MODEL, batch_size=16)
    gen_llm = build_dgx_chat_model(
        model_name=cfg.DGX_GENERATOR_MODEL,
        temperature=0.0,
        timeout=240.0,
        max_tokens=4096,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )

    for vname in variant_names:
        vcfg = VARIANTS[vname]
        ckpt_path = ABLATION_DIR / f"checkpoint_{vname}_gen.json"
        records: List[Dict[str, Any]] = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else []
        done_q = {r["question"]: r for r in records}

        vs_dir = ABLATION_DIR / "vector_stores" / vname
        store = ChromaStore(embedder=embedder, collection_name=f"ablation_{vname}", persist_dir=str(vs_dir))
        retriever = Retriever(vector_store=store)

        print(f"\n============================================================")
        print(f"  ABLATION GENERATE: {vname} — {vcfg['label']}")
        print(f"============================================================")

        for item in queries:
            q = item["question"]
            if q in done_q:
                print(f"  [Gen Q{item['q_idx']:02d}] SKIP (cached)")
                continue

            print(f"  [Gen Q{item['q_idx']:02d}] {q[:70]}...", flush=True)
            chunks = retriever.retrieve(query=q, top_k=cfg.TOP_K_DEFAULT)
            if vcfg["mode"] == "naive":
                prompt = _build_naive_prompt(query=q, context_chunks=chunks)
            else:
                prompt = build_extraction_prompt(query=q, context_chunks=chunks)

            resp = _generate_with_prompt(gen_llm, prompt)
            ctx_texts = _format_contexts_for_ragas(chunks, mode=vcfg["mode"])

            routed_ok = _norm_id(resp.source_document_id) == _norm_id(item["expected_doc_id"])
            pm_ok = (resp.patent_metadata is not None and bool(resp.patent_metadata.independent_claims_scope)) if item["is_patent"] else (resp.patent_metadata is None)
            print(
                f"    -> Doc={resp.source_document_id} (match={routed_ok}) | PM_OK={pm_ok} | Findings={len(resp.perception_findings)}",
                flush=True,
            )

            done_q[q] = {
                "q_idx": item["q_idx"],
                "question": q,
                "ground_truth": item["ground_truth"],
                "expected_doc_id": item["expected_doc_id"],
                "is_patent": item["is_patent"],
                "answer": resp.model_dump_json(indent=2),
                "contexts": ctx_texts,
            }
            ordered = [done_q[x["question"]] for x in queries if x["question"] in done_q]
            ckpt_path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")


def step_evaluate(variant_names: List[str]) -> None:
    judge_name = cfg.DGX_JUDGE_MODEL
    opik_judge = DGXOpikJudgeModel(model_name=judge_name, temperature=0.0, timeout=180.0)
    suite = OpikMetricsSuite(judge_model=opik_judge)
    ragas_llm = build_dgx_chat_model(model_name=judge_name, temperature=0.0, timeout=240.0, max_tokens=6144)
    run_config = RunConfig(timeout=1200, max_retries=2, max_workers=1)

    ragas_cols = ["faithfulness", "context_precision", "context_recall"]
    ragas_objs = {
        "faithfulness": faithfulness,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }

    for vname in variant_names:
        vcfg = VARIANTS[vname]
        gen_path = ABLATION_DIR / f"checkpoint_{vname}_gen.json"
        eval_path = ABLATION_DIR / f"checkpoint_{vname}_eval.json"

        samples = json.loads(gen_path.read_text(encoding="utf-8"))
        existing_list = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else []
        eval_map = {r["question"]: r for r in existing_list}

        print(f"\n============================================================")
        print(f"  ABLATION EVALUATE ({judge_name}): {vname} — {vcfg['label']}")
        print(f"============================================================")

        for item in samples:
            q = item["question"]
            rec = eval_map.get(q)
            need_opik = rec is None or rec.get("opik_answer_relevance") is None or rec.get("opik_geval_relevancy") is None
            missing_ragas = [c for c in ragas_cols if rec is None or rec.get(c) is None]

            if not need_opik and not missing_ragas:
                print(
                    f"  [Eval Q{item['q_idx']:02d}] SKIP (complete) | "
                    f"F={rec['faithfulness']} CP={rec['context_precision']} CR={rec['context_recall']} "
                    f"AR={rec['opik_answer_relevance']} GV={rec['opik_geval_relevancy']}"
                )
                continue

            print(f"  [Eval Q{item['q_idx']:02d}] opik={need_opik} ragas={missing_ragas}...", flush=True)
            out = dict(rec) if rec else {
                "q_idx": item["q_idx"],
                "question": q,
                "expected_doc_id": item["expected_doc_id"],
                "is_patent": item["is_patent"],
                "faithfulness": None,
                "context_precision": None,
                "context_recall": None,
                "opik_answer_relevance": None,
                "opik_geval_relevancy": None,
            }

            if need_opik:
                sc = suite.evaluate_sample(
                    question=q,
                    answer=item["answer"],
                    contexts=item["contexts"],
                    ground_truth=item["ground_truth"],
                )
                if out["opik_answer_relevance"] is None:
                    out["opik_answer_relevance"] = sc["opik_answer_relevance"]
                if out["opik_geval_relevancy"] is None:
                    out["opik_geval_relevancy"] = sc["opik_geval_relevancy"]

            if missing_ragas:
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
                    metrics=[ragas_objs[c] for c in missing_ragas],
                    llm=ragas_llm,
                    run_config=run_config,
                    raise_exceptions=False,
                )
                row_df = res.to_pandas().iloc[0]
                for c in missing_ragas:
                    out[c] = _clean_float(row_df.get(c))

            print(
                f"    -> F={out['faithfulness']} | CP={out['context_precision']} | CR={out['context_recall']} | "
                f"OpikAR={out['opik_answer_relevance']} | GEval={out['opik_geval_relevancy']}",
                flush=True,
            )
            eval_map[q] = out
            ordered = [eval_map[s["question"]] for s in samples if s["question"] in eval_map]
            eval_path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")


def _compute_structural_stats(gen_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_q = len(gen_records)
    routed_hits = 0
    aff_hits = 0
    pm_hits = 0
    slots_filled = 0
    slots_total = total_q * len(LIST_FIELDS)

    for item in gen_records:
        ans = json.loads(item["answer"])
        if _norm_id(ans.get("source_document_id", "")) == _norm_id(item["expected_doc_id"]):
            routed_hits += 1
        if _is_populated(ans.get("affiliated_companies_or_institutions", [])):
            aff_hits += 1
        pm = ans.get("patent_metadata")
        if item["is_patent"]:
            if pm and _is_populated(pm.get("independent_claims_scope", [])):
                pm_hits += 1
        else:
            if pm is None:
                pm_hits += 1
        pfs = ans.get("perception_findings", [])
        for k in LIST_FIELDS:
            if any(_is_populated(pf.get(k, [])) for pf in pfs):
                slots_filled += 1

    return {
        "routing_pct": round(routed_hits / total_q * 100, 1),
        "routing_str": f"{routed_hits}/{total_q}",
        "affil_pct": round(aff_hits / total_q * 100, 1),
        "affil_str": f"{aff_hits}/{total_q}",
        "patent_meta_pct": round(pm_hits / total_q * 100, 1),
        "patent_meta_str": f"{pm_hits}/{total_q}",
        "field_fill_pct": round(slots_filled / slots_total * 100, 1),
        "field_fill_str": f"{slots_filled}/{slots_total}",
    }


def step_report() -> None:
    chunk_counts_path = ABLATION_DIR / "chunk_counts.json"
    chunk_counts = json.loads(chunk_counts_path.read_text(encoding="utf-8")) if chunk_counts_path.exists() else {}
    chunk_counts["adv_2500_250"] = 1004

    # Load Exp 10a baseline on the exact same 6 stratified queries
    exp10_gen_all = json.loads(
        Path("data/evaluation/checkpoint_Exp10a_qwen38_27b_embed8b_no_rerank.json").read_text(encoding="utf-8")
    )
    with open(
        "data/evaluation/ragas_opik_combined_Exp10a_qwen38_27b_embed8b_no_rerank_gemma4_judge.csv",
        "r",
        encoding="utf-8",
    ) as f:
        exp10_csv = {r["question"]: r for r in csv.DictReader(f)}

    exp10_gen_6 = []
    exp10_eval_6 = []
    for q_idx in STRATIFIED_Q_INDICES:
        item = exp10_gen_all[q_idx - 1]
        exp_id, is_pat = EXPECTED_DOC_IDS[q_idx]
        exp10_gen_6.append(
            {
                "q_idx": q_idx,
                "question": item["question"],
                "expected_doc_id": exp_id,
                "is_patent": is_pat,
                "answer": item["answer"],
            }
        )
        r = exp10_csv[item["question"]]
        exp10_eval_6.append(
            {
                "q_idx": q_idx,
                "faithfulness": float(r["faithfulness"]),
                "context_precision": float(r["context_precision"]),
                "context_recall": float(r["context_recall"]),
                "opik_answer_relevance": float(r["opik_answer_relevance"]),
                "opik_geval_relevancy": float(r["opik_geval_relevancy"]),
            }
        )

    summary_rows = []
    all_variants = [
        ("naive_2500_0", VARIANTS["naive_2500_0"]["label"]),
        ("adv_2500_0", VARIANTS["adv_2500_0"]["label"]),
        ("adv_1000_100", VARIANTS["adv_1000_100"]["label"]),
        ("adv_2500_250", "Advanced RAG — Selected (2500 / 250, Exp 10a)"),
    ]

    for vname, label in all_variants:
        if vname == "adv_2500_250":
            g_recs, e_recs = exp10_gen_6, exp10_eval_6
        else:
            gp = ABLATION_DIR / f"checkpoint_{vname}_gen.json"
            ep = ABLATION_DIR / f"checkpoint_{vname}_eval.json"
            if not gp.exists() or not ep.exists():
                continue
            g_recs = json.loads(gp.read_text(encoding="utf-8"))
            e_recs = json.loads(ep.read_text(encoding="utf-8"))

        st = _compute_structural_stats(g_recs)
        edf = pd.DataFrame(e_recs)
        row = {
            "variant": vname,
            "configuration": label,
            "chunks": chunk_counts.get(vname, 0),
            "faithfulness": round(float(edf["faithfulness"].dropna().mean()), 4),
            "context_precision": round(float(edf["context_precision"].dropna().mean()), 4),
            "context_recall": round(float(edf["context_recall"].dropna().mean()), 4),
            "opik_answer_relevance": round(float(edf["opik_answer_relevance"].dropna().mean()), 4),
            "opik_geval": round(float(edf["opik_geval_relevancy"].dropna().mean()), 4),
            "doc_routing": st["routing_str"],
            "affiliations": st["affil_str"],
            "patent_metadata_ok": st["patent_meta_str"],
            "field_fill_rate": f"{st['field_fill_pct']:.1f}% ({st['field_fill_str']})",
        }
        summary_rows.append(row)

    sdf = pd.DataFrame(summary_rows)
    csv_out = ABLATION_DIR / "ablation_summary.csv"
    md_out = ABLATION_DIR / "ablation_report.md"
    sdf.to_csv(csv_out, index=False)

    md_lines = [
        "# Ablation Study Results — Naive vs. Advanced RAG & Chunking Parameters",
        "",
        "**Stratified Evaluation Set (6 Queries — 1 per domain, 3 Papers + 3 Patents):** `Q02, Q07, Q11, Q13, Q18, Q21`  ",
        "**Fixed Stack:** `Qwen3-Embedding-8B` (`top_k=15`) · `Qwen/Qwen3.8-27B` (`enable_thinking=False`) · `google/gemma-4-26B-A4B-it` Judge",
        "",
        "| Configuration | Chunks | Faithfulness | Context Precision | Context Recall | Opik AnswerRel | Opik GEval | Doc Routing | Affiliations | Patent Meta OK | Field Fill % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| {r['configuration']} | {r['chunks']} | {r['faithfulness']:.4f} | {r['context_precision']:.4f} | "
            f"{r['context_recall']:.4f} | {r['opik_answer_relevance']:.4f} | {r['opik_geval']:.4f} | "
            f"{r['doc_routing']} | {r['affiliations']} | {r['patent_metadata_ok']} | {r['field_fill_rate']} |"
        )
    md_out.write_text("\n".join(md_lines), encoding="utf-8")

    print("\n============================================================")
    print("  ABLATION STUDY SUMMARY")
    print("============================================================")
    print("\n".join(md_lines[5:]))
    print(f"\nSaved: {csv_out} and {md_out}")
    print(
        f"Proxy Usage — Chat: {SHARED_DGX_LIMITER.total_requests} reqs (~{SHARED_DGX_LIMITER.total_tokens:,} tok) | "
        f"Embed: {EMBED_DGX_LIMITER.total_requests} reqs (~{EMBED_DGX_LIMITER.total_tokens:,} tok)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated Section 6.4 Ablation Study.")
    parser.add_argument("--step", choices=["index", "generate", "evaluate", "report", "all"], default="all")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["naive_2500_0", "adv_2500_0", "adv_1000_100"],
        choices=list(VARIANTS.keys()),
    )
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.step in ("index", "all"):
        step_index(args.variants, batch_size=args.batch_size)
    if args.step in ("generate", "all"):
        step_generate(args.variants)
    if args.step in ("evaluate", "all"):
        step_evaluate(args.variants)
    if args.step in ("report", "all"):
        step_report()


if __name__ == "__main__":
    main()
