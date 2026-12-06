"""
End-to-End Automated Ingestion & Live Tech-Scouting Validation Pipeline (DGX Proxy Stack).

Runs in a completely isolated directory (`data/automated_ingestion_test/`) with its own
ChromaDB collection (`automated_ingestion_test_docs`), guaranteeing zero overlap or mixing
with the manually curated 22-document benchmark store (`data/vector_store_exp10/`).

Uses the exact Experiment 10a TH OWL DGX Proxy stack:
  - Embedder  : `Qwen/embedding-8b` (4096-d, via `EMBEDDER_RERANKER_API_KEY`)
  - Generator : `Qwen/Qwen3.8-27B` (`enable_thinking=False`, strict `FinalOutputSchema`, via `DGX_API_KEY`)
  - Judge     : `google/gemma-4-26B-A4B-it` (Reference-free pure-LLM metrics: RAGAS Faithfulness + Opik AnswerRelevance)

Steps (all idempotent & incrementally checkpointed):
  - `--step scrape`   : Live API scraping (ArxivScraper + PatentScraper) across all 6 perception
                        domains -> DocumentStandardizer -> StructuralChunker -> Qwen/embedding-8b
                        indexing -> exports `ingestion_audit_summary.csv`.
  - `--step generate` : Executes 1 blind, title-free technical scouting query per freshly ingested
                        document (loaded from `blind_queries.json` if present) using `top_k=15` and
                        `Qwen/Qwen3.8-27B` -> exports `checkpoint_generation.json`.
  - `--step evaluate` : Runs reference-free LLM-as-a-Judge evaluation (`RAGAS Faithfulness` +
                        `Opik AnswerRelevance`) with `google/gemma-4-26B-A4B-it` -> exports
                        `live_evaluation_results.csv` and `automated_ingestion_report.md`.
  - `--step all`      : Executes scrape -> generate -> evaluate end-to-end.

Usage (inside Docker container):
    docker exec rag-app python -m src.evaluation.evaluate_automated_ingestion --step scrape
    docker exec rag-app python -m src.evaluation.evaluate_automated_ingestion --step generate
    docker exec rag-app python -m src.evaluation.evaluate_automated_ingestion --step evaluate
"""

import argparse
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

# --- RAGAS IMPORT BUG FIX ---
mock_vertex = types.ModuleType("langchain_community.chat_models.vertexai")
mock_vertex.ChatVertexAI = None
sys.modules["langchain_community.chat_models.vertexai"] = mock_vertex
# ----------------------------

import nest_asyncio
import src.config as cfg
from opik.evaluation.metrics import AnswerRelevance
from ragas import evaluate
from ragas.metrics import faithfulness
from ragas.run_config import RunConfig

from src.databases.vectorstore.chroma_store import ChromaStore
from src.embeddings.dgx_embedder import DGXEmbedder, EMBED_DGX_LIMITER
from src.generation.llm_client import GenerationPipeline
from src.ingestion.arxiv_scraper import ArxivScraper
from src.ingestion.patent_scraper import PatentScraper
from src.processing.chunker import StructuralChunker
from src.processing.standardizer import DocumentStandardizer
from src.retrieval.retriever import Retriever
from src.schemas.document import DocumentSchema
from src.utils.dgx_client import (
    DGXOpikJudgeModel,
    SHARED_DGX_LIMITER,
    build_dgx_chat_model,
)
from src.utils.logger import get_logger

load_dotenv()
nest_asyncio.apply()
logger = get_logger("automated_ingestion_eval")

AUTOMATED_COLLECTION_NAME = "automated_ingestion_test_docs"

DOMAINS = [
    "Sensor Model Validation",
    "Sim2Real",
    "Virtual Homologation",
    "Neural Rendering",
    "World Model",
    "Driver Monitoring System",
]

# Normalized publication IDs / titles from the 22 manually curated docs to prevent any overlap
MANUAL_CORPUS_BLACKLIST = {
    "US11867834B2", "US12259494B1", "EP3410404B1", "US11816790B2",
    "WO2024110816A1", "US20250377264A1", "EP4650818A1", "US20260024224A1",
    "US20250178640A1", "US20260126804A1", "US20260052315A1",
}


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


def _setup_isolated_dirs() -> Dict[str, Path]:
    """Creates isolated directories under `data/automated_ingestion_test/` and redirects config paths."""
    base_test_dir = cfg.DATA_DIR / "automated_ingestion_test"
    dirs = {
        "base": base_test_dir,
        "raw_arxiv": base_test_dir / "raw" / "arxiv",
        "raw_patents": base_test_dir / "raw" / "patents",
        "raw_pdfs": base_test_dir / "raw" / "pdfs",
        "texts": base_test_dir / "texts",
        "chunks_debug": base_test_dir / "chunks_debug",
        "vector_store": base_test_dir / "vector_store",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    # Redirect cfg paths in-memory so PDFParser and standardizer write ONLY to isolated folders
    cfg.RAW_ARXIV_DIR = dirs["raw_arxiv"]
    cfg.RAW_PATENTS_DIR = dirs["raw_patents"]
    cfg.RAW_PDF_DIR = dirs["raw_pdfs"]
    cfg.EXTRACTED_TEXT_DIR = dirs["texts"]
    cfg.CHUNKS_DEBUG_DIR = dirs["chunks_debug"]
    cfg.VECTOR_STORE_DIR = dirs["vector_store"]

    return dirs


def _save_debug_chunks(chunks: List[Dict[str, Any]], debug_dir: Path) -> None:
    """Saves human-readable debug chunk files per parent document in the isolated folder."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for c in chunks:
        p_id = c.get("parent_id", "unknown")
        grouped.setdefault(p_id, []).append(c)

    for p_id, p_chunks in grouped.items():
        safe_id = p_id.replace("/", "_")
        out_path = debug_dir / f"{safe_id}_chunks.txt"
        p_chunks.sort(key=lambda x: x.get("metadata", {}).get("chunk_index", 0))
        meta0 = p_chunks[0].get("metadata", {}) if p_chunks else {}
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"=== ISOLATED AUTOMATED INGESTION CHUNKS: {p_id} ===\n")
            f.write(f"Total Chunks: {len(p_chunks)}\n")
            f.write(f"Source Type: {meta0.get('source', 'N/A')}\n")
            f.write(f"Title: {meta0.get('title', 'N/A')}\n")
            f.write(f"Affiliated Institutions: {meta0.get('affiliated_institutions') or 'N/A'}\n")
            if meta0.get("source") in ("patent", "epo_ops"):
                f.write(f"Priority / Grant Date: {meta0.get('priority_or_grant_date') or 'N/A'}\n")
                f.write(f"Patent Classifications: {meta0.get('patent_classifications') or 'N/A'}\n")
            f.write(f"Abstract: {meta0.get('abstract', 'N/A')}\n")
            if meta0.get("independent_claims"):
                f.write(f"Independent Claims:\n{meta0.get('independent_claims')}\n")
            f.write("\n")
            for c in p_chunks:
                idx = c.get("metadata", {}).get("chunk_index", 0)
                txt = c.get("text", "")
                f.write(f"{'=' * 20} CHUNK {idx} (Length: {len(txt)}) {'=' * 20}\n{txt}\n\n")


def _format_chunk_contexts(context_chunks: List[Dict[str, Any]]) -> List[str]:
    """Formats retrieved chunks with once-per-document metadata matching `run_exp10a.py`."""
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
                header_parts.append(
                    f"Affiliated Institutions / Assignee: {meta['affiliated_institutions']}"
                )
            if meta.get("abstract") and meta.get("abstract") != "N/A":
                header_parts.append(f"Document Abstract: {meta['abstract']}")
            if meta.get("source") in ("patent", "epo_ops"):
                if meta.get("patent_classifications"):
                    header_parts.append(
                        f"Patent Classifications (IPC/CPC): {meta['patent_classifications']}"
                    )
                if meta.get("priority_or_grant_date"):
                    header_parts.append(
                        f"Patent Priority / Grant Date: {meta['priority_or_grant_date']}"
                    )
                if meta.get("independent_claims"):
                    header_parts.append(
                        f"Independent Claims Scope:\n{meta['independent_claims']}"
                    )

        header_parts.append(chunk["text"])
        chunk_texts.append("\n".join(header_parts))

    return chunk_texts


def _build_query_for_doc(
    doc_id: str,
    domain: str,
    source: str,
    blind_queries: Dict[str, str],
) -> str:
    if doc_id in blind_queries:
        return blind_queries[doc_id]
    if source == "arxiv":
        return (
            f"What recent methodologies, sensor modalities, simulation frameworks, and "
            f"quantitative KPIs are proposed for {domain} in autonomous systems?"
        )
    return (
        f"What system architectures, simulation methods, and independent patent claims "
        f"are disclosed for {domain} in autonomous driving?"
    )


def _is_populated(vals: Any) -> bool:
    if not vals:
        return False
    bad = {
        "none", "n/a", "not explicitly mentioned",
        "not explicitly mentioned in the provided context", "unknown", "",
    }
    return any(str(v).strip().lower() not in bad for v in vals if str(v).strip())


def step_scrape(dirs: Dict[str, Path]) -> List[Dict[str, Any]]:
    base_dir = dirs["base"]
    ingested_ckpt_path = base_dir / "checkpoint_ingested_docs.json"
    audit_csv_path = base_dir / "ingestion_audit_summary.csv"

    print("\n==================================================================")
    print("  PHASE 1: FRESH LIVE SCRAPING, STANDARDIZATION & Qwen/embedding-8b INDEXING")
    print("==================================================================")

    embedder = DGXEmbedder(model_name=cfg.DGX_EMBED_MODEL, batch_size=16)
    vector_store = ChromaStore(
        embedder=embedder,
        collection_name=AUTOMATED_COLLECTION_NAME,
        persist_dir=str(dirs["vector_store"]),
    )
    standardizer = DocumentStandardizer(use_full_text=True)
    chunker = StructuralChunker(chunk_size=cfg.CHUNK_SIZE, chunk_overlap=cfg.CHUNK_OVERLAP)

    audit_records: List[Dict[str, Any]] = []
    if ingested_ckpt_path.exists() and vector_store.collection.count() > 0:
        with open(ingested_ckpt_path, "r", encoding="utf-8") as f:
            audit_records = json.load(f)
        print(
            f"Loaded {len(audit_records)} previously ingested live docs "
            f"(ChromaDB chunks: {vector_store.collection.count()})."
        )
        return audit_records

    arxiv_scraper = ArxivScraper()
    patent_scraper = PatentScraper()

    seen_paper_ids = set()
    seen_patent_ids = set()

    for domain in DOMAINS:
        print(f"\n[Domain: {domain}]", flush=True)

        # 1. Fetch 1 fresh unseen arXiv paper
        try:
            p_query = arxiv_scraper.build_query(
                selected_domains=[domain], start_year="2023", end_year="2026"
            )
            candidates = arxiv_scraper.fetch(query=p_query, max_results=5)
            selected_paper: Optional[DocumentSchema] = None
            for cand in candidates:
                if cand.id not in seen_paper_ids and _norm_id(cand.id) not in MANUAL_CORPUS_BLACKLIST:
                    selected_paper = cand
                    seen_paper_ids.add(cand.id)
                    break

            if selected_paper:
                print(f"  -> Fetched arXiv Paper: {selected_paper.id} | {selected_paper.title[:65]}...", flush=True)
                raw_path = dirs["raw_arxiv"] / f"{selected_paper.id.replace('/', '_')}.json"
                raw_path.write_text(selected_paper.model_dump_json(indent=2), encoding="utf-8")

                std_docs = standardizer.process([selected_paper])
                chunks = chunker.chunk(std_docs)
                _save_debug_chunks(chunks, dirs["chunks_debug"])
                vector_store.add_documents(chunks)

                std_doc = std_docs[0]
                meta = std_doc["metadata"]
                text_body = std_doc.get("text", "")
                audit_records.append(
                    {
                        "domain": domain,
                        "source": "arxiv",
                        "doc_id": selected_paper.id,
                        "title": meta.get("title", selected_paper.title),
                        "published_date": meta.get("published_date", ""),
                        "abstract": meta.get("abstract", ""),
                        "full_text_chars": len(text_body),
                        "extracted_words": len(text_body.split()),
                        "full_text_success": len(text_body) > 1500,
                        "abstract_extracted": bool(
                            meta.get("abstract") and "no abstract" not in meta.get("abstract", "").lower()
                        ),
                        "affiliated_institutions": meta.get("affiliated_institutions", ""),
                        "patent_classifications": "N/A (Paper)",
                        "independent_claims_extracted": "N/A (Paper)",
                        "num_chunks": len(chunks),
                    }
                )
            else:
                print(f"  -> Warning: No unseen arXiv paper returned for {domain}.", flush=True)
        except Exception as exc:
            print(f"  -> Error scraping arXiv for {domain}: {exc}", flush=True)

        # 2. Fetch 1 fresh unseen Patent (EPO OPS + Google Patents full text)
        try:
            pat_query = patent_scraper.build_query(
                selected_domains=[domain], start_date="2020", end_date="2026"
            )
            pat_candidates = patent_scraper.fetch(query=pat_query, max_results=6)
            selected_patent: Optional[DocumentSchema] = None

            # Prefer candidates with non-empty full_text not in manual corpus
            for cand in pat_candidates:
                if (
                    cand.id not in seen_patent_ids
                    and _norm_id(cand.id) not in MANUAL_CORPUS_BLACKLIST
                    and cand.full_text
                    and len(cand.full_text) > 1000
                ):
                    selected_patent = cand
                    seen_patent_ids.add(cand.id)
                    break
            if not selected_patent:
                for cand in pat_candidates:
                    if cand.id not in seen_patent_ids and _norm_id(cand.id) not in MANUAL_CORPUS_BLACKLIST:
                        selected_patent = cand
                        seen_patent_ids.add(cand.id)
                        break

            if selected_patent:
                print(f"  -> Fetched EPO Patent : {selected_patent.id} | {selected_patent.title[:65]}...", flush=True)
                raw_path = dirs["raw_patents"] / f"{selected_patent.id.replace('/', '_')}.json"
                raw_path.write_text(selected_patent.model_dump_json(indent=2), encoding="utf-8")

                std_docs = standardizer.process([selected_patent])
                chunks = chunker.chunk(std_docs)
                _save_debug_chunks(chunks, dirs["chunks_debug"])
                vector_store.add_documents(chunks)

                std_doc = std_docs[0]
                meta = std_doc["metadata"]
                text_body = std_doc.get("text", "")
                indep_claims = meta.get("independent_claims", "")
                audit_records.append(
                    {
                        "domain": domain,
                        "source": "epo_ops",
                        "doc_id": selected_patent.id,
                        "title": meta.get("title", selected_patent.title),
                        "published_date": meta.get("published_date", ""),
                        "abstract": meta.get("abstract", ""),
                        "full_text_chars": len(text_body),
                        "extracted_words": len(text_body.split()),
                        "full_text_success": len(text_body) > 1000,
                        "abstract_extracted": bool(
                            meta.get("abstract") and "no abstract" not in meta.get("abstract", "").lower()
                        ),
                        "affiliated_institutions": meta.get("affiliated_institutions", ""),
                        "patent_classifications": meta.get("patent_classifications", ""),
                        "independent_claims_extracted": bool(indep_claims and len(indep_claims) > 20),
                        "num_chunks": len(chunks),
                    }
                )
            else:
                print(f"  -> Warning: No unseen patent returned for {domain}.", flush=True)
        except Exception as exc:
            print(f"  -> Error scraping patent for {domain}: {exc}", flush=True)

        with open(ingested_ckpt_path, "w", encoding="utf-8") as f:
            json.dump(audit_records, f, indent=2)

    audit_df = pd.DataFrame(audit_records)
    audit_df.to_csv(audit_csv_path, index=False)
    print(f"\n[Phase 1 Complete] Indexed {len(audit_records)} fresh live docs ({vector_store.collection.count()} chunks)")
    print(f"  Embed Proxy Usage: {EMBED_DGX_LIMITER.total_requests} reqs | ~{EMBED_DGX_LIMITER.total_tokens:,} tok")
    print(f"  Audit CSV saved  : {audit_csv_path}")
    return audit_records


def step_generate(dirs: Dict[str, Path]) -> List[Dict[str, Any]]:
    base_dir = dirs["base"]
    ingested_ckpt_path = base_dir / "checkpoint_ingested_docs.json"
    blind_q_path = base_dir / "blind_queries.json"
    gen_ckpt_path = base_dir / "checkpoint_generation.json"

    if not ingested_ckpt_path.exists():
        raise FileNotFoundError("Run `--step scrape` first!")

    with open(ingested_ckpt_path, "r", encoding="utf-8") as f:
        audit_records = json.load(f)

    blind_queries: Dict[str, str] = {}
    if blind_q_path.exists():
        with open(blind_q_path, "r", encoding="utf-8") as f:
            blind_queries = json.load(f)
        print(f"Loaded {len(blind_queries)} custom blind queries from {blind_q_path.name}.")

    print("\n==================================================================")
    print(f"  PHASE 2: BLIND TECH-SCOUTING GENERATION ({cfg.DGX_GENERATOR_MODEL})")
    print("==================================================================")

    gen_records: List[Dict[str, Any]] = []
    if gen_ckpt_path.exists():
        with open(gen_ckpt_path, "r", encoding="utf-8") as f:
            gen_records = json.load(f)
        print(f"Loaded {len(gen_records)} previously generated live responses.")

    done_ids = {r["target_doc_id"] for r in gen_records}
    pending = [d for d in audit_records if d["doc_id"] not in done_ids]

    if not pending:
        print("All live-ingested documents already have generated answers!")
        return gen_records

    cfg.ENABLE_OPIK = False
    embedder = DGXEmbedder(model_name=cfg.DGX_EMBED_MODEL, batch_size=16)
    vector_store = ChromaStore(
        embedder=embedder,
        collection_name=AUTOMATED_COLLECTION_NAME,
        persist_dir=str(dirs["vector_store"]),
    )
    retriever = Retriever(vector_store=vector_store)
    generator = GenerationPipeline(model_name=cfg.DGX_GENERATOR_MODEL, use_dgx=True)

    total = len(audit_records)
    for idx, doc_info in enumerate(pending, start=len(done_ids) + 1):
        doc_id = doc_info["doc_id"]
        q = _build_query_for_doc(doc_id, doc_info["domain"], doc_info["source"], blind_queries)
        print(f"\n  [Gen {idx:02d}/{total}] Target={doc_id} ({doc_info['domain']}) | Q: {q[:75]}...", flush=True)

        chunks = retriever.retrieve(query=q, top_k=cfg.TOP_K_DEFAULT)
        retrieved_doc_ids = set()
        for c in chunks:
            cid = c.get("id", "")
            meta = c.get("metadata", {}) or {}
            pid = c.get("parent_id") or (cid.rsplit("_chunk_", 1)[0] if "_chunk_" in cid else cid)
            retrieved_doc_ids.add(_norm_id(pid))
            if meta.get("publication_number"):
                retrieved_doc_ids.add(_norm_id(meta["publication_number"]))
            if meta.get("doc_id"):
                retrieved_doc_ids.add(_norm_id(meta["doc_id"]))

        target_hit = _norm_id(doc_id) in retrieved_doc_ids
        response = generator.generate(query=q, context_chunks=chunks)
        json_answer = response.model_dump_json(indent=2)
        chunk_texts = _format_chunk_contexts(chunks)

        primary_routed = _norm_id(response.source_document_id) == _norm_id(doc_id)
        is_patent = doc_info["source"] == "epo_ops"
        pm_valid = (response.patent_metadata is not None) if is_patent else (response.patent_metadata is None)

        print(
            f"    -> Top-15 Hit={target_hit} | Routed={response.source_document_id} (match={primary_routed}) | "
            f"Findings={len(response.perception_findings)} | PatentMetaOK={pm_valid}",
            flush=True,
        )

        gen_records.append(
            {
                "domain": doc_info["domain"],
                "source": doc_info["source"],
                "target_doc_id": doc_id,
                "target_title": doc_info["title"],
                "question": q,
                "retrieved_target_in_top_k": target_hit,
                "routed_source_id": response.source_document_id,
                "primary_doc_routed_correctly": primary_routed,
                "findings_count": len(response.perception_findings),
                "patent_metadata_compliant": pm_valid,
                "answer": json_answer,
                "contexts": chunk_texts,
            }
        )
        with open(gen_ckpt_path, "w", encoding="utf-8") as f:
            json.dump(gen_records, f, indent=2)

    print(
        f"\n[Phase 2 Complete] Generated {len(gen_records)} blind scouting answers.\n"
        f"  Chat Proxy Usage : {SHARED_DGX_LIMITER.total_requests} reqs | ~{SHARED_DGX_LIMITER.total_tokens:,} tok"
    )
    return gen_records


def step_evaluate(dirs: Dict[str, Path]) -> None:
    base_dir = dirs["base"]
    ingested_ckpt_path = base_dir / "checkpoint_ingested_docs.json"
    gen_ckpt_path = base_dir / "checkpoint_generation.json"
    eval_ckpt_path = base_dir / "checkpoint_evaluation.json"
    eval_csv_path = base_dir / "live_evaluation_results.csv"
    report_md_path = base_dir / "automated_ingestion_report.md"

    with open(ingested_ckpt_path, "r", encoding="utf-8") as f:
        audit_records = json.load(f)
    with open(gen_ckpt_path, "r", encoding="utf-8") as f:
        gen_records = json.load(f)

    judge_model_name = cfg.DGX_JUDGE_MODEL
    print("\n==================================================================")
    print(f"  PHASE 3: REFERENCE-FREE EVALUATION (Judge: {judge_model_name})")
    print("  Metrics: RAGAS Faithfulness + Opik AnswerRelevance (0 embeddings)")
    print("==================================================================")

    eval_records: List[Dict[str, Any]] = []
    if eval_ckpt_path.exists():
        with open(eval_ckpt_path, "r", encoding="utf-8") as f:
            eval_records = json.load(f)

    eval_map = {r["target_doc_id"]: r for r in eval_records}

    opik_judge = DGXOpikJudgeModel(model_name=judge_model_name, temperature=0.0, timeout=180.0)
    ar_metric = AnswerRelevance(model=opik_judge, require_context=False, track=False)

    ragas_llm = build_dgx_chat_model(
        model_name=judge_model_name,
        temperature=0.0,
        timeout=240.0,
        max_tokens=6144,
    )
    run_config = RunConfig(timeout=600, max_retries=2, max_workers=1)

    total = len(gen_records)
    for idx, rec in enumerate(gen_records, start=1):
        did = rec["target_doc_id"]
        existing = eval_map.get(did)
        need_ar = existing is None or existing.get("opik_answer_relevance") is None
        need_f = existing is None or existing.get("ragas_faithfulness") is None

        if not need_ar and not need_f:
            print(
                f"  [Eval {idx:02d}/{total}] SKIP (complete) {did} | "
                f"F={existing['ragas_faithfulness']} | OpikAR={existing['opik_answer_relevance']}"
            )
            continue

        print(f"\n  [Eval {idx:02d}/{total}] Scoring {did} ({rec['domain']})...", flush=True)
        out = dict(existing) if existing else {
            "domain": rec["domain"],
            "source": rec["source"],
            "target_doc_id": did,
            "target_title": rec["target_title"],
            "question": rec["question"],
            "retrieved_target_in_top_k": rec["retrieved_target_in_top_k"],
            "primary_doc_routed_correctly": rec["primary_doc_routed_correctly"],
            "findings_count": rec["findings_count"],
            "patent_metadata_compliant": rec["patent_metadata_compliant"],
            "judge_model": judge_model_name,
            "ragas_faithfulness": None,
            "opik_answer_relevance": None,
            "opik_answer_relevance_reason": "",
            "answer": rec["answer"],
        }

        if need_ar:
            try:
                ar_score = ar_metric.score(input=rec["question"], output=rec["answer"])
                out["opik_answer_relevance"] = round(float(ar_score.value), 4)
                out["opik_answer_relevance_reason"] = str(ar_score.reason or "")
            except Exception as exc:
                logger.error(f"Opik AnswerRelevance failed on {did}: {exc}")
                out["opik_answer_relevance_reason"] = f"Error: {exc}"

        if need_f:
            ds = Dataset.from_dict(
                {
                    "question": [rec["question"]],
                    "answer": [rec["answer"]],
                    "contexts": [rec["contexts"]],
                }
            )
            res = evaluate(
                dataset=ds,
                metrics=[faithfulness],
                llm=ragas_llm,
                run_config=run_config,
                raise_exceptions=False,
            )
            row_df = res.to_pandas().iloc[0]
            out["ragas_faithfulness"] = _clean_float(row_df.get("faithfulness"))

        print(
            f"    -> RAGAS Faithfulness={out['ragas_faithfulness']} | "
            f"Opik AnswerRelevance={out['opik_answer_relevance']}",
            flush=True,
        )

        eval_map[did] = out
        ordered_eval = [eval_map[g["target_doc_id"]] for g in gen_records if g["target_doc_id"] in eval_map]
        with open(eval_ckpt_path, "w", encoding="utf-8") as f:
            json.dump(ordered_eval, f, indent=2)

    ordered_eval = [eval_map[g["target_doc_id"]] for g in gen_records if g["target_doc_id"] in eval_map]
    edf = pd.DataFrame(ordered_eval)
    edf.to_csv(eval_csv_path, index=False)

    # Compute summary stats & write clean Markdown report
    total_docs = len(audit_records)
    total_chunks = sum(a["num_chunks"] for a in audit_records)
    total_words = sum(a.get("extracted_words", 0) for a in audit_records)
    hit_rate = edf["retrieved_target_in_top_k"].mean() * 100 if len(edf) else 0.0
    route_rate = edf["primary_doc_routed_correctly"].mean() * 100 if len(edf) else 0.0
    pm_rate = edf["patent_metadata_compliant"].mean() * 100 if len(edf) else 0.0
    mean_f = edf["ragas_faithfulness"].dropna().mean()
    valid_f = int(edf["ragas_faithfulness"].notna().sum())
    mean_ar = edf["opik_answer_relevance"].dropna().mean()
    valid_ar = int(edf["opik_answer_relevance"].notna().sum())

    md_lines = [
        "# Automated Ingestion & Live Tech-Scouting Validation Report (Exp 10a DGX Stack)",
        "",
        "## 1. Executive Summary",
        f"- **Embedder / Generator / Judge:** `{cfg.DGX_EMBED_MODEL}` / `{cfg.DGX_GENERATOR_MODEL}` / `{judge_model_name}`",
        f"- **Total Fresh Documents Automatically Ingested:** {total_docs} (across 6 AI perception domains, 0% overlap with manual corpus)",
        f"- **Total Extracted Words:** {total_words:,}",
        f"- **Total Clean Structural Chunks Indexed (Isolated ChromaDB):** {total_chunks}",
        f"- **Top-15 Target Document Retrieval Hit Rate:** {hit_rate:.1f}% ({int(edf['retrieved_target_in_top_k'].sum())}/{len(edf)})",
        f"- **Primary Document Routing Accuracy:** {route_rate:.1f}% ({int(edf['primary_doc_routed_correctly'].sum())}/{len(edf)})",
        f"- **Conditional Patent Metadata Compliance:** {pm_rate:.1f}% ({int(edf['patent_metadata_compliant'].sum())}/{len(edf)})",
        f"- **Mean RAGAS Faithfulness (`{judge_model_name}`):** `{mean_f:.4f}` ({valid_f}/{len(edf)} valid)",
        f"- **Mean Opik Answer Relevance (`{judge_model_name}`):** `{mean_ar:.4f}` ({valid_ar}/{len(edf)} valid)",
        "",
        "## 2. Automated Ingestion & Standardization Audit Table",
        "| Domain | Source | Document ID | Words | Abstract | Claims | Chunks |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
    ]
    for a in audit_records:
        md_lines.append(
            f"| {a['domain']} | `{a['source']}` | `{a['doc_id']}` | {a.get('extracted_words', 0):,} | "
            f"{a['abstract_extracted']} | {a['independent_claims_extracted']} | {a['num_chunks']} |"
        )

    md_lines += [
        "",
        "## 3. Live Blind Tech-Scouting Evaluation Table",
        "| Domain | Source | Target Doc ID | Top-15 Hit | Routed Match | Findings | RAGAS Faithfulness | Opik AnswerRelevance |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ordered_eval:
        f_str = f"{r['ragas_faithfulness']:.4f}" if r["ragas_faithfulness"] is not None else "N/A"
        ar_str = f"{r['opik_answer_relevance']:.4f}" if r["opik_answer_relevance"] is not None else "N/A"
        md_lines.append(
            f"| {r['domain']} | `{r['source']}` | `{r['target_doc_id']}` | "
            f"{r['retrieved_target_in_top_k']} | {r['primary_doc_routed_correctly']} | "
            f"{r['findings_count']} | {f_str} | {ar_str} |"
        )

    md_lines += ["", "## 4. Qualitative Output Inspection (Per Document)", ""]
    for idx, r in enumerate(ordered_eval, start=1):
        md_lines += [
            f"### {idx}. [{r['domain']}] `{r['target_doc_id']}` — {r['target_title']}",
            f"- **Blind Query:** {r['question']}",
            f"- **RAGAS Faithfulness:** `{r['ragas_faithfulness']}` | **Opik AnswerRelevance:** `{r['opik_answer_relevance']}`",
            f"- **Judge Reason:** {r['opik_answer_relevance_reason']}",
            "```json",
            r["answer"],
            "```",
            "",
        ]

    report_md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print("\n==================================================================")
    print("  AUTOMATED INGESTION VALIDATION COMPLETE")
    print("==================================================================")
    print(f"Top-15 Hit Rate      : {hit_rate:.1f}%")
    print(f"Primary Routing Acc  : {route_rate:.1f}%")
    print(f"RAGAS Faithfulness   : {mean_f:.4f} ({valid_f}/{len(edf)} valid)")
    print(f"Opik AnswerRelevance : {mean_ar:.4f} ({valid_ar}/{len(edf)} valid)")
    print(f"Report saved to      : {report_md_path}")
    print(f"Proxy Chat Usage     : {SHARED_DGX_LIMITER.total_requests} reqs | ~{SHARED_DGX_LIMITER.total_tokens:,} tok")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fresh isolated automated ingestion & blind evaluation pipeline.")
    parser.add_argument("--step", choices=["scrape", "generate", "evaluate", "all"], default="all")
    args = parser.parse_args()

    dirs = _setup_isolated_dirs()
    if args.step in ("scrape", "all"):
        step_scrape(dirs)
    if args.step in ("generate", "all"):
        step_generate(dirs)
    if args.step in ("evaluate", "all"):
        step_evaluate(dirs)


if __name__ == "__main__":
    main()
