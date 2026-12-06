"""
Streamlit frontend for the AI Perception RAG Pipeline.

Responsibility: Read-only query interface and structured JSON output display.
Supports switching cleanly between two strictly isolated vector stores so
manually curated benchmark documents and automated live-scraped documents
are NEVER mixed:
  1. Manually Curated Benchmark Corpus (`data/vector_store_exp10`, collection `ai_perception_docs`)
  2. Automated Live-Scraped Corpus (`data/automated_ingestion_test/vector_store`, collection `automated_ingestion_test_docs`)
"""

import streamlit as st
import src.config as cfg
from src.services.rag_service import RAGService

ENVIRONMENTS = {
    "Manually Curated Corpus (22 Benchmark Docs)": {
        "vector_store_dir": str(cfg.VECTOR_STORE_EXP10_DIR),
        "collection_name": cfg.COLLECTION_NAME,
        "patent_source_tag": "patent",
        "badge": "Manually Curated Benchmark DB (`vector_store_exp10`)",
        "description": "22 hand-curated documents (11 papers, 11 patents) — isolated from live API scraping.",
    },
    "Automated Live-Scraped Corpus (arXiv + EPO/Google Patents)": {
        "vector_store_dir": str(cfg.DATA_DIR / "automated_ingestion_test" / "vector_store"),
        "collection_name": "automated_ingestion_test_docs",
        "patent_source_tag": "epo_ops",
        "badge": "Automated Live-Scraped DB (`automated_ingestion_test/vector_store`)",
        "description": "Fresh unseen documents scraped live via ArxivScraper & PatentScraper — isolated from manual benchmark.",
    },
}


@st.cache_resource
def get_rag_service(vector_store_dir: str, collection_name: str) -> RAGService:
    """Loads an isolated DGX-backed RAGService instance bound to one specific ChromaDB store."""
    return RAGService(
        use_dgx=True,
        vector_store_dir=vector_store_dir,
        collection_name=collection_name,
    )


class RAGDashboard:
    def __init__(self):
        st.set_page_config(
            page_title="AI Perception RAG",
            page_icon="🔬",
            layout="centered",
        )

    def render(self):
        # ── Header ──────────────────────────────────────────────────────────
        st.title("🔬 AI Perception RAG — Structured Extraction")
        st.caption(
            "Enter a technical research question. Select which isolated knowledge base to query "
            "and extract a validated Pydantic JSON analysis."
        )

        # ── Environment Switcher (Strictly Isolated DBs) ────────────────────
        selected_env_name = st.radio(
            "Active Knowledge Base (Strictly Isolated)",
            options=list(ENVIRONMENTS.keys()),
            index=0,
            horizontal=True,
            help="Switch between the manually curated 22-document benchmark DB and the isolated automated live-scraped DB.",
        )
        env_cfg = ENVIRONMENTS[selected_env_name]
        service = get_rag_service(
            vector_store_dir=env_cfg["vector_store_dir"],
            collection_name=env_cfg["collection_name"],
        )

        st.divider()

        # ── Empty DB check ──────────────────────────────────────────────────
        db_count = service.get_db_count()
        if db_count == 0:
            st.warning(
                f"⚠️ **{env_cfg['badge']}** is currently empty.\n\n"
                "Run ingestion for this environment first via CLI.",
                icon="⚠️",
            )
            return

        st.caption(
            f"🗄️ **{env_cfg['badge']}**: **{db_count}** structural chunks indexed  \n"
            f"🔒 {env_cfg['description']}  \n"
            f"⚙️ **Models:** `{service.active_embed_model}` (Embedder) · "
            f"`{service.active_gen_model}` (Generator via TH OWL DGX Proxy)"
        )

        # ── Query input ─────────────────────────────────────────────────────
        query = st.text_area(
            label="Research Question",
            placeholder="e.g. How are co-simulation environments like IPG CarMaker modeling FMCW radar raw signal processing and RF frontend impairments for virtual testing?",
            height=100,
        )

        col_left, col_mid, col_right = st.columns([2, 1, 1])

        with col_mid:
            source_filter = st.selectbox(
                "Filter by Source",
                options=["All Documents", "Academic Papers Only", "Patents Only"],
                index=0,
                help="Constrain retrieval to academic papers or commercial patents within the active knowledge base.",
            )

        with col_right:
            top_k = st.number_input(
                "Chunks to retrieve (top-k)",
                min_value=1,
                max_value=20,
                value=cfg.TOP_K_DEFAULT,
                step=1,
                help="Number of top semantic chunks passed to the LLM as context.",
            )

        run = col_left.button(
            "⚡ Extract Structured Analysis",
            type="primary",
            use_container_width=True,
            disabled=not query.strip(),
        )

        # ── Results ─────────────────────────────────────────────────────────
        if run and query.strip():
            where_filter = None
            if source_filter == "Academic Papers Only":
                where_filter = {"source": "arxiv"}
            elif source_filter == "Patents Only":
                where_filter = {"source": env_cfg["patent_source_tag"]}

            with st.spinner(f"Retrieving from {env_cfg['badge']} and running structured LLM extraction..."):
                result = service.analyze_query(
                    query=query.strip(),
                    top_k=int(top_k),
                    where_filter=where_filter,
                )

            response = result["response"]
            context = result["context"]

            st.divider()

            # Primary output: structured JSON
            st.subheader("📄 Structured JSON Output")
            st.json(response.model_dump())

            # Download button for the JSON
            st.download_button(
                label="⬇️ Download JSON",
                data=response.model_dump_json(indent=2),
                file_name="rag_extraction.json",
                mime="application/json",
            )

            # Secondary: retrieved source chunks (collapsed by default)
            st.divider()
            with st.expander(f"📚 Retrieved Source Chunks (top-{top_k})", expanded=False):
                for idx, chunk in enumerate(context, start=1):
                    dist = chunk.get("similarity_distance", 0.0)
                    meta = chunk.get("metadata", {}) or {}
                    title = meta.get("title", "Unknown")
                    pub_no = meta.get("publication_number") or chunk.get("id", "N/A")
                    src_type = meta.get("source", "N/A")
                    st.markdown(
                        f"**Chunk {idx}** — *{title}* (`{pub_no}`, `{src_type}`) — cosine distance: `{dist:.4f}`"
                    )
                    st.code(chunk.get("text", ""), language="text")
                    if idx < len(context):
                        st.divider()

    def run(self):
        self.render()


if __name__ == "__main__":
    app = RAGDashboard()
    app.run()
