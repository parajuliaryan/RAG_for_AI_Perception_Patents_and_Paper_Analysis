"""
Streamlit frontend for the AI Perception RAG Pipeline.

Responsibility: Read-only query interface and structured JSON output display.
Connected strictly to the manually curated 22-document benchmark vector store
(`data/vector_store_exp10`, embedded with `Qwen/embedding-8b`), completely
isolated from the automated API ingestion test store (`data/automated_ingestion_test/`).
"""

import streamlit as st
import src.config as cfg
from src.services.rag_service import RAGService


@st.cache_resource
def get_rag_service() -> RAGService:
    """Load the DGX-backed RAG service connected strictly to the manually curated benchmark DB."""
    return RAGService(
        use_dgx=True,
        vector_store_dir=str(cfg.VECTOR_STORE_EXP10_DIR),
    )


class RAGDashboard:
    def __init__(self):
        st.set_page_config(
            page_title="AI Perception RAG",
            page_icon="🔬",
            layout="centered",
        )
        self.service = get_rag_service()

    def _db_is_empty(self) -> bool:
        return self.service.get_db_count() == 0

    def render(self):
        # ── Header ──────────────────────────────────────────────────────────
        st.title("🔬 AI Perception RAG — Structured Extraction")
        st.caption(
            "Enter a technical research question. The system retrieves relevant chunks "
            "from the manually curated benchmark corpus and extracts a validated JSON analysis."
        )
        st.divider()

        # ── Empty DB warning ─────────────────────────────────────────────────
        if self._db_is_empty():
            st.warning(
                "⚠️ The manually curated vector store (`data/vector_store_exp10`) is empty. "
                "Run indexing via the CLI first:\n\n"
                "```bash\n"
                "docker exec rag-app python -m src.evaluation.run_exp10a --step index\n"
                "```",
                icon="⚠️",
            )
            return

        db_count = self.service.get_db_count()
        st.caption(
            f"🗄️ **Manually Curated Corpus (`vector_store_exp10`)**: **{db_count}** structural chunks "
            f"(22 docs: 11 papers, 11 patents — isolated from automated ingestion DB)  \n"
            f"⚙️ **Models:** `{self.service.active_embed_model}` (Embedder) · "
            f"`{self.service.active_gen_model}` (Generator via TH OWL DGX Proxy)"
        )

        # ── Query input ──────────────────────────────────────────────────────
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
                help="Constrain retrieval to academic papers or commercial patents.",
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

        # ── Results ──────────────────────────────────────────────────────────
        if run and query.strip():
            where_filter = None
            if source_filter == "Academic Papers Only":
                where_filter = {"source": "arxiv"}
            elif source_filter == "Patents Only":
                where_filter = {"source": "patent"}

            with st.spinner("Retrieving context and running structured LLM extraction..."):
                result = self.service.analyze_query(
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
