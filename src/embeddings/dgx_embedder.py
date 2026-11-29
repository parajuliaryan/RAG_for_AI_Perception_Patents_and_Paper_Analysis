"""
DGXEmbedder — OpenAI-compatible embedding client for the TH OWL DGX LLM Proxy.

Uses `EMBEDDER_RERANKER_API_KEY` against `https://llm-proxy-dgx.skim.th-owl.de/v1/embeddings`
to access `Qwen/embedding-8b` (4096-d) or `BAAI/bge-m3` (1024-d), with batching
and sliding-window RPM/TPM throttling + 429 exponential backoff.
"""

import time
from typing import List, Optional

import requests

import src.config as cfg
from src.embeddings.base_embedder import BaseEmbedder
from src.utils.dgx_client import DGXRateLimiter
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Dedicated limiter for the separate EMBEDDER_RERANKER_API_KEY quota
EMBED_DGX_LIMITER = DGXRateLimiter(
    max_rpm=9,
    max_tpm=45000,
    window_seconds=63.0,
    min_interval_seconds=6.5,
)


class DGXEmbedder(BaseEmbedder):
    """
    BaseEmbedder implementation backed by the TH OWL DGX proxy `/v1/embeddings`.
    """

    def __init__(
        self,
        model_name: str = cfg.DGX_EMBED_MODEL,
        api_key: Optional[str] = None,
        base_url: str = cfg.DGX_API_BASE,
        batch_size: int = 16,
        timeout: float = 120.0,
    ) -> None:
        self.model_name = model_name
        self.api_key = (api_key or cfg.EMBEDDER_RERANKER_API_KEY or "").strip()
        if not self.api_key:
            raise ValueError("EMBEDDER_RERANKER_API_KEY is not set in .env!")
        self.api_url = f"{base_url.rstrip('/')}/embeddings"
        self.batch_size = batch_size
        self.timeout = timeout
        self._limiter = EMBED_DGX_LIMITER

    def _embed_batch(self, batch: List[str], max_retries: int = 5) -> List[List[float]]:
        est_tokens = max(100, int(sum(len(t) for t in batch) / 3.5) + 50)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model_name, "input": batch}

        last_exc: Optional[Exception] = None
        for attempt in range(1, max_retries + 1):
            reservation = self._limiter.acquire(est_tokens)
            try:
                resp = requests.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise requests.HTTPError(
                        f"HTTP {resp.status_code}: {resp.text[:250]}",
                        response=resp,
                    )
                resp.raise_for_status()
                body = resp.json()
                usage = body.get("usage") or {}
                self._limiter.reconcile(reservation, usage.get("total_tokens"))
                # Sort by index to guarantee alignment with input order
                data = sorted(body.get("data", []), key=lambda x: x.get("index", 0))
                return [item["embedding"] for item in data]
            except Exception as exc:
                last_exc = exc
                err_str = str(exc).lower()
                retryable = any(
                    tok in err_str
                    for tok in ("429", "rate limit", "502", "503", "504", "timeout", "connection")
                )
                if retryable and attempt < max_retries:
                    backoff = 25.0 * attempt if "429" in err_str else 10.0 * attempt
                    logger.warning(
                        f"DGXEmbedder retry {attempt}/{max_retries} after error: {exc}. Sleeping {backoff:.0f}s..."
                    )
                    time.sleep(backoff)
                    continue
                raise

        raise last_exc  # pragma: no cover

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        total = len(texts)
        all_embeddings: List[List[float]] = []
        logger.info(
            f"Embedding {total} chunks with DGX proxy ({self.model_name}, batch_size={self.batch_size})..."
        )
        for start in range(0, total, self.batch_size):
            batch = texts[start : start + self.batch_size]
            vecs = self._embed_batch(batch)
            all_embeddings.extend(vecs)
            done = min(start + self.batch_size, total)
            print(f"  Embedded {done}/{total} chunks ({self.model_name})...", flush=True)
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        return self._embed_batch([text])[0]
