"""
Rate-limited OpenAI-compatible client for the TH OWL DGX LLM Proxy
(`https://llm-proxy-dgx.skim.th-owl.de/v1`).

Enforces strict sliding-window RPM and TPM throttling (defaulting to <= 12 RPM
and <= 48,000 TPM as a safety buffer under the proxy's 16 RPM / 60,000 TPM
quota) plus exponential backoff on transient HTTP 429 / 5xx errors.

Provides:
  - `DGXRateLimiter`          — shared thread-safe 60s sliding-window limiter
  - `RateLimitedChatOpenAI`   — LangChain ChatOpenAI wrapper for RAGAS / pipelines
  - `DGXOpikJudgeModel`       — OpikBaseModel adapter for Opik AnswerRelevance & GEval
"""

import asyncio
import json
import re
import threading
import time
from collections import deque
from types import SimpleNamespace
from typing import Any, Deque, Dict, List, Optional, Tuple, Type

from langchain_openai import ChatOpenAI
from opik.evaluation.models import OpikBaseModel
from pydantic import BaseModel, Field, PrivateAttr, field_validator

import src.config as cfg
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DGXRateLimiter:
    """
    Thread-safe 60-second sliding-window RPM + TPM rate limiter.
    """

    def __init__(
        self,
        max_rpm: int = cfg.DGX_RPM_LIMIT,
        max_tpm: int = cfg.DGX_TPM_LIMIT,
        window_seconds: float = 63.0,
        min_interval_seconds: float = 6.5,
    ) -> None:
        self.max_rpm = max_rpm
        self.max_tpm = max_tpm
        self.window_seconds = window_seconds
        self.min_interval_seconds = min_interval_seconds
        self._lock = threading.Lock()
        self._events: Deque[Tuple[float, int]] = deque()
        self._last_request_ts: float = 0.0
        self.total_requests: int = 0
        self.total_tokens: int = 0

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    def acquire(self, estimated_tokens: int) -> Tuple[float, int]:
        """
        Blocks until both RPM and TPM budgets allow a request of `estimated_tokens`.
        Returns the reservation `(timestamp, estimated_tokens)` so the caller can
        later reconcile with actual API token usage.
        """
        # Clamp single-request estimate so a massive prompt never deadlocks forever
        est = max(100, min(estimated_tokens, self.max_tpm - 1000))

        while True:
            sleep_for = 0.0
            with self._lock:
                now = time.monotonic()
                self._prune(now)

                used_reqs = len(self._events)
                used_toks = sum(tok for _, tok in self._events)

                # 1. Enforce minimum spacing between consecutive requests
                since_last = now - self._last_request_ts
                if self._last_request_ts > 0 and since_last < self.min_interval_seconds:
                    sleep_for = max(sleep_for, self.min_interval_seconds - since_last)

                # 2. Enforce sliding-window RPM
                if used_reqs >= self.max_rpm and self._events:
                    oldest_ts = self._events[0][0]
                    sleep_for = max(sleep_for, (oldest_ts + self.window_seconds) - now + 0.5)

                # 3. Enforce sliding-window TPM
                if (used_toks + est > self.max_tpm) and self._events:
                    # Wait until enough older events expire to free the needed tokens
                    needed = (used_toks + est) - self.max_tpm
                    freed = 0
                    target_ts = self._events[0][0]
                    for ts, tok in self._events:
                        freed += tok
                        target_ts = ts
                        if freed >= needed:
                            break
                    sleep_for = max(sleep_for, (target_ts + self.window_seconds) - now + 0.5)

                if sleep_for <= 0.0:
                    entry = (now, est)
                    self._events.append(entry)
                    self._last_request_ts = now
                    self.total_requests += 1
                    self.total_tokens += est
                    return entry

            logger.info(
                f"DGXRateLimiter pausing {sleep_for:.1f}s "
                f"(window: {used_reqs}/{self.max_rpm} RPM, {used_toks}/{self.max_tpm} TPM, next~{est} tok)"
            )
            time.sleep(min(sleep_for, 15.0))

    def reconcile(self, reservation: Tuple[float, int], actual_tokens: Optional[int]) -> None:
        """
        Replaces the estimated token count with the actual usage reported by the API.
        """
        if actual_tokens is None or actual_tokens <= 0:
            return
        with self._lock:
            ts, est = reservation
            for idx in range(len(self._events) - 1, -1, -1):
                if self._events[idx][0] == ts and self._events[idx][1] == est:
                    self._events[idx] = (ts, actual_tokens)
                    self.total_tokens += actual_tokens - est
                    break


# Shared module-level rate limiter so RAGAS & Opik share the same quota window
SHARED_DGX_LIMITER = DGXRateLimiter()


def _estimate_messages_tokens(messages: Any) -> int:
    """Conservative token estimate (~3.5 chars/token + 500 completion buffer)."""
    total_chars = 0
    if isinstance(messages, str):
        total_chars = len(messages)
    elif isinstance(messages, list):
        for m in messages:
            if hasattr(m, "content"):
                total_chars += len(str(m.content))
            elif isinstance(m, dict):
                total_chars += len(str(m.get("content", "")))
            else:
                total_chars += len(str(m))
    else:
        total_chars = len(str(messages))
    return int(total_chars / 3.5) + 500


def _extract_actual_tokens(result: Any) -> Optional[int]:
    """Extracts total_tokens from a LangChain ChatResult if available."""
    try:
        if hasattr(result, "llm_output") and isinstance(result.llm_output, dict):
            tu = result.llm_output.get("token_usage") or {}
            if "total_tokens" in tu:
                return int(tu["total_tokens"])
        if hasattr(result, "generations") and result.generations:
            msg = getattr(result.generations[0], "message", None)
            um = getattr(msg, "usage_metadata", None)
            if isinstance(um, dict) and "total_tokens" in um:
                return int(um["total_tokens"])
    except Exception:
        pass
    return None


def _strip_markdown_fences(text: str) -> str:
    """Strips ```json ... ``` wrappers if a model emits fenced JSON."""
    cleaned = text.strip()
    m = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", cleaned, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return cleaned


class RateLimitedChatOpenAI(ChatOpenAI):
    """
    ChatOpenAI subclass wired to the TH OWL DGX proxy with:
      - Sliding-window RPM & TPM rate limiting
      - Automatic 429 / transient error backoff retries
      - Sync-to-async bridging to prevent Windows/Docker asyncio deadlocks in RAGAS
    """

    _limiter: DGXRateLimiter = PrivateAttr(default_factory=lambda: SHARED_DGX_LIMITER)
    _max_429_retries: int = PrivateAttr(default=5)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        # Always enforce n=1 to avoid vLLM multi-candidate errors in RAGAS
        if "n" in kwargs and kwargs["n"] != 1:
            kwargs["n"] = 1

        est_tokens = _estimate_messages_tokens(messages)
        last_exc: Optional[Exception] = None

        for attempt in range(1, self._max_429_retries + 1):
            reservation = self._limiter.acquire(est_tokens)
            try:
                result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                actual = _extract_actual_tokens(result)
                self._limiter.reconcile(reservation, actual)
                return result
            except Exception as exc:
                last_exc = exc
                err_str = str(exc).lower()
                is_rate_limit = "429" in err_str or "rate limit" in err_str or "too many requests" in err_str
                is_transient = any(code in err_str for code in ("502", "503", "504", "timeout", "connection"))

                if (is_rate_limit or is_transient) and attempt < self._max_429_retries:
                    backoff = 25.0 * attempt if is_rate_limit else 10.0 * attempt
                    logger.warning(
                        f"DGX proxy error on attempt {attempt}/{self._max_429_retries}: {exc}. "
                        f"Backing off {backoff:.0f}s..."
                    )
                    time.sleep(backoff)
                    continue
                raise

        raise last_exc  # pragma: no cover

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        sync_run_manager = run_manager.get_sync() if run_manager else None
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: self._generate(messages, stop, sync_run_manager, **kwargs),
        )


def build_dgx_chat_model(
    model_name: str = cfg.DGX_JUDGE_MODEL,
    temperature: float = 0.0,
    timeout: float = 180.0,
    max_tokens: Optional[int] = 2048,
    limiter: Optional[DGXRateLimiter] = None,
    extra_body: Optional[Dict[str, Any]] = None,
) -> RateLimitedChatOpenAI:
    """Factory creating a RateLimitedChatOpenAI pointing at the TH OWL DGX proxy."""
    if not cfg.DGX_API_KEY:
        raise ValueError("DGX_API_KEY is not set in .env! Please obtain a key from https://dgxbot.skim.th-owl.de/")

    kwargs: Dict[str, Any] = dict(
        model=model_name,
        api_key=cfg.DGX_API_KEY,
        base_url=cfg.DGX_API_BASE,
        temperature=temperature,
        timeout=timeout,
        max_tokens=max_tokens,
        max_retries=0,  # Handled explicitly by RateLimitedChatOpenAI with rate-limiter awareness
    )
    if extra_body:
        kwargs["extra_body"] = extra_body

    llm = RateLimitedChatOpenAI(**kwargs)
    if limiter is not None:
        llm._limiter = limiter
    return llm


class _AnswerRelevanceFallbackSchema(BaseModel):
    answer_relevance_score: float = Field(
        ...,
        description="Score between 0.0 and 1.0 indicating how well the output answers the question.",
    )
    reason: str = Field(
        ...,
        description="Concise explanation justifying the assigned answer relevance score.",
    )

    @field_validator("answer_relevance_score")
    @classmethod
    def _normalize_score(cls, v: float) -> float:
        val = float(v)
        if 1.0 < val <= 10.0:
            val = val / 10.0
        elif val > 10.0:
            val = val / 100.0
        return max(0.0, min(1.0, val))


class _GEvalFallbackSchema(BaseModel):
    score: int = Field(
        ...,
        description="Integer score between 0 and 10 based on the evaluation criteria and chain-of-thought steps.",
    )
    reason: str = Field(
        ...,
        description="Detailed rationale explaining the score based on the evaluation steps.",
    )

    @field_validator("score", mode="before")
    @classmethod
    def _clamp_int_score(cls, v: Any) -> int:
        val = int(round(float(v)))
        return max(0, min(10, val))


class DGXOpikJudgeModel(OpikBaseModel):
    """
    OpikBaseModel adapter backed by RateLimitedChatOpenAI on the TH OWL DGX proxy.
    """

    def __init__(
        self,
        model_name: str = cfg.DGX_JUDGE_MODEL,
        temperature: float = 0.0,
        timeout: float = 180.0,
    ) -> None:
        super().__init__(model_name=model_name)
        logger.info(
            f"Initializing DGXOpikJudgeModel | model='{model_name}' | base='{cfg.DGX_API_BASE}'"
        )
        self._llm = build_dgx_chat_model(
            model_name=model_name,
            temperature=temperature,
            timeout=timeout,
            max_tokens=4096,
        )

    def _detect_schema(
        self,
        prompt_text: str,
        response_format: Optional[Type[BaseModel]] = None,
    ) -> Optional[Type[BaseModel]]:
        if (
            response_format is not None
            and isinstance(response_format, type)
            and issubclass(response_format, BaseModel)
        ):
            return response_format

        if "answer_relevance_score" in prompt_text:
            return _AnswerRelevanceFallbackSchema

        prompt_lower = prompt_text.lower()
        if '"score"' in prompt_lower and '"reason"' in prompt_lower and "json" in prompt_lower:
            return _GEvalFallbackSchema

        return None

    def _invoke_with_optional_schema(
        self,
        payload: Any,
        combined_text: str,
        response_format: Optional[Type[BaseModel]] = None,
    ) -> str:
        schema = self._detect_schema(combined_text, response_format)
        if schema is not None:
            try:
                structured_llm = self._llm.with_structured_output(schema, method="json_mode")
                result = structured_llm.invoke(payload)
                if isinstance(result, BaseModel):
                    return result.model_dump_json()
                return json.dumps(result)
            except Exception as exc:
                logger.warning(
                    f"DGX structured output failed ({exc}); falling back to raw JSON parse."
                )
                response = self._llm.invoke(payload)
                raw = _strip_markdown_fences(str(response.content))
                try:
                    parsed = schema.model_validate_json(raw)
                    return parsed.model_dump_json()
                except Exception:
                    # Extract first JSON object substring if surrounded by prose
                    match = re.search(r"\{.*\}", raw, re.DOTALL)
                    if match:
                        try:
                            parsed = schema.model_validate_json(match.group(0))
                            return parsed.model_dump_json()
                        except Exception:
                            # Handle unescaped inner quotes in Gemma-4 GEval JSON fallback
                            if schema is _GEvalFallbackSchema or "geval" in getattr(schema, "__name__", "").lower():
                                m_score = re.search(r'"score"\s*:\s*(\d+(?:\.\d+)?)', match.group(0))
                                m_reason = re.search(r'"reason"\s*:\s*"(.*)"\s*\}', match.group(0), re.DOTALL)
                                if m_score:
                                    parsed = _GEvalFallbackSchema(
                                        score=float(m_score.group(1)),
                                        reason=(m_reason.group(1).strip() if m_reason else raw[:500]),
                                    )
                                    return parsed.model_dump_json()
                    return raw

        response = self._llm.invoke(payload)
        return str(response.content)

    def generate_string(
        self,
        input: str,
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs: Any,
    ) -> str:
        return self._invoke_with_optional_schema(input, input, response_format)

    def generate_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        combined_text = "\n\n".join(str(msg.get("content", "")) for msg in messages)
        content = self._invoke_with_optional_schema(messages, combined_text, response_format)
        return {"role": "assistant", "content": content}

    def generate_provider_response(
        self,
        messages: List[Dict[str, Any]],
        **kwargs: Any,
    ) -> Any:
        response_format = kwargs.get("response_format")
        chat_turn = self.generate_chat_completion(
            messages=messages,
            response_format=response_format,
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=chat_turn["content"], role="assistant"),
                    logprobs=None,
                )
            ]
        )

    async def agenerate_string(
        self,
        input: str,
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs: Any,
    ) -> str:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.generate_string(input=input, response_format=response_format, **kwargs),
        )

    async def agenerate_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.generate_chat_completion(
                messages=messages,
                response_format=response_format,
                **kwargs,
            ),
        )

    async def agenerate_provider_response(
        self,
        messages: List[Dict[str, Any]],
        **kwargs: Any,
    ) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.generate_provider_response(messages=messages, **kwargs),
        )
