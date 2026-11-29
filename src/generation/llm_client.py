"""
GenerationPipeline — LLM client with structured output enforcement.

Supports both:
  1. Official TH OWL DGX LLM Proxy (`Qwen/Qwen3.8-27B` via RateLimitedChatOpenAI,
     with `enable_thinking=False` for deterministic JSON Schema structured output).
  2. Legacy local/tunneled Ollama (`ChatOllama` with `.with_structured_output()`).

Temperature is fixed at 0.0 for deterministic, hallucination-resistant extraction.
"""

import json
import re
from typing import Any, Dict, List, Optional

from langchain_ollama import ChatOllama

import src.config as cfg
from src.generation.prompts import build_extraction_prompt
from src.schemas.response import FinalOutputSchema
from src.utils.dgx_client import _strip_markdown_fences, build_dgx_chat_model
from src.utils.logger import get_logger

logger = get_logger(__name__)


class GenerationPipeline:
    """
    Wraps the configured LLM (TH OWL DGX Proxy or Ollama) and enforces
    Pydantic FinalOutputSchema structured output.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        use_dgx: bool = True,
    ) -> None:
        self.use_dgx = use_dgx and bool(cfg.DGX_API_KEY)
        if self.use_dgx:
            self.model_name = model_name or cfg.DGX_GENERATOR_MODEL
            logger.info(
                f"Initializing GenerationPipeline (DGX Proxy) | model='{self.model_name}' | base='{cfg.DGX_API_BASE}'"
            )
            extra_body = (
                {"chat_template_kwargs": {"enable_thinking": False}}
                if "qwen3" in self.model_name.lower()
                else None
            )
            self.base_llm = build_dgx_chat_model(
                model_name=self.model_name,
                temperature=0.0,
                timeout=240.0,
                max_tokens=4096,
                extra_body=extra_body,
            )
            self.structured_llm = self.base_llm.with_structured_output(
                FinalOutputSchema,
                method="json_schema",
            )
        else:
            self.model_name = model_name or cfg.GENERATOR_MODEL
            logger.info(
                f"Initializing GenerationPipeline (Ollama) | model='{self.model_name}' | host='{cfg.OLLAMA_HOST}'"
            )
            self.base_llm = ChatOllama(
                model=self.model_name,
                base_url=cfg.OLLAMA_HOST,
                temperature=0.0,
                num_ctx=16384,
                num_thread=16,
            )
            self.structured_llm = self.base_llm.with_structured_output(FinalOutputSchema)

    def generate(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
    ) -> FinalOutputSchema:
        """
        Builds the grounded prompt and invokes the structured LLM.
        """
        prompt = build_extraction_prompt(query=query, context_chunks=context_chunks)
        logger.info(f"Invoking LLM ({self.model_name}) for structured extraction...")

        callbacks = []
        if cfg.ENABLE_OPIK:
            try:
                from opik.integrations.langchain import OpikTracer

                callbacks.append(OpikTracer())
                logger.debug("Opik tracing enabled for this generation step.")
            except ImportError:
                logger.warning("Opik is enabled but not installed. Run 'pip install opik'.")

        invoke_cfg = {"callbacks": callbacks} if callbacks else {}

        try:
            result = self.structured_llm.invoke(prompt, config=invoke_cfg)
            if not isinstance(result, FinalOutputSchema):
                result = FinalOutputSchema.model_validate(result)
            logger.info("LLM extraction complete.")
            return result
        except Exception as exc:
            if not self.use_dgx:
                raise
            logger.warning(
                f"json_schema structured output failed ({exc}); falling back to prompt-guided JSON..."
            )
            schema_hint = (
                "\n\nOUTPUT FORMAT REQUIREMENT:\n"
                "Respond with ONLY a single valid JSON object matching this exact JSON Schema "
                "(no markdown fences, no commentary outside the JSON):\n"
                f"{json.dumps(FinalOutputSchema.model_json_schema(), indent=2)}\n"
            )
            raw_msg = self.base_llm.invoke(prompt + schema_hint, config=invoke_cfg)
            raw = _strip_markdown_fences(str(raw_msg.content))
            try:
                return FinalOutputSchema.model_validate_json(raw)
            except Exception:
                match = re.search(r"\{.*\}", raw, re.DOTALL)
                if match:
                    return FinalOutputSchema.model_validate_json(match.group(0))
                raise
