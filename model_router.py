"""
Groq model discovery and routing utilities.

This module fetches live model availability from Groq and chooses effective
models for task classes (cheap normalization, ambiguity handling, translation).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

import httpx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelMeta:
    model_id: str
    speed_tps: int
    input_cost_per_million: float
    output_cost_per_million: float
    context_window: int
    max_completion_tokens: int


# Known candidate models from your routing sheet.
KNOWN_MODELS: dict[str, ModelMeta] = {
    "llama-3.1-8b-instant": ModelMeta(
        model_id="llama-3.1-8b-instant",
        speed_tps=560,
        input_cost_per_million=0.05,
        output_cost_per_million=0.08,
        context_window=131072,
        max_completion_tokens=131072,
    ),
    "llama-3.3-70b-versatile": ModelMeta(
        model_id="llama-3.3-70b-versatile",
        speed_tps=280,
        input_cost_per_million=0.59,
        output_cost_per_million=0.79,
        context_window=131072,
        max_completion_tokens=32768,
    ),
    "openai/gpt-oss-120b": ModelMeta(
        model_id="openai/gpt-oss-120b",
        speed_tps=500,
        input_cost_per_million=0.15,
        output_cost_per_million=0.60,
        context_window=131072,
        max_completion_tokens=65536,
    ),
    "openai/gpt-oss-20b": ModelMeta(
        model_id="openai/gpt-oss-20b",
        speed_tps=1000,
        input_cost_per_million=0.075,
        output_cost_per_million=0.30,
        context_window=131072,
        max_completion_tokens=65536,
    ),
}


class GroqModelRouter:
    API_URL = "https://api.groq.com/openai/v1/models"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")

    def fetch_available_models(self) -> list[str]:
        """Fetch all models currently available for the API key."""
        if not self.api_key:
            logger.warning("GROQ_API_KEY missing; using static routing defaults.")
            return []

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = httpx.get(self.API_URL, headers=headers, timeout=20.0)
            response.raise_for_status()
            payload = response.json()
            data = payload.get("data", [])
            model_ids = [
                item.get("id", "")
                for item in data
                if item.get("id") and bool(item.get("active", True))
            ]
            filtered = sorted([mid for mid in model_ids if self._is_chat_candidate(mid)])
            logger.debug(f"Fetched {len(model_ids)} Groq models, {len(filtered)} chat candidates.")
            return filtered
        except Exception as exc:  # pragma: no cover
            logger.warning(f"Unable to fetch Groq models: {exc}")
            return []

    @staticmethod
    def _is_chat_candidate(model_id: str) -> bool:
        text = model_id.lower()
        blocked = ("whisper", "prompt-guard", "safeguard", "orpheus")
        return not any(token in text for token in blocked)

    def build_runtime_routing(self, configured: dict) -> dict:
        """
        Build effective llm_routing from configured preferences + live availability.
        """
        available = set(self.fetch_available_models())
        configured_candidates = configured.get("candidate_models", list(KNOWN_MODELS.keys()))
        candidate_pool = [mid for mid in configured_candidates if mid in KNOWN_MODELS]
        if not candidate_pool:
            candidate_pool = list(KNOWN_MODELS.keys())
        available_known = [mid for mid in candidate_pool if not available or mid in available]
        if not available_known:
            available_known = list(KNOWN_MODELS.keys())

        extraction_cfg = configured.get("extraction", {})
        translation_cfg = configured.get("translation", {})

        # Fallback selectors by task class.
        extraction_fast_order = [
            extraction_cfg.get("normalizer_model"),
            "llama-3.1-8b-instant",
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
        ]
        extraction_heavy_order = [
            extraction_cfg.get("ambiguity_model"),
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "llama-3.1-8b-instant",
        ]
        translation_cheap_order = [
            translation_cfg.get("cheap_model"),
            "llama-3.1-8b-instant",
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
        ]
        translation_hard_order = [
            translation_cfg.get("hard_language_model"),
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "llama-3.1-8b-instant",
        ]

        def pick(order: list[Optional[str]]) -> str:
            for candidate in order:
                if candidate and candidate in available_known:
                    return candidate
            return available_known[0]

        return {
            "available_models": sorted(available_known),
            "extraction": {
                "normalizer_model": pick(extraction_fast_order),
                "ambiguity_model": pick(extraction_heavy_order),
                "ambiguity_confidence_threshold": extraction_cfg.get("ambiguity_confidence_threshold", 0.72),
            },
            "translation": {
                "cheap_model": pick(translation_cheap_order),
                "hard_language_model": pick(translation_hard_order),
            },
        }

