"""
Null-field recovery using Groq Structured Outputs.

Strategy:
1) strict JSON schema on GPT-OSS models for guaranteed structure.
2) fallback to groq/compound in JSON object mode for unresolved fields.
3) free-service fallback chain (OpenRouter free -> local Ollama) on quota/rate failures.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

from groq import Groq
from openai import OpenAI

logger = logging.getLogger(__name__)


class NullFieldRecoveryEngine:
    FIELD_FAMILY_HINTS: dict[str, str] = {
        "financials": "Focus on tuition, fees, room/board, aid percentages, and ISO currency codes.",
        "admissions_stats": "Focus on SAT/ACT percentile stats and acceptance metrics where explicitly stated.",
        "admissions.international_students": "Focus on visa type, visa requirement, language test policy, and waiver conditions.",
        "admissions": "Focus on deadlines, intakes, application fee/currency, and admission policy.",
        "accreditation": "Focus on accreditation body names, type, and validity years.",
        "academics": "Focus on student-faculty ratio and programme list buckets.",
        "outcomes": "Focus on graduation, employment, continuation, placement, and salary outcomes.",
        "student_life.enrollment": "Focus on enrollment counts and student population breakdowns.",
        "student_life": "Focus on semester start dates and student-life numeric facts.",
    }

    def __init__(self, config: dict):
        self.config = config
        rec = config.get("null_recovery", {})
        tr = config.get("translation", {})
        self.api_key = tr.get("api_key") or os.getenv("GROQ_API_KEY", "")
        self.strict_model = rec.get("strict_model", "openai/gpt-oss-20b")
        self.strict_models = set(rec.get("strict_supported_models", ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]))
        self.compound_model = rec.get("compound_model", "groq/compound")
        self.max_context_chars = int(rec.get("max_context_chars", 18000))
        self.max_fields_per_call = int(rec.get("max_fields_per_call", 20))
        self.client = Groq(api_key=self.api_key) if self.api_key else Groq()
        fallback = config.get("llm_fallback", {})
        self.fallback_enabled = bool(fallback.get("enabled", False))
        self.openrouter_cfg = fallback.get("openrouter", {})
        self.ollama_cfg = fallback.get("ollama", {})
        self.last_recovery_meta: dict[str, Any] = {}
        self.groq_compound_retries = int(rec.get("groq_compound_retries", 2))
        self.groq_compound_retry_base_seconds = float(rec.get("groq_compound_retry_base_seconds", 2.0))

    def recover_fields(self, profile, semantic_docs: list[dict], missing_fields: list[str]) -> dict[str, Any]:
        self.last_recovery_meta = {
            "provider": "none",
            "stage": "none",
            "reason": "not_started",
            "attempted_fields": list(missing_fields or []),
            "recovered_fields": 0,
        }
        if not missing_fields:
            return {}
        missing = list(missing_fields)
        context = self._build_context(semantic_docs)
        if not context.strip():
            self.last_recovery_meta.update({"reason": "empty_context"})
            return {}

        recovered: dict[str, Any] = {}
        grouped = self._group_fields_by_family(missing)
        for family, fields in grouped.items():
            fields = fields[: self.max_fields_per_call]
            hint = self._family_hint(family)
            strict = self._recover_strict(profile.name, context, fields, family_hint=hint)
            recovered.update(strict)
            unresolved = [f for f in fields if f not in strict]
            if unresolved:
                recovered.update(
                    self._recover_compound(
                        profile.name,
                        context,
                        unresolved,
                        family_hint=hint,
                    )
                )
        if recovered and self.last_recovery_meta.get("reason") in {"not_started", "strict_failed"}:
            self.last_recovery_meta.update(
                {
                    "provider": self.last_recovery_meta.get("provider", "groq"),
                    "stage": self.last_recovery_meta.get("stage", "strict"),
                    "reason": "recovered_with_family_decomposition",
                }
            )
        self.last_recovery_meta["recovered_fields"] = len(recovered)
        return recovered

    @staticmethod
    def _group_fields_by_family(fields: list[str]) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for field in fields:
            family = field.split(".", 1)[0]
            if field.startswith("admissions.international_students."):
                family = "admissions.international_students"
            elif field.startswith("student_life.enrollment."):
                family = "student_life.enrollment"
            grouped.setdefault(family, []).append(field)
        return grouped

    def _family_hint(self, family: str) -> str:
        return self.FIELD_FAMILY_HINTS.get(family, "Extract only explicitly stated facts from context.")

    def _build_context(self, semantic_docs: list[dict]) -> str:
        chunks: list[str] = []
        for doc in semantic_docs[:20]:
            url = doc.get("_source_url", "")
            page_meta = doc.get("page_meta", {})
            title = page_meta.get("title") or page_meta.get("url") or ""
            chunks.append(f"URL: {url}\nTITLE: {title}")
            for section in doc.get("sections", [])[:8]:
                stitle = section.get("title", "")
                paras = " ".join(section.get("paragraphs", [])[:2])
                chunks.append(f"SECTION: {stitle}\n{paras}")
            for table in doc.get("tables", [])[:4]:
                headers = table.get("headers", [])
                rows = table.get("rows", [])[:3]
                chunks.append(f"TABLE HEADERS: {headers}\nTABLE ROWS: {rows}")
        text = "\n\n".join(chunks)
        return text[: self.max_context_chars]

    def _recover_strict(
            self,
            university_name: str,
            context: str,
            fields: list[str],
            family_hint: str = "",
    ) -> dict[str, Any]:
        model = self.strict_model if self.strict_model in self.strict_models else "openai/gpt-oss-20b"
        schema = {
            "type": "object",
            "properties": {
                "field_values": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "field": {"type": "string"},
                            "value": {"type": ["string", "number", "boolean", "null"]},
                            "confidence": {"type": "number"},
                            "evidence": {"type": "string"},
                        },
                        "required": ["field", "value", "confidence", "evidence"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["field_values"],
            "additionalProperties": False,
        }

        prompt = (
            f"University: {university_name}\n"
            f"Recover only these missing schema fields: {fields}\n"
            "Rules:\n"
            "- If not directly supported in context, set value to null.\n"
            "- Do not infer from external knowledge.\n"
            "- Return primitive value types only (string/number/boolean/null).\n"
            "- Keep confidence between 0 and 1.\n\n"
            f"Family guidance: {family_hint}\n\n"
            f"Context:\n{context}"
        )

        try:
            resp = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Extract structured university facts from given context only."},
                    {"role": "user", "content": prompt},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "null_field_recovery", "strict": True, "schema": schema},
                },
            )
            payload = json.loads((resp.choices[0].message.content or "{}"))
        except Exception as exc:
            logger.warning(f"Strict recovery failed: {exc}")
            self.last_recovery_meta.update(
                {
                    "provider": "groq",
                    "stage": "strict",
                    "reason": "strict_failed",
                    "error": str(exc),
                }
            )
            return {}
        return self._parse_payload(payload, set(fields))

    def _recover_compound(
            self,
            university_name: str,
            context: str,
            fields: list[str],
            family_hint: str = "",
    ) -> dict[str, Any]:
        prompt = (
            f"University: {university_name}\n"
            f"Missing fields: {fields}\n"
            "Return JSON with key `field_values` as array of objects: "
            "{field, value, confidence, evidence}. If unknown, value must be null.\n\n"
            f"Family guidance: {family_hint}\n\n"
            f"Context:\n{context}"
        )
        payload = self._recover_json_with_groq(prompt, self.compound_model)
        if payload:
            self.last_recovery_meta.update(
                {
                    "provider": "groq",
                    "stage": "compound",
                    "reason": "compound_success",
                }
            )
            return self._parse_payload(payload, set(fields))

        if self.fallback_enabled:
            payload = self._recover_json_with_openrouter(prompt)
            if payload:
                self.last_recovery_meta.update(
                    {
                        "provider": "openrouter",
                        "stage": "fallback",
                        "reason": "openrouter_success",
                    }
                )
                return self._parse_payload(payload, set(fields))

            payload = self._recover_json_with_ollama(prompt)
            if payload:
                self.last_recovery_meta.update(
                    {
                        "provider": "ollama",
                        "stage": "fallback",
                        "reason": "ollama_success",
                    }
                )
                return self._parse_payload(payload, set(fields))
            self.last_recovery_meta.update(
                {
                    "provider": "none",
                    "stage": "fallback",
                    "reason": "all_fallbacks_failed",
                }
            )
        else:
            self.last_recovery_meta.update(
                {
                    "provider": "none",
                    "stage": "compound",
                    "reason": "fallback_disabled",
                }
            )
        return {}

    def _recover_json_with_groq(self, prompt: str, model: str) -> dict[str, Any]:
        attempts = max(1, self.groq_compound_retries + 1)
        for attempt in range(1, attempts + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "Output valid JSON only."},
                        {"role": "user", "content": prompt},
                    ],
                    response_format={"type": "json_object"},
                )
                payload = json.loads((resp.choices[0].message.content or "{}"))
                msg = resp.choices[0].message
                if getattr(msg, "executed_tools", None):
                    logger.info(f"Compound executed tools count: {len(msg.executed_tools)}")
                return payload if isinstance(payload, dict) else {}
            except Exception as exc:
                msg = str(exc)
                is_rate_limit = "429" in msg or "rate_limit" in msg.lower() or "Too Many Requests" in msg
                if is_rate_limit and attempt < attempts:
                    delay = self.groq_compound_retry_base_seconds * attempt
                    logger.warning(
                        f"Compound fallback failed on Groq (attempt {attempt}/{attempts}) with 429; "
                        f"retrying in {delay:.2f}s: {exc}"
                    )
                    time.sleep(delay)
                    continue
                logger.warning(f"Compound fallback failed on Groq: {exc}")
                self.last_recovery_meta["groq_compound_error"] = str(exc)
                return {}
        return {}

    def _recover_json_with_openrouter(self, prompt: str) -> dict[str, Any]:
        if not self.openrouter_cfg.get("enabled", False):
            return {}
        api_key = self.openrouter_cfg.get("api_key") or os.getenv("OPENROUTER_API_KEY", "")
        if not api_key:
            return {}
        base_url = self.openrouter_cfg.get("base_url", "https://openrouter.ai/api/v1")
        primary_model = self.openrouter_cfg.get("model", "openrouter/free")
        model_candidates = [primary_model] + list(self.openrouter_cfg.get("models", []))
        try:
            client = OpenAI(base_url=base_url, api_key=api_key)
            seen: set[str] = set()
            for model in model_candidates:
                if not model or model in seen:
                    continue
                seen.add(model)
                try:
                    resp = client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": "Output valid JSON only."},
                            {"role": "user", "content": prompt},
                        ],
                        response_format={"type": "json_object"},
                        tools=[{"type": "openrouter:web_search"}, {"type": "openrouter:web_fetch"}]
                    )
                    payload = json.loads((resp.choices[0].message.content or "{}"))
                    if isinstance(payload, dict):
                        return payload
                except Exception as model_exc:
                    self.last_recovery_meta.setdefault("openrouter_attempts", []).append(
                        {"model": model, "error": str(model_exc)}
                    )
                    continue
            return {}
        except Exception as exc:
            logger.warning(f"OpenRouter free fallback failed: {exc}")
            self.last_recovery_meta["openrouter_error"] = str(exc)
            return {}

    def _recover_json_with_ollama(self, prompt: str) -> dict[str, Any]:
        if not self.ollama_cfg.get("enabled", False):
            return {}
        base_url = self.ollama_cfg.get("base_url", "http://localhost:11434/v1")
        api_key = self.ollama_cfg.get("api_key", "ollama")
        model = self.ollama_cfg.get("model", "gpt-oss:20b")
        try:
            client = OpenAI(base_url=base_url, api_key=api_key)
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Output valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
            )
            payload = json.loads((resp.choices[0].message.content or "{}"))
            return payload if isinstance(payload, dict) else {}
        except Exception as exc:
            logger.warning(f"Ollama fallback failed: {exc}")
            self.last_recovery_meta["ollama_error"] = str(exc)
            return {}

    @staticmethod
    def _parse_payload(payload: dict, allowed_fields: set[str]) -> dict[str, Any]:
        recovered: dict[str, Any] = {}
        for item in payload.get("field_values", []):
            field = item.get("field")
            value = item.get("value")
            confidence = float(item.get("confidence", 0.0) or 0.0)
            if not field or field not in allowed_fields:
                continue
            if value is None:
                continue
            if confidence < 0.55:
                continue
            recovered[field] = value
        return recovered
