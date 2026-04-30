"""
Utility script to list Groq-available models and effective routing choices.

Usage:
  python3 get_groq_models.py
"""

from __future__ import annotations

import json

from model_router import GroqModelRouter
from pipeline import load_config


def main() -> None:
    config = load_config("pipeline_config.yaml")
    router = GroqModelRouter(api_key=config.get("translation", {}).get("api_key", ""))
    available = router.fetch_available_models()
    effective = config.get("llm_routing_effective", {})

    print(json.dumps({"available_models": available, "effective_routing": effective}, indent=2))


if __name__ == "__main__":
    main()

