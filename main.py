"""
Startup entrypoint for the University extraction pipeline.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pipeline import UniversityPipeline, load_config


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-regional university extraction pipeline.")
    parser.add_argument(
        "--config",
        default="pipeline_config.yaml",
        help="Path to pipeline YAML config file.",
    )
    parser.add_argument(
        "--universities",
        default="",
        help="Comma-separated university keys to run (default: all).",
    )
    parser.add_argument(
        "--run-id",
        default="",
        help="Optional custom run ID.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    )
    parser.add_argument(
        "--backfill-json",
        default="",
        help="Optional existing JSON file to back up before running enrichment backfill.",
    )
    return parser.parse_args()


def _parse_targets(raw: str) -> Optional[list[str]]:
    if not raw.strip():
        return None
    return [k.strip() for k in raw.split(",") if k.strip()]


async def _run() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = load_config(args.config)
    if args.backfill_json:
        backfill_path = Path(args.backfill_json)
        if backfill_path.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            backup = backfill_path.with_suffix(backfill_path.suffix + f".bak_{stamp}")
            backup.write_text(backfill_path.read_text(encoding="utf-8"), encoding="utf-8")
            logging.info(f"Backfill backup created: {backup}")
        config.setdefault("storage", {})["json_path"] = str(backfill_path)
    pipeline = UniversityPipeline(config=config, run_id=args.run_id)
    targets = _parse_targets(args.universities)
    results = await pipeline.run(university_keys=targets)
    print(json.dumps(results, indent=2, ensure_ascii=False))

    failed = [k for k, v in results.items() if isinstance(v, dict) and v.get("error")]
    return 1 if failed else 0


def main() -> None:
    raise SystemExit(asyncio.run(_run()))


if __name__ == "__main__":
    main()
