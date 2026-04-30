# University Scraper

Agentic extraction pipeline for higher-education data. It targets **eleven universities** chosen to stress different real-world crawling and normalization problems—from large structured US catalogs to JavaScript-heavy Japanese portals, PDF-heavy Indian brochures, fragmented Nepali sites, bilingual Indonesian content, and a small Icelandic institution where sparse public data tests hallucination guards.

All extracted records are mapped to the internal JSON schema (**on the order of 150 fields per program/institution**). The canonical schema definition in this repository is [`old_scraper/university_schema_v8.json`](old_scraper/university_schema_v8.json) (not `schema_template.json`).

---

## Target universities

Use these **internal keys** with the CLI (`--universities`) and in configuration; they match `UNIVERSITY_REGISTRY` in [`old_scraper/pipeline.py`](old_scraper/pipeline.py).

| Key | University | Region | Architectural challenge (summary) |
|-----|------------|--------|-------------------------------------|
| `stanford` | Stanford University | USA | Massive, highly structured |
| `mit` | MIT | USA | Large US catalog patterns |
| `oxford` | University of Oxford | UK | Legacy / nested structures |
| `waseda` | Waseda University | Japan | JS/AJAX-heavy, Japanese-default UI |
| `iitb` | IIT Bombay | India | PDF / brochure-heavy |
| `tum` | Technical University of Munich | Germany | Large structured portal |
| `nus` | National University of Singapore | Singapore | Structured, high scale |
| `uct` | University of Cape Town | South Africa | Prospectus / news-driven patterns |
| `tribhuvan` | Tribhuvan University | Nepal | Fragmented portal, PDFs, weak HTML structure |
| `ugm` | Universitas Gadjah Mada | Indonesia | Bahasa Indonesia + English |
| `akureyri` | University of Akureyri | Iceland | Small footprint; hallucination risk on sparse data |

---

## Architecture: five-stage pipeline (north star)

The intended end-to-end flow is:

1. **Crawl URLs** — Seeds, internal link discovery, and prioritization ([`old_scraper/url_crawler.py`](old_scraper/url_crawler.py), [`old_scraper/discovery.py`](old_scraper/discovery.py)).
2. **Crawl content** — Fetch with the right renderer (plain HTTP, headless browser, PDF parser) ([`old_scraper/crawler_router.py`](old_scraper/crawler_router.py), incremental text store in [`old_scraper/save_index.py`](old_scraper/save_index.py)).
3. **Index** — **Qdrant** as the vector database for chunked text, with metadata (URL, university key, content hash) for filtered retrieval. *This integration is part of the target design; the current codebase persists extracted text under `local_crawl_store/` and does not yet connect to Qdrant.*
4. **SLM (retrieve + summarize)** — A small, efficient model for retrieval-grounded summarization and candidate field values before heavy JSON synthesis. *A dedicated named “SLM” stage is not fully isolated in code; routing and extractors in [`old_scraper/model_router.py`](old_scraper/model_router.py) and [`old_scraper/university_extractors.py`](old_scraper/university_extractors.py) partially cover this role today.*
5. **Groq or OpenRouter** — Strict structured extraction and null-field recovery using configured models ([`old_scraper/pipeline_config.yaml`](old_scraper/pipeline_config.yaml), especially `null_recovery`, `llm_routing`, and `llm_fallback`).

```mermaid
flowchart LR
  seeds[URL_seeds_and_discovery]
  fetch[Content_fetch_and_render]
  qdrant[Qdrant_index]
  slm[SLM_retrieve_summarize]
  llm[Groq_OpenRouter_JSON]
  out[record_json]
  seeds --> fetch --> qdrant --> slm --> llm --> out
```

---

## Implemented today vs planned

### Implemented today

- Orchestrator: [`old_scraper/main.py`](old_scraper/main.py) → [`old_scraper/pipeline.py`](old_scraper/pipeline.py) (`UniversityPipeline`).
- Agents: **CrawlAgent** (via `CrawlerRouter`), **ExtractAgent** (extractors + evidence, null recovery), verification / schema mapping toward outputs.
- Phases described in code: discovery → classification → render → extract → normalize → QA-style checks.
- Per-run outputs under `old_scraper/output/extract_<run_id>/<key>/`:
  - `record.json` — structured record
  - `evidence.json` — provenance for field candidates
  - `coverage_report.json` — completeness / coverage metrics
- Aggregated paths configured in [`old_scraper/pipeline_config.yaml`](old_scraper/pipeline_config.yaml): e.g. `output/university_data1.json`, `output/university_data.db`, `output/universities_json/`.
- Incremental crawl metadata: [`old_scraper/save_index.py`](old_scraper/save_index.py) writes `manifest.jsonl` with **`content_hash`** per page for change detection at the page level.

### Planned (architecture)

- **Qdrant** collections for chunked embeddings, university-scoped retrieval, and hash/version metadata.
- **Explicit SLM** step between vector retrieval and final large-model JSON.
- **Full data-drift service**: field-level diff on `record.json` for watched paths, automated re-extraction, and outbound notifications (see below).

Module-level file layout is documented in [`old_scraper/structure.md`](old_scraper/structure.md).

---

## Schema

- **File:** [`old_scraper/university_schema_v8.json`](old_scraper/university_schema_v8.json)
- **Notes:** The JSON header documents schema version, scoring notes, and conventions (e.g. `_id` / fp2-style identifiers, lowercase enums, deprecated fields such as `name_normalized` in favor of `nameClean`).

---

## Data drift and notifications (spec and direction)

University sites change often (fees, deadlines, requirements). The target behavior is:

1. Detect changes at the source (e.g. compare stored **content hashes** or normalized snippets per canonical URL—already feasible with [`save_index.py`](old_scraper/save_index.py) manifests).
2. When sources change, re-run or partially re-extract affected fields.
3. Compare previous vs new structured output with a **deep diff** on sensitive paths (e.g. `financials.*`, `admissions.*`).
4. Merge updates into the JSON artifact and emit a **notification**—initially a **console log** or a **Slack/Discord webhook** (mock or real URL from environment).

Field-level drift automation and webhooks are **not fully implemented** as a single subsystem; the README above describes the intended design so implementation can align with it.

---

## Quick start

From the repository root:

```bash
cd old_scraper
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Environment variables

Configuration uses [python-dotenv](https://pypi.org/project/python-dotenv/) (`load_dotenv` in the pipeline). Set at least:

| Variable | Purpose |
|----------|---------|
| `GROQ_API_KEY` | Groq API (translation config, model router, null recovery paths that use Groq) |
| `OPENROUTER_API_KEY` | OpenRouter fallback / routing when enabled in [`pipeline_config.yaml`](old_scraper/pipeline_config.yaml) |

Place a `.env` file in `old_scraper/` (or your working directory) with these keys. Optional: local **Ollama** is referenced under `llm_fallback.ollama` if you use that backend.

### Run the pipeline

```bash
cd old_scraper
python main.py
python main.py --universities stanford,mit
python main.py --config pipeline_config.yaml --log-level INFO --run-id my_run_01
```

**CLI options** (see [`old_scraper/main.py`](old_scraper/main.py)):

| Flag | Description |
|------|-------------|
| `--config` | Path to YAML config (default: `pipeline_config.yaml`) |
| `--universities` | Comma-separated keys (default: all in registry) |
| `--run-id` | Optional custom run id (default: timestamped `extract_YYYYMMDD_HHMMSS`) |
| `--log-level` | e.g. `DEBUG`, `INFO` |
| `--backfill-json` | Optional path to an existing JSON to back up and use as storage target |

### Standalone URL seeding

[`old_scraper/url_crawler.py`](old_scraper/url_crawler.py) maintains its own `UNIVERSITIES` list; many entries may be commented for local development. **Uncomment or align that list with the eleven keys above** when using it as a standalone URL crawler so seeds match the same institutions.

---

## Evaluation

Coverage and quality scripts live under [`old_scraper/scripts/`](old_scraper/scripts/) (e.g. [`evaluate_coverage.py`](old_scraper/scripts/evaluate_coverage.py)).

---

## Ethics and crawling

Respect each site’s `robots.txt`, terms of use, and applicable law. Use conservative rate limits (see `crawl` section in [`pipeline_config.yaml`](old_scraper/pipeline_config.yaml)) and avoid overloading small institutions’ servers.
