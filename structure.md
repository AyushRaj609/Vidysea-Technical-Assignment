The directory represents a **modular data extraction pipeline** for higher education institutions (HEIs). The structure is organized around **crawl → parse → extract → validate → store → evaluate** stages.

---

## 1. Root-Level Modules (Core Pipeline Logic)

* `main.py`
  Entry point. Orchestrates the pipeline execution.

* `pipeline.py`
  Central workflow manager. Connects all components (crawler → parser → extractor → storage).

* `pipeline_config.yaml`
  Configuration file (models, crawling rules, retries, etc.).

---

## 2. Crawling & Discovery Layer

* `crawler_router.py`
  Routes crawling strategy (static vs dynamic pages, site-specific logic).

* `discovery.py`
  Finds relevant URLs/pages (admissions, programs, faculty, etc.).

---

## 3. Parsing & Language Handling

* `html_parser.py`
  Converts raw HTML into structured intermediate format.

* `language_handler.py`
  Handles multilingual content (translation, normalization).

---

## 4. LLM & Model Management

* `model_router.py`
  Chooses which LLM to use per task (cost vs accuracy tradeoff).

* `get_groq_models.py`
  Fetches/handles available Groq-hosted models.

* `llm_recovery.py`
  Retry + fallback logic when LLM extraction fails.

---

## 5. Extraction & Schema Mapping

* `university_extractors.py`
  Core extraction logic (programs, fees, rankings, etc.).

* `schema_mapper.py`
  Maps extracted data into standardized schema.

* `university_schema_v8.json`
  Defines the final structured schema for all universities.

---

## 6. Output & Storage Layer

### `/output/`

Contains **timestamped extraction runs**:

```
extract_<timestamp>/
    <university>/
        coverage_report.json
        evidence.json
        record.json
```

#### Files:

* `record.json` → Final structured output
* `evidence.json` → Raw supporting data (traceability)
* `coverage_report.json` → Extraction completeness metrics

#### Examples of universities:

* MIT
* Oxford
* Stanford
* NUS
* TUM
* Waseda
* IITB

Other files:

* `university_data1.json` → Aggregated dataset
* `university_data.db` → SQLite database

---

## 7. Evaluation & Scripts

* `/scripts/evaluate_coverage.py`
  Measures extraction quality and completeness.

---

## 8. Dependencies

* `requirements.txt` / `requirements.in`
  Python dependencies (possibly compiled via pip-tools).

---

## 9. Cache & Build Artifacts

* `__pycache__/`
  Compiled Python bytecode (`.pyc` files).

---

## 10. Overall Pipeline Flow

```
discovery → crawler_router → html_parser
        → language_handler → university_extractors
        → schema_mapper → output storage
        → evaluate_coverage
```

---

## 11. Design Characteristics

* **Modular**: Each stage isolated (easy to scale/replace)
* **LLM-driven extraction** with fallback (`llm_recovery`)
* **Traceability** via `evidence.json`
* **Evaluation-first design** (`coverage_report.json`)
* **Multi-run versioning** via timestamped folders
* **Schema standardization** for global HEI data

---
This structure allows for a robust, scalable, and maintainable data extraction pipeline that can adapt to various university websites and evolving LLM capabilities.
