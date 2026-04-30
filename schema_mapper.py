"""
Schema Mapper (university_schema_v8)
Converts semantic documents and schema_candidates into a fully validated
university record matching the v8 schema.

Key rules from schema:
  - _id = fp2 (geo-based fingerprint, string)
  - Source tier priority: Tier 1 overwrites, Tier 5 only fills gaps
  - strict nulls for missing fields — never fabricate
  - sources[].source_captured_data = append-only, flat dict
  - dedup_meta.last_seen_at = required, per-source timestamps
  - field_source tracks which source provided each field
  - data_completeness_score = weighted field registry
"""

from __future__ import annotations
import re
import logging
import unicodedata
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  Identity Utilities
# ─────────────────────────────────────────────

def clean_string(s: str) -> str:
    """
    Implements CORE_RULES clean_string():
    Lowercase, ASCII-normalize (transliterate), remove punctuation.
    e.g. "Harvard University" → "harvard university"
         "Technische Universität München" → "technische universitat munchen"
    """
    if not s:
        return ""
    # Normalize unicode (NFD decomposition, then encode to ASCII ignoring errors)
    normalized = unicodedata.normalize("NFD", s)
    ascii_str = normalized.encode("ascii", "ignore").decode("ascii")
    # Lowercase, remove non-alphanumeric except spaces
    cleaned = re.sub(r"[^a-z0-9\s]", "", ascii_str.lower())
    # Collapse multiple spaces
    return re.sub(r"\s+", " ", cleaned).strip()


def compute_fp2(country_code3: str, state: str, city: str, name: str) -> str:
    """
    Compute geo-based fingerprint = schema _id.
    Format: '{countryCode3}|{state_lower}|{city_lower}|{nameClean}'
    All segments lowercase.
    """
    name_clean = clean_string(name)
    return f"{country_code3.lower()}|{state.lower()}|{city.lower()}|{name_clean}"


def compute_fp1(country_code3: str, domain: str, name: str) -> Optional[str]:
    """
    Domain-based fingerprint.
    Format: '{countryCode3}|{domainClean}|{nameClean}'
    Returns None if no domain.
    """
    if not domain:
        return None
    name_clean = clean_string(name)
    # Extract root domain (strip subdomains)
    parts = domain.lower().split(".")
    if len(parts) >= 2:
        domain_clean = ".".join(parts[-2:])  # e.g. "stanford.edu"
    else:
        domain_clean = domain.lower()
    return f"{country_code3.lower()}|{domain_clean}|{name_clean}"


def make_slug(name: str) -> str:
    """URL-safe kebab-case. e.g. 'Stanford University' → 'stanford-university'"""
    s = clean_string(name)
    return re.sub(r"\s+", "-", s).strip("-")


def extract_domain(url: str) -> str:
    """Extract root domain from URL for fp1 and domain_fingerprint."""
    if not url:
        return ""
    match = re.search(r"https?://(?:www\.)?([^/]+)", url)
    if match:
        parts = match.group(1).split(".")
        return ".".join(parts[-2:]) if len(parts) >= 2 else parts[0]
    return ""


# ─────────────────────────────────────────────
#  Weighted Field Registry (completeness scoring)
# ─────────────────────────────────────────────

FIELD_WEIGHTS = {
    # Identity fields (weight 4-5)
    "basic_info.name":                     5,
    "basic_info.location.country":         5,
    "basic_info.location.state":           4,
    "basic_info.location.city":            4,
    "basic_info.institution_type":         4,
    "basic_info.website":                  4,
    "basic_info.slug":                     3,
    # Student-decision fields (weight 2-4)
    "financials.tuition_international":    4,
    "financials.tuition_domestic":         3,
    "financials.tuition_currency":         3,
    "additional_fields.rankings.qs_world": 3,
    "admissions.available_intakes":        3,
    "admissions.application_deadline":     3,
    "admissions.acceptance_rate":          2,
    "admissions.standardized_test_policy": 2,
    "additional_fields.scholarship_details": 2,
    "student_life.enrollment.total_students": 2,
    # Supplementary (weight 1)
    "campus_type.ownership":               2,
    "campus_type.delivery_mode":           1,
    "basic_info.description":              1,
    "basic_info.phone":                    1,
    "basic_info.email":                    1,
    "admissions.international_students.language_test_required": 2,
    "admissions.international_students.visa_type":              2,
    "additional_fields.international_student_ratio":            1,
    "outcomes.employment_rate":            1,
    "additional_fields.rankings.times":    1,
}

MAX_POSSIBLE_SCORE = sum(FIELD_WEIGHTS.values())


def compute_completeness_score(record: dict) -> float:
    """Compute weighted completeness score 0.0–1.0."""
    score = 0
    for dot_path, weight in FIELD_WEIGHTS.items():
        value = _get_nested(record, dot_path)
        if value is not None and value != "" and value != [] and value != {}:
            score += weight
    return round(score / MAX_POSSIBLE_SCORE, 4)


def _get_nested(d: dict, dot_path: str) -> Any:
    """Safely traverse nested dict using dot-path key."""
    keys = dot_path.split(".")
    current = d
    for k in keys:
        if isinstance(current, list):
            if not current:
                return None
            if k.isdigit():
                idx = int(k)
                if idx >= len(current):
                    return None
                current = current[idx]
            else:
                current = current[0]
                if isinstance(current, dict):
                    current = current.get(k)
                else:
                    return None
        elif isinstance(current, dict):
            current = current.get(k)
        else:
            return None
        if current is None:
            return None
    return current


# ─────────────────────────────────────────────
#  Enum Validators
# ─────────────────────────────────────────────

VALID_INSTITUTION_TYPES = {
    "university", "deemed_university", "college", "autonomous_college",
    "community_college", "open_university", "institute_national_importance",
    "research_institute", "polytechnic", "training_centre", "medical_institute",
    "management_institute", "standalone_institution", "academy", "seminary",
    "university_system",
}

VALID_OWNERSHIP = {"public", "private_non_profit", "private_for_profit", "government_aided", "private_aided", "public_private"}
VALID_DELIVERY = {"on_campus", "online", "hybrid"}
VALID_ADMISSION_TYPE = {"fixed_deadline", "rolling", "round_based"}
VALID_INTAKES = {"fall", "spring", "summer", "winter"}
VALID_TEST_POLICY = {"required", "optional", "test_blind", "not_applicable"}
VALID_STATUS = {"active", "inactive"}


def validate_enum(value: str, valid_set: set, field: str) -> Optional[str]:
    """Validate and lowercase enum values. Returns None if invalid."""
    if value is None:
        return None
    lowered = str(value).lower().strip().replace(" ", "_")
    if lowered in valid_set:
        return lowered
    logger.warning(f"Invalid enum value '{value}' for field '{field}'. Setting null.")
    return None


# ─────────────────────────────────────────────
#  Schema Mapper
# ─────────────────────────────────────────────

class SchemaMapper:
    """
    Merges semantic documents into a single v8-compliant university record.

    Source tier rules (from schema):
      Empty slot → any tier can fill
      Occupied slot → only lower tier number overwrites

    All field writes are tracked in field_source for provenance.
    """

    SOURCE_TIER = 1  # University website = Tier 1 (ground truth)

    def __init__(self, profile, run_id: str = "", config: Optional[dict] = None):
        self.profile = profile
        self.run_id = run_id
        self.config = config or {}
        self.field_source: dict[str, dict] = {}
        self.source_captured_data: dict[str, Any] = {}
        trusted_cfg = self.config.get("trusted_sources", {})
        self.trusted_domains = {
            self._normalize_domain(domain)
            for domain in trusted_cfg.get("domains", [])
            if self._normalize_domain(domain)
        }
        raw_family_domains = trusted_cfg.get("family_domains", {}) or {}
        self.trusted_family_domains: dict[str, set[str]] = {}
        for family, domains in raw_family_domains.items():
            normalized_family = self._normalize_family_key(family)
            self.trusted_family_domains[normalized_family] = {
                self._normalize_domain(domain)
                for domain in (domains or [])
                if self._normalize_domain(domain)
            }
        self.university_domains = {
            self._normalize_domain(url)
            for url in [profile.website, *(profile.seed_urls or []), *(profile.program_list_urls or [])]
            if self._normalize_domain(url)
        }

    def map(self, semantic_docs: list[dict], evidence: Optional[dict[str, list[dict]]] = None) -> dict:
        """
        Merge all semantic documents for one university into a single schema record.
        """
        # Initialize empty record
        record = self._init_record()

        # Merge schema_candidates from all documents
        merged_candidates: dict[str, Any] = {}
        for doc in semantic_docs:
            candidates = doc.get("schema_candidates", {})
            for key, value in candidates.items():
                # Source tier rule: only fill if slot is empty
                # (Tier 1 site = always authoritative — overwrite anything)
                if key not in merged_candidates or value is not None:
                    merged_candidates[key] = value

            # Capture ALL source data (append-only)
            self.source_captured_data.update(candidates)

        # Apply merged candidates to record
        self._apply_candidates(record, merged_candidates, evidence or {})

        # Compute identity fields
        self._compute_identity(record)

        # Compute completeness score
        score = compute_completeness_score(record)
        record["data_completeness_score"] = score
        record["meta"]["data_completeness"] = (
            "complete" if score > 0.7 else "partial" if score >= 0.3 else "stub"
        )

        # Build sources entry
        record["sources"] = [self._build_source_entry()]

        # Set timestamps
        now = datetime.now(timezone.utc).isoformat()
        record["dedup_meta"]["last_seen_at"] = {self.profile.key: now}
        record["meta"]["updated_at"] = now
        record["last_updated"] = now

        return record

    def _init_record(self) -> dict:
        """Initialize record with all schema fields set to None/defaults."""
        profile = self.profile
        now = datetime.now(timezone.utc).isoformat()

        return {
            "_id": "",  # Filled by _compute_identity
            "basic_info": {
                "name": None,
                "name_original": None,
                "name_normalized": None,  # DEPRECATED
                "institution_type": "university",
                "slug": "",
                "website": profile.website,
                "email": None,
                "phone": None,
                "description": None,
                "affiliated_university": None,
                "medium_of_instruction": profile.languages[0] if profile.languages else "en",
                "logo_url": None,
                "university_aliases": [],
                "university_vector_context": None,
                "location": [{
                    "address": None,
                    "city": profile.city,
                    "state": profile.state,
                    "country": profile.country,
                    "continent": profile.continent,
                    "zip": None,
                    "geonames_id": None,
                    "country_id": profile.country_id,
                    "state_id": None,
                    "city_id": None,
                    "country_vector_context": None,
                    "country_aliasing_vector": [],
                }],
            },
            "campus_type": {
                "ownership": None,
                "delivery_mode": "on_campus",
            },
            "financials": {
                "tuition_domestic": None,
                "tuition_international": None,
                "tuition_currency": profile.currency,
                "tuition_domestic_usd": None,
                "tuition_international_usd": None,
                "room_and_board": None,
                "net_price": None,
                "financial_aid_pct": None,
            },
            "admissions_stats": {
                "sat_25th_percentile": None,
                "sat_75th_percentile": None,
                "act_25th_percentile": None,
                "act_75th_percentile": None,
            },
            "status": "active",
            "accreditation": [],
            "academics": {
                "student_faculty_ratio": None,
                "programmes": [],
                "all_programmes_list": {
                    "bachelors": [], "masters": [], "phd": [],
                    "diploma": [], "certificate": [], "culinary_skills": [], "other": [],
                },
            },
            "admissions": {
                "acceptance_rate": None,
                "international_acceptance_rate": None,
                "admission_type": None,
                "application_deadline": None,
                "application_opening_date": None,
                "application_fee": None,
                "application_fee_currency": None,
                "application_fee_usd": None,
                "program_dates_independent": False,
                "available_intakes": None,
                "standardized_test_policy": None,
                "international_students": {
                    "visa_required": None,
                    "visa_type": None,
                    "language_test_required": None,
                    "language_test_waiver_conditions": None,
                    "qualifying_test_waiver": None,
                    "application_fee": None,
                    "application_fee_currency": None,
                    "application_fee_usd": None,
                    "general_eligibility": None,
                    "other_conditions": None,
                    "standardized_test_policy": None,
                    "special_quota_countries": {},
                },
            },
            "outcomes": {
                "graduation_rate": None,
                "continuation_rate": None,
                "employment_rate": None,
                "student_satisfaction": None,
                "median_earnings_after_3_years": None,
                "median_earnings_after_5_years": None,
                "median_earnings_after_6_years": None,
                "median_earnings_after_6_years_currency": None,
                "median_earnings_after_6_years_usd": None,
                "avg_salary": None,
                "avg_salary_currency": None,
                "avg_salary_usd": None,
                "placement_percentage": None,
            },
            "student_life": {
                "semesters": {"summer_start_date": None, "winter_start_date": None},
                "enrollment": {
                    "undergraduate_students": None, "postgraduate_students": None,
                    "phd_students": None, "vocational_students": None,
                    "total_students": None, "full_time_undergrads": None,
                    "part_time_undergrads": None,
                },
            },
            "additional_fields": {
                "living_costs": {
                    "average_per_year": None, "average_per_year_currency": None,
                    "average_per_year_usd": None, "on_campus_accommodation": None,
                    "on_campus_accommodation_currency": None,
                    "on_campus_accommodation_usd": None, "off_campus_support": None,
                },
                "rankings": {
                    "qs_world": None, "qs_world_year": None, "qs_world_date": None,
                    "times": None, "times_year": None, "times_date": None,
                    "nirf": None, "nirf_date": None,
                    "other_rankings": None, "other_rankings_rank": None, "other_rankings_year": None,
                },
                "age_limit": None, "campus_size": None, "industry_tieups": None,
                "international_student_ratio": None, "internship": None,
                "on_campus_jobs": None, "post_study_work": None,
                "scholarship_details": None, "work_while_study": None,
                "career_support": None, "climate": None, "dependent_visa": None,
                "fast_track_option": None, "housing": None,
                "university_application_response_time_in_weeks": None,
                "location_type": None,
            },
            "sources": [],
            "parent_university_id": None,
            "parent_university_name": None,
            "last_updated": None,
            "frequent_last_updated": None,
            "dedup_meta": {
                "domain_fingerprint": extract_domain(profile.website),
                "merge_history": [],
                "confidence_score": 0.0,
                "manual_review_flag": profile.hallucination_risk == "high",
                "last_seen_at": {},
                "field_source": {},
                "discovered_via": "university_portal",
            },
            "original_language": profile.languages[0] if profile.languages else "en",
            "translated": profile.requires_translation,
            "data_completeness_score": 0.0,
            "meta": {
                "data_completeness": "stub",
                "created_at": now,
                "updated_at": now,
                "frequent_last_updated": now,
                "less_frequent_last_updated": now,
            },
            "countryCode3": profile.country_code3,
            "nameClean": "",  # Filled by _compute_identity
            "fp1": None,
            "fp2": "",
            "oldIds": [],
        }

    def _apply_candidates(self, record: dict, candidates: dict, evidence: dict[str, list[dict]]):
        """
        Apply schema_candidates (dot-path → value) to the record.
        Tracks field_source for every write.
        """
        for dot_path, value in candidates.items():
            if value is None:
                continue  # Never write None over existing values
            if evidence and dot_path not in evidence:
                continue
            value = self._normalize_candidate(dot_path, value)
            if value is None:
                continue
            self._set_nested(record, dot_path, value)
            provenance = self._infer_field_provenance(dot_path, evidence.get(dot_path, []))
            self.field_source[dot_path] = provenance or {
                "source": self.profile.key,
                "tier": self.SOURCE_TIER,
            }

        # Write field_source to record
        record["dedup_meta"]["field_source"] = self.field_source

    def _set_nested(self, d: dict, dot_path: str, value: Any):
        """Set value in nested dict using dot-path, creating keys as needed."""
        keys = dot_path.split(".")
        current = d
        for k in keys[:-1]:
            if isinstance(current, list):
                if not current:
                    current.append({})
                if k.isdigit():
                    idx = int(k)
                    while len(current) <= idx:
                        current.append({})
                    current = current[idx]
                    continue
                current = current[0]
            if k not in current:
                current[k] = {}
            if not isinstance(current[k], dict):
                return  # Can't traverse non-dict
            current = current[k]
        if isinstance(current, list):
            if not current:
                current.append({})
            current = current[0]
        current[keys[-1]] = value

    def _normalize_candidate(self, dot_path: str, value: Any) -> Any:
        if dot_path == "status":
            return validate_enum(value, VALID_STATUS, dot_path)
        if dot_path == "campus_type.ownership":
            return validate_enum(value, VALID_OWNERSHIP, dot_path)
        if dot_path == "campus_type.delivery_mode":
            return validate_enum(value, VALID_DELIVERY, dot_path)
        if dot_path == "admissions.admission_type":
            return validate_enum(value, VALID_ADMISSION_TYPE, dot_path)
        if dot_path == "admissions.standardized_test_policy":
            return validate_enum(value, VALID_TEST_POLICY, dot_path)
        if dot_path == "basic_info.institution_type":
            return validate_enum(value, VALID_INSTITUTION_TYPES, dot_path)
        if dot_path == "admissions.available_intakes" and isinstance(value, list):
            normalized = [validate_enum(v, VALID_INTAKES, dot_path) for v in value]
            return [v for v in normalized if v]
        if dot_path.startswith("accreditation.") and isinstance(value, str):
            if dot_path.endswith(".type"):
                valid_types = {"regional", "national", "specialized"}
                return validate_enum(value, valid_types, dot_path)
            if dot_path.endswith((".accredited_since", ".valid_until")):
                year = re.search(r"(19|20)\d{2}", value)
                return year.group(0) if year else None
        if dot_path.startswith("financials.") and isinstance(value, str):
            if dot_path.endswith("tuition_currency"):
                cur = value.strip().upper()
                return cur if re.fullmatch(r"[A-Z]{3}", cur) else value
            num_match = re.search(r"[\d,]+(?:\.\d+)?", value.replace(" ", ""))
            if num_match and dot_path.endswith(
                (
                    "tuition_domestic",
                    "tuition_international",
                    "room_and_board",
                    "net_price",
                    "financial_aid_pct",
                )
            ):
                try:
                    return float(num_match.group(0).replace(",", ""))
                except ValueError:
                    return None
        if dot_path.startswith("admissions_stats.") and isinstance(value, str):
            digits = re.search(r"\d{2,4}", value)
            return int(digits.group(0)) if digits else None
        if dot_path.startswith("student_life.enrollment.") and isinstance(value, str):
            digits = re.search(r"\d[\d,]*", value)
            return digits.group(0).replace(",", "") if digits else value
        if dot_path.startswith("outcomes.") and isinstance(value, str):
            if dot_path.endswith(("_currency",)):
                cur = value.strip().upper()
                return cur if re.fullmatch(r"[A-Z]{3}", cur) else value
            if dot_path.endswith(("_rate", "_percentage", "student_satisfaction")):
                pct = re.search(r"\d+(?:\.\d+)?%?", value)
                return pct.group(0) if pct else value
            if dot_path.endswith(
                (
                    "median_earnings_after_3_years",
                    "median_earnings_after_5_years",
                    "median_earnings_after_6_years",
                    "avg_salary",
                )
            ):
                num = re.search(r"[\d,]+(?:\.\d+)?", value)
                if not num:
                    return None
                try:
                    return float(num.group(0).replace(",", ""))
                except ValueError:
                    return None
        return value

    @staticmethod
    def _normalize_domain(value: str) -> str:
        cleaned = re.sub(r"^https?://", "", (value or "").strip().lower())
        cleaned = re.sub(r"^www\.", "", cleaned)
        return cleaned.split("/")[0]

    @staticmethod
    def _normalize_family_key(family: str) -> str:
        if family == "international_students":
            return "admissions.international_students"
        if family == "enrollment":
            return "student_life.enrollment"
        return family

    def _family_from_dot_path(self, dot_path: str) -> str:
        if dot_path.startswith("admissions.international_students."):
            return "admissions.international_students"
        if dot_path.startswith("student_life.enrollment."):
            return "student_life.enrollment"
        return dot_path.split(".", 1)[0]

    def _tier_for_domain(self, domain: str, family: str) -> int:
        if any(domain == uni or domain.endswith(f".{uni}") for uni in self.university_domains):
            return 1
        family_domains = self.trusted_family_domains.get(family, set())
        if any(domain == fd or domain.endswith(f".{fd}") for fd in family_domains):
            if family == "accreditation":
                return 2
            return 3
        if any(domain == td or domain.endswith(f".{td}") for td in self.trusted_domains):
            return 3
        return 5

    def _infer_field_provenance(self, dot_path: str, field_evidence: list[dict]) -> Optional[dict[str, Any]]:
        if not field_evidence:
            return None
        family = self._family_from_dot_path(dot_path)
        best: Optional[dict[str, Any]] = None
        for item in field_evidence:
            url = str(item.get("url") or "")
            scraped_at = item.get("scraped_at")
            if url.startswith("llm://"):
                source_name = url.replace("llm://", "").split("/", 1)[0] or "llm"
                candidate = {
                    "source": f"llm:{source_name}",
                    "tier": 5,
                    "url": url,
                    "scraped_at": scraped_at,
                }
            else:
                parsed = urlparse(url)
                domain = self._normalize_domain(parsed.netloc or parsed.path)
                if not domain:
                    continue
                candidate = {
                    "source": domain,
                    "tier": self._tier_for_domain(domain, family),
                    "url": url,
                    "scraped_at": scraped_at,
                }
            if best is None or candidate["tier"] < best["tier"]:
                best = candidate
        return best

    def _compute_identity(self, record: dict):
        """Compute all identity fields: nameClean, slug, fp1, fp2, _id."""
        name = record["basic_info"].get("name") or self.profile.name
        record["basic_info"]["name"] = name

        name_clean = clean_string(name)
        record["nameClean"] = name_clean
        record["basic_info"]["slug"] = make_slug(name)

        fp2 = compute_fp2(
            self.profile.country_code3,
            self.profile.state,
            self.profile.city,
            name,
        )
        record["fp2"] = fp2
        record["_id"] = fp2

        fp1 = compute_fp1(
            self.profile.country_code3,
            extract_domain(self.profile.website),
            name,
        )
        record["fp1"] = fp1

    def _build_source_entry(self) -> dict:
        """Build sources[] entry for this crawl."""
        now = datetime.now(timezone.utc).isoformat()
        return {
            "source": self.profile.key.upper(),
            "source_tier": self.SOURCE_TIER,
            "source_id": None,
            "source_name": self.profile.key,
            "source_url": self.profile.website,
            "scraped_at": now,
            "source_data_date": None,
            "data_age_days": None,
            "run_id": self.run_id,
            "external_ids_from_this_source": {},
            "source_captured_data": self.source_captured_data,
        }


# ─────────────────────────────────────────────
#  Conflict Resolver (multi-source merge)
# ─────────────────────────────────────────────

class ConflictResolver:
    """
    Resolves conflicts when multiple sources provide different values
    for the same field. Applies source tier priority from schema.

    Tier rules:
      Empty slot → any tier can fill.
      Occupied slot → only lower tier number (higher priority) overwrites.
    """

    @staticmethod
    def resolve(current_value: Any, current_tier: int,
                new_value: Any, new_tier: int) -> tuple[Any, int]:
        """
        Returns (winning_value, winning_tier).
        Lower tier number = higher priority.
        """
        if current_value is None:
            return new_value, new_tier  # Empty slot — any tier fills

        if new_value is None:
            return current_value, current_tier  # New value is empty — keep current

        if new_tier < current_tier:
            return new_value, new_tier  # Higher priority source overwrites

        return current_value, current_tier  # Current wins (same or lower priority)

    @staticmethod
    def merge_sources(existing_record: dict, new_candidates: dict,
                      new_tier: int, new_source: str) -> dict:
        """
        Merge new_candidates into existing record respecting tier hierarchy.
        Updates field_source tracking.
        """
        field_source = existing_record.get("dedup_meta", {}).get("field_source", {})

        for dot_path, new_value in new_candidates.items():
            if new_value is None:
                continue

            current_entry = field_source.get(dot_path, {})
            current_tier = current_entry.get("tier", 99)  # Unknown = low priority

            winning_value, winning_tier = ConflictResolver.resolve(
                _get_nested(existing_record, dot_path),
                current_tier,
                new_value,
                new_tier,
            )

            if winning_value == new_value:
                # New value won — update record and field_source
                mapper = SchemaMapper.__new__(SchemaMapper)
                mapper._set_nested(existing_record, dot_path, winning_value)
                field_source[dot_path] = {"source": new_source, "tier": winning_tier}

        existing_record.setdefault("dedup_meta", {})["field_source"] = field_source
        return existing_record


# ─────────────────────────────────────────────
#  QA Pass
# ─────────────────────────────────────────────

class QAPass:
    """
    Post-mapping quality assurance.
    Flags records for manual review and adjusts confidence.
    """

    @staticmethod
    def run(record: dict, profile) -> dict:
        issues = []

        # Required fields check
        required = ["basic_info.name", "basic_info.location.0.country", "countryCode3", "fp2"]
        for field in required:
            val = _get_nested(record, field)
            if not val:
                issues.append(f"MISSING_REQUIRED: {field}")

        # Enum validation
        ownership = record.get("campus_type", {}).get("ownership")
        if ownership and ownership not in VALID_OWNERSHIP:
            issues.append(f"INVALID_ENUM: campus_type.ownership='{ownership}'")

        # Hallucination risk
        if profile.hallucination_risk == "high":
            record["dedup_meta"]["manual_review_flag"] = True
            issues.append("HIGH_HALLUCINATION_RISK: manual review required")

        # Completeness
        score = record.get("data_completeness_score", 0)
        if score < 0.1:
            issues.append(f"VERY_LOW_COMPLETENESS: {score:.2f}")
            record["dedup_meta"]["manual_review_flag"] = True

        # Confidence
        if issues:
            existing = record["dedup_meta"].get("confidence_score", 0.5)
            record["dedup_meta"]["confidence_score"] = max(0.0, existing - 0.1 * len(issues))

        if issues:
            logger.warning(f"[{profile.key}] QA issues: {issues}")
        else:
            record["dedup_meta"]["confidence_score"] = 0.8

        record["_qa_issues"] = issues
        return record
