from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

TARGET_GROUPS = {
    "academics": ["academics.student_faculty_ratio"],
    "admissions_stats": [
        "admissions_stats.sat_25th_percentile",
        "admissions_stats.sat_75th_percentile",
        "admissions_stats.act_25th_percentile",
        "admissions_stats.act_75th_percentile",
    ],
    "financials": [
        "financials.tuition_domestic",
        "financials.tuition_international",
        "financials.tuition_currency",
        "financials.room_and_board",
        "financials.net_price",
    ],
    "accreditation": ["accreditation.0.body", "accreditation.0.type"],
    "international_students": [
        "admissions.international_students.visa_required",
        "admissions.international_students.visa_type",
        "admissions.international_students.language_test_required",
    ],
    "outcomes": [
        "outcomes.graduation_rate",
        "outcomes.continuation_rate",
        "outcomes.employment_rate",
        "outcomes.placement_percentage",
    ],
    "student_life": [
        "student_life.semesters.summer_start_date",
        "student_life.semesters.winter_start_date",
    ],
    "enrollment": [
        "student_life.enrollment.total_students",
        "student_life.enrollment.undergraduate_students",
        "student_life.enrollment.postgraduate_students",
    ],
}


def get_nested(payload: dict[str, Any], dot_path: str) -> Any:
    current: Any = payload
    for key in dot_path.split("."):
        if isinstance(current, list):
            if not current:
                return None
            if key.isdigit():
                idx = int(key)
                if idx >= len(current):
                    return None
                current = current[idx]
            else:
                current = current[0]
                if isinstance(current, dict):
                    current = current.get(key)
                else:
                    return None
        elif isinstance(current, dict):
            current = current.get(key)
        else:
            return None
    return current


def present(value: Any) -> bool:
    return value is not None and value != "" and value != [] and value != {}


def iter_coverage_reports(output_root: Path) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for path in output_root.glob("extract_*/**/coverage_report.json"):
        try:
            reports.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return reports


def resolve_tier(field_source: dict[str, Any], dot_path: str) -> int:
    entry = field_source.get(dot_path, {})
    try:
        return int(entry.get("tier", 99))
    except Exception:
        return 99


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate nested field coverage in output JSON.")
    parser.add_argument("--input", default="output/university_data1.json", help="Path to storage JSON.")
    parser.add_argument(
        "--output-root",
        default="output",
        help="Pipeline output root for coverage reports and run artifacts.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    data = json.loads(input_path.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else []
    output_root = Path(args.output_root)
    coverage_reports = iter_coverage_reports(output_root)
    latest_by_uni: dict[str, dict[str, Any]] = {}
    for report in coverage_reports:
        uni = report.get("university_key")
        if isinstance(uni, str):
            latest_by_uni[uni] = report

    all_group_ratios: dict[str, list[float]] = defaultdict(list)
    completeness_values: list[float] = []
    evidence_backed_fields = 0
    filled_total_fields = 0
    low_confidence_rejects = 0
    manual_review_count = 0
    runtime_by_run: dict[str, list[float]] = defaultdict(list)
    recovered_by_provider: dict[str, int] = defaultdict(int)

    for row in rows:
        uni = row.get("university_key", "unknown")
        record = row.get("record", {})
        field_source = (record.get("dedup_meta") or {}).get("field_source", {})
        completeness_values.append(float(record.get("data_completeness_score", 0.0) or 0.0))
        print(f"\n== {uni} ==")
        for group, fields in TARGET_GROUPS.items():
            filled = sum(1 for field in fields if present(get_nested(record, field)))
            ratio = filled / max(len(fields), 1)
            all_group_ratios[group].append(ratio)
            filled_total_fields += filled
            evidence_backed_fields += sum(1 for field in fields if present(get_nested(record, field)) and resolve_tier(field_source, field) <= 3)
            print(f"{group}: {filled}/{len(fields)} ({ratio:.0%})")
        confidence = float((record.get("dedup_meta") or {}).get("confidence_score", 0.0) or 0.0)
        if confidence < 0.4:
            low_confidence_rejects += 1
        if bool((record.get("dedup_meta") or {}).get("manual_review_flag", False)):
            manual_review_count += 1
        report = latest_by_uni.get(uni)
        if report:
            llm_meta = report.get("llm_recovery", {}) or {}
            provider = str(llm_meta.get("provider", "none"))
            recovered = int(llm_meta.get("recovered_fields", 0) or 0)
            recovered_by_provider[provider] += recovered
            run_id = str(row.get("run_id") or "")
            if run_id:
                runtime_by_run[run_id].append(float(report.get("documents_extracted", 0) or 0))

    print("\n== Aggregate Metrics ==")
    avg_completeness = sum(completeness_values) / max(len(completeness_values), 1)
    evidence_ratio = evidence_backed_fields / max(filled_total_fields, 1)
    print(f"accuracy_proxy.evidence_backed_write_ratio: {evidence_ratio:.2%}")
    print(f"accuracy_proxy.low_confidence_records: {low_confidence_rejects}")
    print(f"accuracy_proxy.manual_review_records: {manual_review_count}")
    print(f"completeness.avg_data_completeness_score: {avg_completeness:.4f}")
    for group, ratios in all_group_ratios.items():
        print(f"completeness.group_avg.{group}: {sum(ratios)/max(len(ratios), 1):.2%}")
    if recovered_by_provider:
        for provider, count in sorted(recovered_by_provider.items()):
            print(f"accuracy_proxy.recovered_fields_by_provider.{provider}: {count}")
    if runtime_by_run:
        print("speed.run_university_counts:")
        for run_id, counts in sorted(runtime_by_run.items()):
            print(f"- {run_id}: {len(counts)} universities")


if __name__ == "__main__":
    main()

