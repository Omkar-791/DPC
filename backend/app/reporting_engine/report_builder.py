"""
reporting_engine/report_builder.py
------------------------------------
Module 9 — Builds the final structured report for the frontend/dashboard.

Combines:
  - Summary from execution engine (operational policy compliance)
  - Enriched + explained violations from Modules 7 & 8
  - Policy-aware severity metrics aggregation
  - Ground-truth oracle separation
  - Record-level severity aggregation (HIGH > MEDIUM > LOW)
  - Chart-ready data
"""

from typing import Any, Dict, List
from app.violation_engine.models import EnrichedViolation


def _aggregate_metrics(violations: List[EnrichedViolation]) -> Dict[str, int]:
    """Counts operational policy violations grouped by severity."""
    counts = {"high": 0, "medium": 0, "low": 0}
    for v in violations:
        if getattr(v, "is_ground_truth", False) or v.rule.strip().startswith("is_laundering"):
            continue
        severity = v.severity.lower()
        if severity in counts:
            counts[severity] += 1
    return counts


def calculate_record_severities(
    violations: List[EnrichedViolation], 
    exclude_ground_truth: bool = True
) -> Dict[str, int]:
    """
    Calculates record-level severity using highest applicable severity (HIGH > MEDIUM > LOW)
    across records with operational violations.
    """
    row_severities = {}
    for v in violations:
        if exclude_ground_truth and (getattr(v, "is_ground_truth", False) or v.rule.strip().startswith("is_laundering")):
            continue
        r_idx = v.row_index
        sev = v.severity.lower()
        curr = row_severities.get(r_idx, "low")
        if sev == "high" or curr == "high":
            row_severities[r_idx] = "high"
        elif sev == "medium" or curr == "medium":
            row_severities[r_idx] = "medium"
        else:
            row_severities[r_idx] = "low"
            
    record_counts = {"high": 0, "medium": 0, "low": 0}
    for sev in row_severities.values():
        record_counts[sev] += 1
    return record_counts


def build_report(
    summary: Dict[str, Any],
    violations: List[EnrichedViolation]
) -> Dict[str, Any]:
    """
    Assembles the final compliance report.

    Args:
        summary:    The summary dict from run_compliance_check()
                    { total_rows, violations, compliance_rate }
        violations: Enriched + explained violations from Modules 7 & 8.

    Returns:
        Final report dict ready to be returned as a JSON API response.
    """
    # Separate operational policy violations from ground-truth oracle violations
    policy_violations = [
        v for v in violations 
        if not (getattr(v, "is_ground_truth", False) or v.rule.strip().startswith("is_laundering"))
    ]
    ground_truth_violations = [
        v for v in violations 
        if (getattr(v, "is_ground_truth", False) or v.rule.strip().startswith("is_laundering"))
    ]

    metrics = _aggregate_metrics(violations)
    record_metrics = calculate_record_severities(violations, exclude_ground_truth=True)

    chart_data = {
        "labels": ["high", "medium", "low"],
        "values": [metrics["high"], metrics["medium"], metrics["low"]]
    }

    summary_with_instances = dict(summary)
    summary_with_instances["flagged_records"] = summary.get("violations", len(set(v.row_index for v in policy_violations)))
    summary_with_instances["total_violation_instances"] = len(policy_violations)
    if "unable_to_assess" in summary:
        summary_with_instances["unable_to_assess_records"] = summary["unable_to_assess"]
    if "compliant_rows" in summary:
        summary_with_instances["compliant_records"] = summary["compliant_rows"]

    report = {
        "summary":    summary_with_instances,
        "violations": [v.model_dump() for v in policy_violations],
        "metrics":    metrics,
        "chart_data": chart_data,
        "record_severity_metrics": record_metrics,
    }

    if ground_truth_violations:
        report["ground_truth_violations"] = [v.model_dump() for v in ground_truth_violations]
        report["ground_truth_summary"] = summary.get("ground_truth", {
            "total_laundering_records": len(ground_truth_violations)
        })

    return report
