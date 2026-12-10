"""
violation_engine/orchestrator.py
---------------------------------
Entry point for Module 7.

Takes the raw output from the compliance execution engine and
returns a list of fully enriched violation objects.
"""

from typing import Any, Dict, List, Optional
from app.violation_engine.enricher import enrich_violations
from app.violation_engine.models import EnrichedViolation


def run_violation_engine(
    execution_output: Dict[str, Any],
    policy_type: Optional[str] = None,
    rule_clause_map: Optional[Dict[str, str]] = None,
) -> List[EnrichedViolation]:
    """
    Orchestrates Module 7: transforms raw execution engine output
    into enriched, structured violation objects.

    Args:
        execution_output: Direct output from run_compliance_check()
                          { "summary": {...}, "rule_results": [...] }
        policy_type:      Optional policy domain (e.g. "aml").
        rule_clause_map:  Optional mapping from rule expressions to original policy clauses.

    Returns:
        List of EnrichedViolation objects ready for Module 8 + 9.
    """
    rule_results = execution_output.get("rule_results", [])
    p_type = policy_type or execution_output.get("policy_type")
    clause_map = rule_clause_map or execution_output.get("rule_clause_map")
    if not p_type:
        for r in rule_results:
            r_str = str(r.get("rule", ""))
            if "is_laundering" in r_str or "->" in r_str or "sender_account" in r_str or "100000" in r_str:
                p_type = "aml"
                break
    return enrich_violations(rule_results, policy_type=p_type, rule_clause_map=clause_map)
