"""
explainability_engine/explainer.py
------------------------------------
Module 8 — Generates human-readable explanations for each violation.

Default implementation is template-based (no LLM, no model training).
Designed to be pluggable — swap generate_explanation() for an LLM call
without changing any other module.

Usage:
    from app.explainability_engine.explainer import attach_explanations

    violations_with_explanations = attach_explanations(enriched_violations)
"""

from typing import Any, List
from app.violation_engine.models import EnrichedViolation


# ---------------------------------------------------------------------------
# Operator → plain English map
# ---------------------------------------------------------------------------
_OPERATOR_LABELS = {
    ">":  "greater than",
    "<":  "less than",
    ">=": "greater than or equal to",
    "<=": "less than or equal to",
    "==": "equal to",
    "!=": "not equal to",
}


def generate_explanation(rule: str, column: str, value: Any, expected: str) -> str:
    """
    Generates a plain-English explanation for a single violation.

    Template-based — no external dependencies.
    Pluggable: replace this function body with an LLM call if needed.

    Args:
        rule:     The full rule string e.g. "amount > 10000"
        column:   The dataset column that was evaluated e.g. "txn_value"
        value:    The actual value found in the row e.g. 500
        expected: The expected condition string e.g. "> 10000"

    Returns:
        A human-readable explanation string.
    """
    # 1. Compound rules with " -> "
    if " -> " in rule:
        cond_part, rule_part = rule.split(" -> ", 1)
        parts = expected.strip().split(" ", 1)
        operator = parts[0] if parts else ""
        threshold = parts[1] if len(parts) > 1 else ""
        op_label = _OPERATOR_LABELS.get(operator, f"satisfying '{operator}'")

        if "outside" in cond_part:
            return (
                f"Transaction was initiated outside standard operating hours with {column}={value}, "
                f"violating policy rule '{rule}' requiring amounts {op_label} {threshold}."
            )
        elif "!=" in cond_part:
            return (
                f"Cross-currency transaction has {column}={value}, "
                f"violating policy rule '{rule}' requiring amounts {op_label} {threshold}."
            )
        elif "cash" in cond_part.lower() and "10000" in rule:
            return (
                f"Individual cash transaction has {column}={value} USD, exceeding the $10,000 threshold "
                f"under 31 CFR § 1010.311; flagged as a potential CTR screening candidate requiring review."
            )
        elif "cblr_election_flag" in cond_part:
            val_pct = f"{round(float(value), 2)}%" if isinstance(value, (int, float)) else str(value)
            if "== 1" in cond_part or "== 1.0" in cond_part:
                return (
                    f"Electing Community Bank Leverage Ratio (CBLR) institution has {column}={val_pct}, "
                    f"falling below the statutory 9.0% threshold under 12 CFR § 324.12; "
                    f"classified as a potential capital shortfall candidate requiring review of prior-quarter qualification "
                    f"(12 CFR § 324.12(c)), not a confirmed violation."
                )
            else:
                return (
                    f"Standard Basel III institution has {column}={val_pct}, "
                    f"violating minimum capital ratio requirement under 12 CFR § 324.10(a) (required: {expected}%)."
                )
        else:
            return (
                f"Record matching condition '{cond_part}' has {column}={value}, "
                f"violating policy rule '{rule}' requiring {column} {op_label} {threshold}."
            )

    # 2. Cross-column comparison rules
    if "sender_account != receiver_account" in rule:
        return (
            f"Self-transaction detected: sender account and receiver account are identical ({value}), "
            f"violating policy rule '{rule}' prohibiting self-transactions."
        )
    if "payment_currency == received_currency" in rule:
        return (
            f"Currency conversion mismatch: payment currency ({value}) differs from receiving currency, "
            f"violating policy rule '{rule}' requiring unflagged currency consistency."
        )

    # 3. Standard rule explanation
    parts = expected.strip().split(" ", 1)
    operator  = parts[0] if parts else ""
    threshold = parts[1] if len(parts) > 1 else ""

    op_label = _OPERATOR_LABELS.get(operator, f"satisfying '{operator}'")

    return (
        f"Column '{column}' has value {value}, which violates the policy rule "
        f"'{rule}' requiring values {op_label} {threshold}."
    )


def attach_explanations(violations: List[EnrichedViolation]) -> List[EnrichedViolation]:
    """
    Attaches a plain-English explanation to each EnrichedViolation.

    Args:
        violations: List of EnrichedViolation objects from Module 7.

    Returns:
        The same list with the 'explanation' field populated on each item.
    """
    for v in violations:
        v.explanation = generate_explanation(
            rule     = v.rule,
            column   = v.column,
            value    = v.value,
            expected = v.expected,
        )
    return violations
