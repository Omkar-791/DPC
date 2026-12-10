"""
violation_engine/severity.py
-----------------------------
Generic and policy-aware severity classification for compliance violations.

Logic:
- AML Policy Domain: rule-based deterministic severity based on Section 9 criteria.
- Generic / Demo Domain: severity based on relative deviation from threshold.
    > 20% deviation  → high
    > 5%  deviation  → medium
    otherwise        → low
- Non-numeric rules in generic mode: "high" (binary violation).
"""

from typing import Any, List, Optional

# Authoritative AML Policy Section 9 criteria
AML_POLICY_SEVERITY_MAP = {
    # Section 9.1: HIGH severity
    "amount <= 100000": "high",
    "payment_format == 'Cash' -> amount <= 7500": "high",
    "payment_format == 'Cash' -> amount <= 10000": "high",
    "payment_format == 'Cash' -> amount <= 10000 USD": "high",
    "is_laundering == 0": "high",
    "amount > 0": "high",
    # Section 9.2: MEDIUM severity
    "amount <= 10000": "medium",
    "amount <= 50000": "medium",
    "sender_account != receiver_account": "medium",
    "payment_format == 'Cheque' -> amount <= 25000": "medium",
    "payment_format == 'ACH' -> amount <= 15000": "medium",
    "payment_currency != received_currency -> amount <= 5000": "medium",
    # Section 9.3: LOW severity
    "amount >= 100": "low",
    "payment_currency == received_currency": "low",
    "time outside '06:00'..'22:00' -> amount <= 20000": "low",
}

SEVERITY_RANK = {"high": 3, "medium": 2, "low": 1}


def get_highest_severity(severities: List[str]) -> str:
    """
    Returns the highest applicable severity from a list of severities.
    Hierarchy: HIGH > MEDIUM > LOW.
    """
    highest = "low"
    highest_rank = 0
    for s in severities:
        s_lower = str(s).lower()
        rank = SEVERITY_RANK.get(s_lower, 0)
        if rank > highest_rank:
            highest_rank = rank
            highest = s_lower
    return highest


def calculate_aml_severity(rule_str: str) -> Optional[str]:
    """
    Returns deterministic policy Section 9 severity for an AML rule,
    or None if the rule string does not match the AML specification.
    """
    if not rule_str:
        return None
    clean = rule_str.strip()
    return AML_POLICY_SEVERITY_MAP.get(clean)


def calculate_severity(
    value: Any, 
    operator: str, 
    threshold: Any,
    rule_str: Optional[str] = None,
    policy_type: Optional[str] = None,
) -> str:
    """
    Classifies violation severity based on the distance between
    the actual value and the rule threshold, or uses policy-specific
    rule-based mapping when evaluating a recognized policy domain.

    Args:
        value:       The actual value from the dataset row.
        operator:    The rule operator (e.g. ">", "<=", "==").
        threshold:   The rule threshold value.
        rule_str:    Optional rule string expression.
        policy_type: Optional policy domain identifier (e.g., "aml").

    Returns:
        "high" | "medium" | "low"
    """
    # 1. Explicit AML domain evaluation
    if policy_type == "aml" and rule_str:
        aml_sev = calculate_aml_severity(rule_str)
        if aml_sev is not None:
            return aml_sev

    # 2. Unambiguous AML rule constructs even when policy_type is omitted
    if policy_type is None and rule_str:
        clean_r = rule_str.strip()
        if ("->" in clean_r or "sender_account" in clean_r or 
            "payment_currency" in clean_r or "100000" in clean_r or 
            "is_laundering" in clean_r):
            aml_sev = calculate_aml_severity(clean_r)
            if aml_sev is not None:
                return aml_sev

    # 3. Generic fallback: distance from threshold
    try:
        actual = float(value)
        threshold_f = float(threshold)
    except (TypeError, ValueError):
        return "high"

    if threshold_f == 0:
        return "high" if actual != threshold_f else "low"

    deviation = abs(actual - threshold_f) / abs(threshold_f)

    if deviation > 0.20:
        return "high"
    elif deviation > 0.05:
        return "medium"
    else:
        return "low"
