"""
rule_adapter.py
---------------
Utility service to adapt structured rule representations into executable string expressions.

Bridges the contract gap between structured rule extractions:
  {"field": "amount", "operator": ">", "value": 0}
and the string expressions expected by the rule engine and schema mapper:
  "amount > 0"
  "status == 'ACTIVE'"
"""

from typing import Any, Dict, List, Optional
import re

# Canonical operator mappings for text or symbolic operators
_CANONICAL_OPERATORS = {
    ">": ">",
    "<": "<",
    ">=": ">=",
    "<=": "<=",
    "==": "==",
    "!=": "!=",
    "=": "==",
    "eq": "==",
    "equals": "==",
    "neq": "!=",
    "not equal": "!=",
    "not equals": "!=",
    "gt": ">",
    "greater than": ">",
    "lt": "<",
    "less than": "<",
    "gte": ">=",
    "greater than or equal": ">=",
    "greater than or equal to": ">=",
    "lte": "<=",
    "less than or equal": "<=",
    "less than or equal to": "<=",
    "in": "in",
    "not in": "not in",
}


def rule_dict_to_string(rule_dict: Dict[str, Any]) -> str:
    """
    Converts a single structured rule dictionary into an executable rule string.
    
    Supports:
      - Standard rules: "amount <= 10000", "status == 'ACTIVE'", "deposit_lien == False"
      - Cross-column rules: "sender_account != receiver_account"
      - Compound rules: "payment_format == 'Cash' -> amount <= 7500"
      - Compound cross-column: "payment_currency != received_currency -> amount <= 5000"
      - Temporal compound rules: "time outside '06:00'..'22:00' -> amount <= 20000"
    
    Args:
        rule_dict: Dictionary containing rule parameters.
        
    Returns:
        Formatted rule string.
        
    Raises:
        ValueError: If field, operator, or value is missing or unsupported.
    """
    if not isinstance(rule_dict, dict):
        raise ValueError(f"Expected dict, got {type(rule_dict).__name__}")

    # Explicit safety check: Never convert unsupported or failed clauses into executable rules
    if rule_dict.get("status") in {"unsupported", "failed"}:
        raise ValueError(
            f"Cannot adapt unsupported rule ({rule_dict.get('failure_reason', 'unsupported')}) "
            f"for clause: '{rule_dict.get('source_clause', '')}'"
        )

    field = rule_dict.get("field")
    operator = rule_dict.get("operator")
    value = rule_dict.get("value")
    rule_type = rule_dict.get("rule_type")

    if not field or not isinstance(field, str) or not field.strip():
        raise ValueError(f"Rule dict is missing a valid 'field': {rule_dict}")

    if not operator or not isinstance(operator, str):
        raise ValueError(f"Rule dict is missing a valid 'operator': {rule_dict}")

    if value is None and rule_type != "cross_column" and "target_field" not in rule_dict:
        raise ValueError(f"Rule dict is missing a valid 'value': {rule_dict}")

    clean_field = field.strip()
    op_key = operator.strip().lower()
    canonical_op = _CANONICAL_OPERATORS.get(op_key, operator.strip())

    if canonical_op not in {">=", "<=", ">", "<", "==", "!=", "in", "not in"}:
        raise ValueError(f"Unsupported rule operator '{operator}' in {rule_dict}")

    def _format_val(v: Any) -> str:
        if isinstance(v, (list, tuple, set)):
            formatted_items = [_format_val(x) for x in v]
            return f"[{', '.join(formatted_items)}]"
        if isinstance(v, bool):
            return str(v)
        if isinstance(v, (int, float)):
            return str(v)
        str_val = str(v).strip()
        if str_val in ("True", "False"):
            return str_val
        if (str_val.startswith("'") and str_val.endswith("'")) or (str_val.startswith('"') and str_val.endswith('"')):
            inner = str_val[1:-1]
            return f"'{inner}'"
        try:
            if "." in str_val:
                float(str_val)
                return str_val
            else:
                int(str_val)
                return str_val
        except ValueError:
            return f"'{str_val}'"

    # 1. Temporal compound rule
    if rule_type == "temporal_compound":
        cond_field = rule_dict.get("condition_field", "time")
        cond_val = rule_dict.get("condition_value", ["06:00", "22:00"])
        val_str = _format_val(value)
        if isinstance(cond_val, (list, tuple)) and len(cond_val) >= 2:
            return f"{cond_field} outside '{cond_val[0]}'..'{cond_val[1]}' -> {clean_field} {canonical_op} {val_str}"
        return f"{cond_field} outside '06:00'..'22:00' -> {clean_field} {canonical_op} {val_str}"

    # 2. Compound cross-column rule (e.g. payment_currency != received_currency -> amount <= 5000)
    if rule_type == "compound_cross_column":
        cond_field = rule_dict.get("condition_field", "").strip()
        cond_target = rule_dict.get("condition_target_field", "").strip()
        cond_op = _CANONICAL_OPERATORS.get(str(rule_dict.get("condition_operator", "!=")).strip().lower(), "!=")
        val_str = _format_val(value)
        return f"{cond_field} {cond_op} {cond_target} -> {clean_field} {canonical_op} {val_str}"

    # 3. Standard compound rule (e.g. payment_format == 'Cash' -> amount <= 7500)
    if rule_type == "compound" and "condition_field" in rule_dict:
        cond_field = rule_dict.get("condition_field", "").strip()
        cond_val = rule_dict.get("condition_value")
        cond_op = _CANONICAL_OPERATORS.get(str(rule_dict.get("condition_operator", "==")).strip().lower(), "==")
        cond_val_str = _format_val(cond_val)
        val_str = _format_val(value)
        return f"{cond_field} {cond_op} {cond_val_str} -> {clean_field} {canonical_op} {val_str}"

    # 4. Cross-column comparison rule (e.g. sender_account != receiver_account)
    if rule_type == "cross_column" or "target_field" in rule_dict:
        target_field = rule_dict.get("target_field") or value
        return f"{clean_field} {canonical_op} {target_field}"

    # 5. Standard single rule
    val_str = _format_val(value)
    return f"{clean_field} {canonical_op} {val_str}"


def rule_dicts_to_strings(rule_dicts: List[Dict[str, Any]]) -> List[str]:
    """
    Converts a list of structured rule dictionaries into executable rule strings.
    Gracefully skips empty, partial, or malformed rule entries.
    """
    results = []
    for r in rule_dicts:
        if not r or not isinstance(r, dict):
            continue
        if r.get("field") is None or r.get("operator") is None:
            continue
        if r.get("value") is None and r.get("rule_type") != "cross_column" and "target_field" not in r:
            continue
        try:
            expr = rule_dict_to_string(r)
            results.append(expr)
        except ValueError:
            continue
    return results
