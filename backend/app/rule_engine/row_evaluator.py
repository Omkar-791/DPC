"""
row_evaluator.py
----------------
System for evaluating a single dataset row against a single parsed policy rule.
Supports standard numeric/string thresholds, cross-column comparisons,
temporal business hour restrictions, and compound implication rules.
"""

from typing import Any, Dict, Optional
from app.rule_engine.operator_engine import evaluate


def _is_missing(val: Any) -> bool:
    """Helper to detect missing or unpopulated values."""
    if val is None:
        return True
    if isinstance(val, str) and val.strip().lower() in ("", "nan", "none", "null"):
        return True
    if isinstance(val, float) and val != val:  # math.isnan
        return True
    return False


def _is_off_hours(val: Any) -> bool:
    """Helper to detect whether a timestamp falls outside 06:00 to 22:00."""
    if val is None:
        return False
    val_str = str(val).strip()
    parts = val_str.split()
    time_part = parts[-1] if parts else val_str
    if ":" in time_part:
        try:
            hour = int(time_part.split(":")[0])
            return hour < 6 or hour >= 22
        except (ValueError, IndexError):
            return False
    return False


def evaluate_row(
    parsed_rule: Dict[str, Any],
    mapped_column: str,
    row: Dict[str, Any],
    mapping_lookup: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Evaluates a specific rule against a single row using its mapped database column identifier.
    
    Args:
        parsed_rule: The output of the rule_parser.
        mapped_column: The literal string name of the column found in the dataset rows.
        row: A single dictionary representing a dataset record.
        mapping_lookup: Optional dictionary mapping abstract rule fields to dataset column names.
        
    Returns:
        Dict: Final row assessment structure containing 'passed', 'status', and 'value'.
              Status is one of: 'compliant', 'violation', 'unable_to_assess'.
    """
    rule_type = parsed_rule.get("rule_type")

    # 0. Check supervisory agency scope (e.g. FDIC 12 CFR Part 324 applies only to FDIC-supervised banks)
    rule_field = parsed_rule.get("field")
    cond_field = parsed_rule.get("condition_field")
    is_fdic_rule = (
        parsed_rule.get("scope_field") == "primary_regulator"
        or cond_field == "cblr_election_flag"
        or rule_field in (
            "common_equity_tier_1_capital_ratio",
            "tier_1_capital_ratio",
            "total_capital_ratio",
            "tier_1_leverage_ratio",
        )
    )
    if is_fdic_rule:
        reg_col = None
        for cand in ["primary_regulator", "REGAGNT", "regulator"]:
            mapped_cand = mapping_lookup.get(cand, cand) if mapping_lookup else cand
            if mapped_cand in row:
                reg_col = mapped_cand
                break
        if reg_col and reg_col in row:
            reg_val = str(row.get(reg_col, "")).strip().upper()
            if reg_val and reg_val != "FDIC":
                return {
                    "passed": True,
                    "status": "compliant",
                    "value": row.get(mapped_column),
                    "scope": "out_of_supervisory_scope",
                    "reason": f"Institution is supervised by {reg_val}, not subject to FDIC 12 CFR Part 324",
                }

    # 1. Temporal compound rule (e.g. time outside '06:00'..'22:00' -> amount <= 20000)
    if rule_type == "temporal_compound":
        cond_field = parsed_rule.get("condition_field", "time")
        cond_col = mapping_lookup.get(cond_field, cond_field) if mapping_lookup else cond_field
        time_val = row.get(cond_col)
        
        # Check if off-hours
        is_trigger = _is_off_hours(time_val)
        if not is_trigger:
            # Not off-hours -> compliant
            return {"passed": True, "status": "compliant", "value": row.get(mapped_column)}
        
        # Off-hours -> must satisfy consequent
        actual_value = row.get(mapped_column)
        if _is_missing(actual_value):
            return {"passed": False, "status": "unable_to_assess", "value": None, "reason": "missing_value"}
        passed = evaluate(parsed_rule.get("operator", "<="), actual_value, parsed_rule.get("value"))
        return {
            "passed": passed,
            "status": "compliant" if passed else "violation",
            "value": actual_value,
        }

    # 2. Compound cross-column rule (e.g. payment_currency != received_currency -> amount <= 5000)
    if rule_type == "compound_cross_column":
        cond_field = parsed_rule.get("condition_field")
        cond_target = parsed_rule.get("condition_target")
        cond_col = mapping_lookup.get(cond_field, cond_field) if mapping_lookup else cond_field
        target_col = mapping_lookup.get(cond_target, cond_target) if mapping_lookup else cond_target
        
        val_a = row.get(cond_col)
        val_b = row.get(target_col)
        if _is_missing(val_a) or _is_missing(val_b):
            return {"passed": False, "status": "unable_to_assess", "value": None, "reason": "missing_condition_value"}

        cond_matches = evaluate(parsed_rule.get("condition_operator", "!="), val_a, val_b)
        
        if not cond_matches:
            # Condition not met -> compliant
            return {"passed": True, "status": "compliant", "value": row.get(mapped_column)}
            
        # Condition met -> must satisfy consequent
        actual_value = row.get(mapped_column)
        if _is_missing(actual_value):
            return {"passed": False, "status": "unable_to_assess", "value": None, "reason": "missing_value"}
        passed = evaluate(parsed_rule.get("operator", "<="), actual_value, parsed_rule.get("value"))
        return {
            "passed": passed,
            "status": "compliant" if passed else "violation",
            "value": actual_value,
        }

    # 3. Standard compound rule (e.g. payment_format == 'Cash' -> amount <= 7500)
    if rule_type == "compound":
        cond_field = parsed_rule.get("condition_field")
        cond_col = mapping_lookup.get(cond_field, cond_field) if mapping_lookup else cond_field
        actual_cond_val = row.get(cond_col)
        expected_cond_val = parsed_rule.get("condition_value")
        
        if _is_missing(actual_cond_val):
            return {"passed": False, "status": "unable_to_assess", "value": None, "reason": "missing_condition_value"}

        cond_matches = evaluate(parsed_rule.get("condition_operator", "=="), actual_cond_val, expected_cond_val)
        
        if not cond_matches:
            # Condition not met -> compliant
            return {"passed": True, "status": "compliant", "value": row.get(mapped_column)}
            
        # Condition met -> must satisfy consequent
        actual_value = row.get(mapped_column)
        if _is_missing(actual_value):
            return {"passed": False, "status": "unable_to_assess", "value": None, "reason": "missing_value"}

        op = parsed_rule.get("operator", "<=")
        expected_val = parsed_rule.get("value")

        # Validate numeric type when comparison operator is numeric (<, <=, >, >=)
        if op in ("<=", "<", ">=", ">") and isinstance(expected_val, (int, float)):
            if isinstance(actual_value, str):
                try:
                    actual_value = float(actual_value) if "." in actual_value else int(actual_value)
                except (ValueError, TypeError):
                    return {"passed": False, "status": "unable_to_assess", "value": actual_value, "reason": "invalid_amount"}
            elif not isinstance(actual_value, (int, float)) or isinstance(actual_value, bool):
                return {"passed": False, "status": "unable_to_assess", "value": actual_value, "reason": "invalid_amount"}

        # Check currency compatibility for USD-denominated cash screening rules
        is_usd_rule = (
            parsed_rule.get("currency") == "USD"
            or (parsed_rule.get("condition_value") == "Cash" and expected_val == 10000)
        )
        if is_usd_rule:
            curr_col = None
            for cand in ["payment_currency", "currency", "Payment Currency", "Currency", "receiving_currency", "Receiving Currency"]:
                mapped_cand = mapping_lookup.get(cand, cand) if mapping_lookup else cand
                if mapped_cand in row:
                    curr_col = mapped_cand
                    break
            if curr_col and curr_col in row:
                curr_val = row.get(curr_col)
                if _is_missing(curr_val):
                    return {"passed": False, "status": "unable_to_assess", "value": actual_value, "reason": "missing_currency"}
                norm_curr = str(curr_val).strip().lower()
                if norm_curr not in ("usd", "us dollar", "us dollars", "$"):
                    return {"passed": False, "status": "unable_to_assess", "value": actual_value, "reason": "non_usd_currency"}

        passed = evaluate(op, actual_value, expected_val)
        return {
            "passed": passed,
            "status": "compliant" if passed else "violation",
            "value": actual_value,
        }

    # 4. Cross-column comparison rule (e.g. sender_account != receiver_account)
    target_field = parsed_rule.get("target_field")
    if target_field and mapping_lookup and (target_field in mapping_lookup or target_field in row):
        target_col = mapping_lookup.get(target_field, target_field)
        actual_value = row.get(mapped_column)
        target_value = row.get(target_col)
        if _is_missing(actual_value) or _is_missing(target_value):
            return {"passed": False, "status": "unable_to_assess", "value": actual_value, "reason": "missing_value"}
        passed = evaluate(parsed_rule.get("operator", "!="), actual_value, target_value)
        return {
            "passed": passed,
            "status": "compliant" if passed else "violation",
            "value": actual_value,
        }

    # 5. Standard single rule
    actual_value = row.get(mapped_column)
    op = parsed_rule.get("operator", "==")
    rule_value = parsed_rule.get("value")
    
    if _is_missing(actual_value):
        return {"passed": False, "status": "unable_to_assess", "value": None, "reason": "missing_value"}

    if op in ("<=", "<", ">=", ">") and isinstance(rule_value, (int, float)):
        if isinstance(actual_value, str):
            try:
                actual_value = float(actual_value) if "." in actual_value else int(actual_value)
            except (ValueError, TypeError):
                return {"passed": False, "status": "unable_to_assess", "value": actual_value, "reason": "invalid_amount"}
        elif not isinstance(actual_value, (int, float)) or isinstance(actual_value, bool):
            return {"passed": False, "status": "unable_to_assess", "value": actual_value, "reason": "invalid_amount"}

    if parsed_rule.get("currency") == "USD":
        curr_col = None
        for cand in ["payment_currency", "currency", "Payment Currency", "Currency", "receiving_currency", "Receiving Currency"]:
            mapped_cand = mapping_lookup.get(cand, cand) if mapping_lookup else cand
            if mapped_cand in row:
                curr_col = mapped_cand
                break
        if curr_col and curr_col in row:
            curr_val = row.get(curr_col)
            if _is_missing(curr_val):
                return {"passed": False, "status": "unable_to_assess", "value": actual_value, "reason": "missing_currency"}
            norm_curr = str(curr_val).strip().lower()
            if norm_curr not in ("usd", "us dollar", "us dollars", "$"):
                return {"passed": False, "status": "unable_to_assess", "value": actual_value, "reason": "non_usd_currency"}

    passed = evaluate(op, actual_value, rule_value)
    return {
        "passed": passed,
        "status": "compliant" if passed else "violation",
        "value": actual_value,
    }
