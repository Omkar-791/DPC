"""
rule_parser.py
--------------
Module for parsing string-based policy rules into structured condition objects.
Example: "amount > 1000" -> {"field": "amount", "operator": ">", "value": 1000}
"""

import re
from typing import Any, Dict, Optional

# Supported operator list (ordered with 'not in' before 'in' so greedy prefix matching works)
OPERATORS = [">=", "<=", ">", "<", "==", "!=", "not in", "in"]


def _parse_list_literal(val_str: str) -> Optional[Any]:
    """Helper to parse a bracketed list literal like '[3, 7]' or '[1, 2, 7, 8]'."""
    clean = val_str.strip()
    if clean.startswith("[") and clean.endswith("]"):
        items = [x.strip() for x in clean[1:-1].split(",") if x.strip()]
        res = []
        for item in items:
            inner = item.strip("'\"")
            try:
                res.append(int(inner) if "." not in inner else float(inner))
            except ValueError:
                res.append(inner)
        return res
    return None


def parse_rule(rule_str: str) -> Dict[str, Any]:
    """
    Parses a rule string into its constituent components.
    
    Supports:
      - Standard rules: "age >= 18"
      - Cross-column rules: "sender_account != receiver_account"
      - Compound implication rules: "payment_format == 'Cash' -> amount <= 7500"
      - Compound cross-column rules: "payment_currency != received_currency -> amount <= 5000"
      - Temporal compound rules: "time outside '06:00'..'22:00' -> amount <= 20000"
      
    Args:
        rule_str: The raw rule string.
        
    Returns:
        Dict: Structured rule containing components for execution.
        
    Raises:
        ValueError: If the rule format is invalid or includes an unsupported operator.
    """
    rule_str = rule_str.strip()
    
    # Check for compound implication operator " -> "
    if " -> " in rule_str:
        antecedent_str, consequent_str = rule_str.split(" -> ", 1)
        antecedent_str = antecedent_str.strip()
        consequent_str = consequent_str.strip()
        parsed_consequent = parse_rule(consequent_str)
        
        # Temporal compound rule
        if "outside" in antecedent_str:
            cond_field = antecedent_str.split("outside")[0].strip()
            m_bounds = re.findall(r"['\"]?(\d{2}:\d{2})['\"]?", antecedent_str)
            bounds = m_bounds if len(m_bounds) >= 2 else ["06:00", "22:00"]
            return {
                "raw_rule": rule_str,
                "rule_type": "temporal_compound",
                "field": parsed_consequent["field"],
                "operator": parsed_consequent["operator"],
                "value": parsed_consequent["value"],
                "condition_field": cond_field,
                "condition_operator": "outside",
                "condition_value": bounds,
            }
            
        # Standard compound or compound cross-column rule
        found_cond_op = None
        for op in sorted(OPERATORS, key=len, reverse=True):
            if op in antecedent_str:
                found_cond_op = op
                break
                
        if found_cond_op:
            c_parts = antecedent_str.split(found_cond_op, 1)
            cond_field = c_parts[0].strip()
            raw_cond_val = c_parts[1].strip()
            
            list_cond_val = _parse_list_literal(raw_cond_val)
            if list_cond_val is not None:
                res = {
                    "raw_rule": rule_str,
                    "rule_type": "compound",
                    "field": parsed_consequent["field"],
                    "operator": parsed_consequent["operator"],
                    "value": parsed_consequent["value"],
                    "condition_field": cond_field,
                    "condition_operator": found_cond_op,
                    "condition_value": list_cond_val,
                }
                if "currency" in parsed_consequent:
                    res["currency"] = parsed_consequent["currency"]
                return res
            # Quoted literal value
            elif (raw_cond_val.startswith("'") and raw_cond_val.endswith("'")) or \
               (raw_cond_val.startswith('"') and raw_cond_val.endswith('"')):
                cond_val = raw_cond_val[1:-1]
                res = {
                    "raw_rule": rule_str,
                    "rule_type": "compound",
                    "field": parsed_consequent["field"],
                    "operator": parsed_consequent["operator"],
                    "value": parsed_consequent["value"],
                    "condition_field": cond_field,
                    "condition_operator": found_cond_op,
                    "condition_value": cond_val,
                }
                if "currency" in parsed_consequent:
                    res["currency"] = parsed_consequent["currency"]
                return res
            elif raw_cond_val.lower() in ("true", "false"):
                cond_val = (raw_cond_val.lower() == "true")
                res = {
                    "raw_rule": rule_str,
                    "rule_type": "compound",
                    "field": parsed_consequent["field"],
                    "operator": parsed_consequent["operator"],
                    "value": parsed_consequent["value"],
                    "condition_field": cond_field,
                    "condition_operator": found_cond_op,
                    "condition_value": cond_val,
                }
                if "currency" in parsed_consequent:
                    res["currency"] = parsed_consequent["currency"]
                return res
            else:
                try:
                    cond_val = float(raw_cond_val) if "." in raw_cond_val else int(raw_cond_val)
                    res = {
                        "raw_rule": rule_str,
                        "rule_type": "compound",
                        "field": parsed_consequent["field"],
                        "operator": parsed_consequent["operator"],
                        "value": parsed_consequent["value"],
                        "condition_field": cond_field,
                        "condition_operator": found_cond_op,
                        "condition_value": cond_val,
                    }
                    if "currency" in parsed_consequent:
                        res["currency"] = parsed_consequent["currency"]
                    return res
                except ValueError:
                    # Unquoted identifier -> cross-column condition
                    res = {
                        "raw_rule": rule_str,
                        "rule_type": "compound_cross_column",
                        "field": parsed_consequent["field"],
                        "operator": parsed_consequent["operator"],
                        "value": parsed_consequent["value"],
                        "condition_field": cond_field,
                        "condition_operator": found_cond_op,
                        "condition_target": raw_cond_val,
                    }
                    if "currency" in parsed_consequent:
                        res["currency"] = parsed_consequent["currency"]
                    return res
    
    # 1. Identify the operator in the string
    # Sort operators by length descending to match multi-char operators (>=) before single-char (>)
    found_op = None
    for op in sorted(OPERATORS, key=len, reverse=True):
        if op in rule_str:
            found_op = op
            break
            
    if not found_op:
        raise ValueError(f"Invalid rule format: No supported operator found in '{rule_str}'")
        
    # 2. Split into field and value
    parts = rule_str.split(found_op, 1)
    if len(parts) != 2:
        raise ValueError(f"Invalid rule format: Expected 'field operator value' in '{rule_str}'")
        
    field = parts[0].strip()
    raw_value = parts[1].strip()
    
    # 3. Handle value type conversion (Basic numeric inference)
    parsed_value: Any = raw_value
    target_field = None
    is_cross_column = False
    currency = None
    
    # Check for bracketed list literal
    list_raw_val = _parse_list_literal(raw_value)
    if list_raw_val is not None:
        parsed_value = list_raw_val
    # Check for quotes (indicating string literal)
    elif (raw_value.startswith("'") and raw_value.endswith("'")) or \
       (raw_value.startswith('"') and raw_value.endswith('"')):
        parsed_value = raw_value[1:-1]
    else:
        # Check if currency specified, e.g. "10000 USD", "$10000"
        currency = None
        curr_m = re.match(r'^(?:(USD|\$)\s*)?([0-9]+(?:\.[0-9]+)?)(?:\s*(USD|\$))?$', raw_value.strip(), re.IGNORECASE)
        if curr_m and (curr_m.group(1) or curr_m.group(3)):
            currency = "USD"
            num_str = curr_m.group(2)
            parsed_value = float(num_str) if "." in num_str else int(num_str)
        else:
            # Check if numeric
            try:
                if "." in raw_value:
                    parsed_value = float(raw_value)
                else:
                    parsed_value = int(raw_value)
            except ValueError:
                # Check for boolean literal
                if raw_value.lower() in ("true", "false"):
                    parsed_value = (raw_value.lower() == "true")
                else:
                    # Fallback to string if not numeric
                    parsed_value = raw_value
                    if raw_value.replace("_", "").isalnum():
                        target_field = raw_value
                        is_cross_column = True
                
    result = {
        "raw_rule": rule_str,
        "field": field,
        "operator": found_op,
        "value": parsed_value
    }
    if currency:
        result["currency"] = currency
    if field == "is_laundering":
        result["is_ground_truth"] = True
        result["category"] = "evaluation_only"
    if is_cross_column and target_field:
        result["target_field"] = target_field
        result["rule_type"] = "cross_column"
    return result
