"""
operator_engine.py
------------------
Dynamic evaluation module to apply comparison operators between data points.
"""

from typing import Any, Callable, Dict

# Mapping of operator strings to their respective lambda functions
OPERATOR_MAP: Dict[str, Callable[[Any, Any], bool]] = {
    ">":      lambda l, r: l > r,
    "<":      lambda l, r: l < r,
    ">=":     lambda l, r: l >= r,
    "<=":     lambda l, r: l <= r,
    "==":     lambda l, r: l == r,
    "!=":     lambda l, r: l != r,
    "in":     lambda l, r: (l in r or str(l) in [str(x) for x in r]) if isinstance(r, (list, tuple, set)) else str(l) in str(r),
    "not in": lambda l, r: (l not in r and str(l) not in [str(x) for x in r]) if isinstance(r, (list, tuple, set)) else str(l) not in str(r),
}

def evaluate(operator: str, left: Any, right: Any) -> bool:
    """
    Evaluates a single comparison between a left and right value based on the operator.
    
    Args:
        operator: The comparison string (e.g., '>', '==').
        left: The value extracted from the dataset row.
        right: The literal value provided in the rule definition.
        
    Returns:
        bool: True if the condition is met, otherwise False.
        Returns False on invalid comparisons or mismatched types that crash Python.
    """
    if operator not in OPERATOR_MAP:
        return False

    # Normalize boolean string representations
    if isinstance(left, bool) and isinstance(right, str):
        if right.lower() in ("true", "false"):
            right = (right.lower() == "true")
    elif isinstance(right, bool) and isinstance(left, str):
        if left.lower() in ("true", "false"):
            left = (left.lower() == "true")
    # Normalize numeric string representations so numeric comparisons (>, >=, <, <=)
    # work transparently even when the rule value or row value is persisted as a string
    elif isinstance(left, (int, float)) and not isinstance(left, bool) and isinstance(right, str):
        try:
            right = float(right) if "." in right else int(right)
        except (ValueError, TypeError):
            pass
    elif isinstance(right, (int, float)) and not isinstance(right, bool) and isinstance(left, str):
        try:
            left = float(left) if "." in left else int(left)
        except (ValueError, TypeError):
            pass
    # Normalize bracketed list strings for 'in' and 'not in'
    elif operator in ("in", "not in") and isinstance(right, str) and right.strip().startswith("[") and right.strip().endswith("]"):
        inner = right.strip()[1:-1]
        items = [x.strip() for x in inner.split(",") if x.strip()]
        parsed_items = []
        for x in items:
            clean = x.strip("'\"")
            try:
                parsed_items.append(int(clean) if "." not in clean else float(clean))
            except ValueError:
                parsed_items.append(clean)
        right = parsed_items

    try:
        # Perform comparison using the mapped lambda
        return OPERATOR_MAP[operator](left, right)
    except (TypeError, ValueError):
        # Gracefully handle comparison errors (e.g., comparing string to int) 
        # as a compliance violation/failure by returning False.
        return False
