"""
app/utils/json_utils.py
-----------------------
Utility functions for normalizing complex Python/NumPy/Pandas data structures
into strictly compliant RFC 8259 JSON-serializable types.
"""

import datetime
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def normalize_for_json(obj: Any) -> Any:
    """
    Recursively normalizes an arbitrary Python object into strictly JSON-compliant types.
    
    Guarantees:
      - None, pd.NA, pd.NaT -> None (serializes to JSON null)
      - math.isnan(x), math.isinf(x) -> None (no NaN or Infinity reach serialization)
      - bool, np.bool_ -> native bool (preserves True and False)
      - int, np.integer -> native int (preserves 0)
      - float, np.floating -> native float (preserves 0.0)
      - pd.Timestamp, datetime.datetime, datetime.date -> ISO-8601 string
      - np.datetime64 -> ISO-8601 string
      - dict -> dict with string keys and normalized values
      - list, tuple, set, np.ndarray, pd.Series -> list of normalized items
      - pd.DataFrame -> list of row dicts
      - Path -> str
    """
    if obj is None:
        return None

    # Handle pandas missing value singletons
    if obj is pd.NA or obj is pd.NaT:
        return None

    # Booleans (must check before int because bool is a subclass of int in Python)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)

    # Integers (preserves 0)
    if isinstance(obj, (int, np.integer)):
        return int(obj)

    # Floats (preserves 0.0, maps NaN and Inf to None)
    if isinstance(obj, (float, np.floating)):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return float(obj)

    # Strings
    if isinstance(obj, str):
        return obj

    # Timestamps & Dates
    if isinstance(obj, (pd.Timestamp, datetime.datetime, datetime.date)):
        if pd.isna(obj):
            return None
        return obj.isoformat()

    if isinstance(obj, np.datetime64):
        if pd.isna(obj):
            return None
        try:
            return pd.to_datetime(obj).isoformat()
        except Exception:
            return str(obj)

    # Paths
    if isinstance(obj, Path):
        return str(obj)

    # Dictionaries
    if isinstance(obj, dict):
        return {str(k): normalize_for_json(v) for k, v in obj.items()}

    # Sequences
    if isinstance(obj, (list, tuple, set)):
        return [normalize_for_json(x) for x in obj]

    # NumPy arrays
    if isinstance(obj, np.ndarray):
        return [normalize_for_json(x) for x in obj.tolist()]

    # Pandas Series & DataFrame
    if isinstance(obj, pd.Series):
        return [normalize_for_json(x) for x in obj.tolist()]

    if isinstance(obj, pd.DataFrame):
        return normalize_for_json(obj.to_dict(orient="records"))

    # Pydantic models (v1 and v2)
    if hasattr(obj, "model_dump") and callable(getattr(obj, "model_dump")):
        return normalize_for_json(obj.model_dump())
    if hasattr(obj, "dict") and callable(getattr(obj, "dict")):
        return normalize_for_json(obj.dict())

    # Fallback for unrecognized scalar types
    return str(obj)
