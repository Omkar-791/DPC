"""
Feature engineering pipeline for supervised classical schema matching on T2D-SM-WH.

Transforms labeled (source_column, target_column) pairs into numeric feature vectors
suitable for classical supervised ML models (Logistic Regression, Random Forest, Linear SVM).

Feature Groups:
  A. Header / Lexical Features (11 features)
  B. Data-Type Inference & Compatibility Features (6 features)
  C. Column Profile Features (18 features: 9 source + 9 target)
  D. Pairwise Profile Compatibility Features (6 features)

Total: 41 deterministic, leakage-free features.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import csv
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
import unicodedata

import numpy as np
import pandas as pd

from .loader import CorrespondenceRecord, T2DLoader, T2DSplit


# =====================================================================
# Normalization & String Utilities (Group A)
# =====================================================================

def normalize_header(s: Optional[str]) -> str:
    """
    Conservatively normalizes a column header name.
    
    Steps:
      1. Unicode NFKD decomposition to strip combining accents (e.g., 'Hôpital' -> 'Hopital').
      2. CamelCase / PascalCase boundary splitting (e.g., 'foundedYear' -> 'founded Year').
      3. Replacement of punctuation and separators (_, -, ., #, /, (, )) with spaces.
      4. Lowercasing and whitespace collapse.
      
    Preserves semantic token boundaries without destructive stemming.
    """
    if s is None:
        return ""
    text = str(s).strip()
    if not text:
        return ""

    # 1. Unicode decomposition
    decomposed = unicodedata.normalize("NFKD", text)
    stripped_accents = "".join(c for c in decomposed if not unicodedata.combining(c))

    # 2. CamelCase splitting: 'foundedYear' -> 'founded Year', 'DBPedia' -> 'DB Pedia'
    split_camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", stripped_accents)
    split_camel = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", split_camel)

    # 3. Replace non-alphanumeric separators with spaces
    alpha_spaced = re.sub(r"[^a-zA-Z0-9]+", " ", split_camel)

    # 4. Lowercase and collapse multiple spaces
    return " ".join(alpha_spaced.lower().split())


def tokenize_header(s: Optional[str]) -> List[str]:
    """Extracts normalized whitespace-delimited tokens from a header."""
    norm = normalize_header(s)
    return norm.split() if norm else []


def levenshtein_distance(s1: str, s2: str) -> int:
    """Computes exact Levenshtein edit distance using dynamic programming."""
    if s1 == s2:
        return 0
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)

    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, 1):
        curr = [i] * (len(s2) + 1)
        for j, c2 in enumerate(s2, 1):
            cost = 0 if c1 == c2 else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[len(s2)]


def char_3grams(s: str) -> Set[str]:
    """Generates character 3-grams with boundary markers for short string robustness."""
    if not s:
        return set()
    padded = f"^{s}$"
    if len(padded) < 3:
        return {padded}
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


# =====================================================================
# Data-Type Inference Utilities (Group B)
# =====================================================================

INFERRED_TYPES = ("numeric", "date/datetime", "boolean", "categorical-like", "string/text", "unknown")

_BOOL_SET = {"true", "false", "yes", "no", "t", "f", "0", "1"}
_DATE_REGEXES = [
    re.compile(r"^\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?$"),          # 2006-12-07, 2006/12
    re.compile(r"^\d{1,2}[-./]\d{1,2}[-./]\d{2,4}$"),          # 07-12-2006, 07.12.06
]


def _try_parse_float(v: str) -> Optional[float]:
    """Parses a float from dirty string values with thousand separators or currency marks."""
    if not v:
        return None
    cleaned = v.replace(",", "").replace("$", "").replace("€", "").replace("£", "").strip()
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()
    try:
        return float(cleaned)
    except (ValueError, TypeError):
        return None


def _is_date_string(v: str) -> bool:
    """Checks whether a string matches common calendar date formats."""
    s = v.strip()
    if len(s) < 4:
        return False
    return any(pattern.match(s) is not None for pattern in _DATE_REGEXES)


def infer_column_type(values: Sequence[str]) -> str:
    """
    Conservatively infers a stable semantic data type from observed column cells.
    
    Returns:
      'numeric', 'date/datetime', 'boolean', 'categorical-like', 'string/text', or 'unknown'
    """
    non_null = [str(v).strip() for v in values if v is not None and str(v).strip() != ""]
    if not non_null:
        return "unknown"

    n = len(non_null)

    # 1. Check boolean
    lower_vals = [v.lower() for v in non_null]
    if set(lower_vals).issubset(_BOOL_SET) and len(set(lower_vals)) <= 2:
        return "boolean"

    # 2. Check numeric
    num_count = sum(1 for v in non_null if _try_parse_float(v) is not None)
    if (num_count / n) >= 0.8:
        return "numeric"

    # 3. Check date/datetime
    date_count = sum(1 for v in non_null if _is_date_string(v))
    if (date_count / n) >= 0.8:
        return "date/datetime"

    # 4. Check categorical-like (low cardinality text)
    distinct = len(set(non_null))
    if distinct <= 20 or (distinct <= 50 and (distinct / n) <= 0.25):
        return "categorical-like"

    return "string/text"


# =====================================================================
# Column Profile & Table Cache (Group C & D)
# =====================================================================

@dataclass
class ColumnProfile:
    """Precomputed statistical profile of a single table column."""
    inferred_type: str
    missing_ratio: float
    non_null_ratio: float
    uniqueness_ratio: float
    distinct_count: float
    is_numeric: float
    numeric_min: float
    numeric_max: float
    numeric_mean: float
    numeric_std: float
    total_rows: int


def compute_column_profile(values: Sequence[str], total_rows: int) -> ColumnProfile:
    """
    Computes profile statistics for a single column.
    
    Uses documented consistent sentinel values (0.0) when statistics are not applicable,
    paired with binary indicators (e.g. is_numeric) to prevent NaNs in feature matrices.
    """
    if total_rows <= 0:
        return ColumnProfile(
            inferred_type="unknown",
            missing_ratio=1.0,
            non_null_ratio=0.0,
            uniqueness_ratio=0.0,
            distinct_count=0.0,
            is_numeric=0.0,
            numeric_min=0.0,
            numeric_max=0.0,
            numeric_mean=0.0,
            numeric_std=0.0,
            total_rows=0,
        )

    non_null = [str(v).strip() for v in values if v is not None and str(v).strip() != ""]
    n_non_null = len(non_null)
    n_missing = total_rows - n_non_null

    missing_ratio = float(n_missing / total_rows)
    non_null_ratio = float(n_non_null / total_rows)
    distinct_set = set(non_null)
    distinct_count = float(len(distinct_set))
    uniqueness_ratio = float(distinct_count / n_non_null) if n_non_null > 0 else 0.0

    col_type = infer_column_type(non_null)
    is_num = 1.0 if col_type == "numeric" else 0.0

    # Numeric statistics
    if is_num and n_non_null > 0:
        parsed_floats = [_try_parse_float(v) for v in non_null]
        valid_nums = [x for x in parsed_floats if x is not None]
        if valid_nums:
            n_min = float(min(valid_nums))
            n_max = float(max(valid_nums))
            n_mean = float(sum(valid_nums) / len(valid_nums))
            if len(valid_nums) > 1:
                var = sum((x - n_mean) ** 2 for x in valid_nums) / (len(valid_nums) - 1)
                n_std = float(math.sqrt(max(0.0, var)))
            else:
                n_std = 0.0
        else:
            n_min, n_max, n_mean, n_std = 0.0, 0.0, 0.0, 0.0
    else:
        n_min, n_max, n_mean, n_std = 0.0, 0.0, 0.0, 0.0

    return ColumnProfile(
        inferred_type=col_type,
        missing_ratio=missing_ratio,
        non_null_ratio=non_null_ratio,
        uniqueness_ratio=uniqueness_ratio,
        distinct_count=distinct_count,
        is_numeric=is_num,
        numeric_min=n_min,
        numeric_max=n_max,
        numeric_mean=n_mean,
        numeric_std=n_std,
        total_rows=total_rows,
    )


class TableColumnCache:
    """
    Lightweight in-memory cache to ensure each table CSV is read at most once
    and each column profile is computed at most once.
    """

    def __init__(self, loader: T2DLoader):
        self.loader = loader
        # Key: (split, table_filename, is_source) -> List[List[str]] (columns: col_idx -> list of values)
        self._table_columns_cache: Dict[Tuple[str, str, bool], List[List[str]]] = {}
        # Key: (split, table_filename, is_source, col_idx) -> ColumnProfile
        self._profiles_cache: Dict[Tuple[str, str, bool, int], ColumnProfile] = {}

    def get_column_profile(
        self, split: str, table_name: str, col_index: int, is_source: bool
    ) -> ColumnProfile:
        """Retrieves or calculates the ColumnProfile for a given column."""
        key = (split, self.loader.normalize_table_name(table_name), is_source, col_index)
        if key in self._profiles_cache:
            return self._profiles_cache[key]

        # Load all columns for table if not loaded
        table_key = (split, self.loader.normalize_table_name(table_name), is_source)
        if table_key not in self._table_columns_cache:
            file_path = self.loader.get_table_path(split, table_name, is_source=is_source)
            columns, total_rows = self._read_table_columns(file_path)
            self._table_columns_cache[table_key] = columns

        columns = self._table_columns_cache[table_key]
        if col_index < len(columns):
            values = columns[col_index]
            profile = compute_column_profile(values, total_rows=len(values))
        else:
            profile = compute_column_profile([], total_rows=0)

        self._profiles_cache[key] = profile
        return profile

    def _read_table_columns(self, file_path: Path) -> Tuple[List[List[str]], int]:
        """Reads a CSV file and pivots rows into columns."""
        if not file_path.exists():
            return [], 0

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            try:
                headers = next(reader)
            except StopIteration:
                return [], 0

            num_cols = len(headers)
            columns: List[List[str]] = [[] for _ in range(num_cols)]
            row_count = 0
            for row in reader:
                row_count += 1
                for c in range(num_cols):
                    columns[c].append(row[c] if c < len(row) else "")

        return columns, row_count


# =====================================================================
# Feature Extractors & Output Container
# =====================================================================

@dataclass
class FeatureMatrix:
    """
    Container for extracted feature matrices and ground-truth targets.
    
    Attributes:
        split_name: Name of the benchmark split ('train', 'valid', 'test').
        feature_names: Stable ordered list of feature names.
        X: Pandas DataFrame containing numeric float features (rows = samples, cols = features).
        y: NumPy 1D array of integer labels (0 or 1).
        metadata: Pandas DataFrame preserving traceability info (table_name, column names, indices).
        records: Original correspondence records.
    """
    split_name: str
    feature_names: List[str]
    X: pd.DataFrame
    y: np.ndarray
    metadata: pd.DataFrame
    records: List[CorrespondenceRecord]

    @property
    def shape(self) -> Tuple[int, int]:
        return self.X.shape

    def to_dataframe(self) -> pd.DataFrame:
        """Returns feature matrix concatenated with metadata and target."""
        return pd.concat([self.metadata, self.X, pd.Series(self.y, name="label")], axis=1)


class BaseFeatureExtractor(ABC):
    """Abstract base class for schema-matching feature extraction."""

    @property
    @abstractmethod
    def feature_names(self) -> List[str]:
        """Returns the stable list of feature names extracted by this class."""
        raise NotImplementedError

    @abstractmethod
    def extract_features_for_pair(
        self,
        record: CorrespondenceRecord,
        cache: Optional[TableColumnCache] = None,
    ) -> Dict[str, float]:
        """Extracts features for a single correspondence pair."""
        raise NotImplementedError


class CompositeFeatureExtractor(BaseFeatureExtractor):
    """
    Unified feature extractor combining:
      - Group A: Header / Lexical features
      - Group B: Data-Type compatibility features
      - Group C: Column profile features
      - Group D: Pairwise compatibility features
    
    Supports feature group toggles for future ablation studies.
    """

    FEATURE_NAMES_A = [
        "exact_equality",
        "case_insensitive_equality",
        "normalized_string_equality",
        "normalized_levenshtein_similarity",
        "char_3gram_jaccard",
        "token_jaccard",
        "token_overlap_coefficient",
        "normalized_length_diff",
        "length_ratio",
        "source_token_count",
        "target_token_count",
    ]

    FEATURE_NAMES_B = [
        "same_inferred_type",
        "numeric_numeric_compat",
        "text_text_compat",
        "date_date_compat",
        "categorical_compat",
        "incompatible_type",
    ]

    FEATURE_NAMES_C = [
        "src_missing_ratio",
        "src_non_null_ratio",
        "src_uniqueness_ratio",
        "src_distinct_count",
        "src_is_numeric",
        "src_numeric_min",
        "src_numeric_max",
        "src_numeric_mean",
        "src_numeric_std",
        "tgt_missing_ratio",
        "tgt_non_null_ratio",
        "tgt_uniqueness_ratio",
        "tgt_distinct_count",
        "tgt_is_numeric",
        "tgt_numeric_min",
        "tgt_numeric_max",
        "tgt_numeric_mean",
        "tgt_numeric_std",
    ]

    FEATURE_NAMES_D = [
        "diff_missing_ratio",
        "diff_non_null_ratio",
        "diff_uniqueness_ratio",
        "log_distinct_count_diff",
        "numeric_range_overlap",
        "numeric_mean_rel_diff",
    ]

    def __init__(
        self,
        include_lexical: bool = True,
        include_types: bool = True,
        include_profiles: bool = True,
        include_pairwise: bool = True,
    ):
        self.include_lexical = include_lexical
        self.include_types = include_types
        self.include_profiles = include_profiles
        self.include_pairwise = include_pairwise

        # Construct stable feature names list in fixed order
        names: List[str] = []
        if self.include_lexical:
            names.extend(self.FEATURE_NAMES_A)
        if self.include_types:
            names.extend(self.FEATURE_NAMES_B)
        if self.include_profiles:
            names.extend(self.FEATURE_NAMES_C)
        if self.include_pairwise:
            names.extend(self.FEATURE_NAMES_D)

        self._feature_names = tuple(names)

    @property
    def feature_names(self) -> List[str]:
        return list(self._feature_names)

    def extract_features_from_profiles(
        self,
        source_column: str,
        target_column: str,
        src_prof: Optional[ColumnProfile] = None,
        tgt_prof: Optional[ColumnProfile] = None,
    ) -> Dict[str, float]:
        """
        Extracts all configured feature groups from two column headers and their profiles.
        Used for both batch training and real-time production inference.
        """
        features: Dict[str, float] = {}

        src_raw = source_column
        tgt_raw = target_column

        # -------------------------------------------------------------
        # Group A: Header / Lexical Features
        # -------------------------------------------------------------
        if self.include_lexical:
            s_clean = "" if src_raw is None else str(src_raw).strip()
            t_clean = "" if tgt_raw is None else str(tgt_raw).strip()

            norm_s = normalize_header(s_clean)
            norm_t = normalize_header(t_clean)

            tokens_s = norm_s.split() if norm_s else []
            tokens_t = norm_t.split() if norm_t else []
            set_s = set(tokens_s)
            set_t = set(tokens_t)

            # 1. Exact equality
            features["exact_equality"] = 1.0 if s_clean == t_clean and s_clean != "" else 0.0

            # 2. Case-insensitive equality
            features["case_insensitive_equality"] = (
                1.0 if s_clean.lower() == t_clean.lower() and s_clean != "" else 0.0
            )

            # 3. Normalized-string equality
            features["normalized_string_equality"] = (
                1.0 if norm_s == norm_t and norm_s != "" else 0.0
            )

            # 4. Normalized Levenshtein similarity
            lev_dist = levenshtein_distance(norm_s, norm_t)
            max_len = max(len(norm_s), len(norm_t), 1)
            features["normalized_levenshtein_similarity"] = float(round(1.0 - (lev_dist / max_len), 4))

            # 5. Character 3-gram Jaccard similarity
            grams_s = char_3grams(norm_s)
            grams_t = char_3grams(norm_t)
            union_g = grams_s | grams_t
            if union_g:
                features["char_3gram_jaccard"] = float(round(len(grams_s & grams_t) / len(union_g), 4))
            else:
                features["char_3gram_jaccard"] = 1.0 if norm_s == norm_t else 0.0

            # 6. Token Jaccard similarity
            union_t = set_s | set_t
            if union_t:
                features["token_jaccard"] = float(round(len(set_s & set_t) / len(union_t), 4))
            else:
                features["token_jaccard"] = 1.0 if norm_s == norm_t else 0.0

            # 7. Token overlap coefficient
            min_t = min(len(set_s), len(set_t))
            if min_t > 0:
                features["token_overlap_coefficient"] = float(round(len(set_s & set_t) / min_t, 4))
            else:
                features["token_overlap_coefficient"] = 1.0 if len(set_s) == 0 and len(set_t) == 0 else 0.0

            # 8. Normalized length difference
            len_s = len(norm_s)
            len_t = len(norm_t)
            features["normalized_length_diff"] = float(round(abs(len_s - len_t) / max(len_s, len_t, 1), 4))

            # 9. Length ratio
            features["length_ratio"] = float(round(min(len_s, len_t) / max(len_s, len_t, 1), 4))

            # 10 & 11. Token counts
            features["source_token_count"] = float(len(tokens_s))
            features["target_token_count"] = float(len(tokens_t))

        if src_prof is None:
            src_prof = compute_column_profile([], 0)
        if tgt_prof is None:
            tgt_prof = compute_column_profile([], 0)

        # -------------------------------------------------------------
        # Group B: Data-Type Features
        # -------------------------------------------------------------
        if self.include_types:
            st = src_prof.inferred_type
            tt = tgt_prof.inferred_type

            features["same_inferred_type"] = 1.0 if st == tt and st != "unknown" else 0.0
            features["numeric_numeric_compat"] = 1.0 if st == "numeric" and tt == "numeric" else 0.0
            features["text_text_compat"] = (
                1.0 if st in ("string/text", "categorical-like") and tt in ("string/text", "categorical-like") else 0.0
            )
            features["date_date_compat"] = 1.0 if st == "date/datetime" and tt == "date/datetime" else 0.0
            features["categorical_compat"] = (
                1.0 if st == "categorical-like" and tt == "categorical-like" else 0.0
            )

            # Incompatible: numeric vs text, or date vs pure text
            is_incompat = (
                (st == "numeric" and tt in ("string/text", "categorical-like"))
                or (tt == "numeric" and st in ("string/text", "categorical-like"))
                or (st == "date/datetime" and tt in ("numeric", "boolean"))
                or (tt == "date/datetime" and st in ("numeric", "boolean"))
            )
            features["incompatible_type"] = 1.0 if is_incompat else 0.0

        # -------------------------------------------------------------
        # Group C: Column Profile Features
        # -------------------------------------------------------------
        if self.include_profiles:
            # Source profile
            features["src_missing_ratio"] = float(round(src_prof.missing_ratio, 4))
            features["src_non_null_ratio"] = float(round(src_prof.non_null_ratio, 4))
            features["src_uniqueness_ratio"] = float(round(src_prof.uniqueness_ratio, 4))
            features["src_distinct_count"] = float(src_prof.distinct_count)
            features["src_is_numeric"] = float(src_prof.is_numeric)
            features["src_numeric_min"] = float(src_prof.numeric_min)
            features["src_numeric_max"] = float(src_prof.numeric_max)
            features["src_numeric_mean"] = float(src_prof.numeric_mean)
            features["src_numeric_std"] = float(src_prof.numeric_std)

            # Target profile
            features["tgt_missing_ratio"] = float(round(tgt_prof.missing_ratio, 4))
            features["tgt_non_null_ratio"] = float(round(tgt_prof.non_null_ratio, 4))
            features["tgt_uniqueness_ratio"] = float(round(tgt_prof.uniqueness_ratio, 4))
            features["tgt_distinct_count"] = float(tgt_prof.distinct_count)
            features["tgt_is_numeric"] = float(tgt_prof.is_numeric)
            features["tgt_numeric_min"] = float(tgt_prof.numeric_min)
            features["tgt_numeric_max"] = float(tgt_prof.numeric_max)
            features["tgt_numeric_mean"] = float(tgt_prof.numeric_mean)
            features["tgt_numeric_std"] = float(tgt_prof.numeric_std)

        # -------------------------------------------------------------
        # Group D: Pairwise Compatibility Features
        # -------------------------------------------------------------
        if self.include_pairwise:
            features["diff_missing_ratio"] = float(round(abs(src_prof.missing_ratio - tgt_prof.missing_ratio), 4))
            features["diff_non_null_ratio"] = float(round(abs(src_prof.non_null_ratio - tgt_prof.non_null_ratio), 4))
            features["diff_uniqueness_ratio"] = float(round(abs(src_prof.uniqueness_ratio - tgt_prof.uniqueness_ratio), 4))

            # Scale difference in distinct counts
            log_d_src = math.log10(src_prof.distinct_count + 1.0)
            log_d_tgt = math.log10(tgt_prof.distinct_count + 1.0)
            features["log_distinct_count_diff"] = float(round(abs(log_d_src - log_d_tgt), 4))

            # Numeric range overlap
            both_num = (src_prof.is_numeric == 1.0) and (tgt_prof.is_numeric == 1.0)
            if both_num:
                s_min, s_max = src_prof.numeric_min, src_prof.numeric_max
                t_min, t_max = tgt_prof.numeric_min, tgt_prof.numeric_max
                overlap = max(0.0, min(s_max, t_max) - max(s_min, t_min))
                span = max(s_max, t_max) - min(s_min, t_min)
                features["numeric_range_overlap"] = float(round(overlap / span, 4)) if span > 1e-9 else 1.0

                # Mean scale relative difference
                max_mean = max(abs(src_prof.numeric_mean), abs(tgt_prof.numeric_mean))
                rel_diff = abs(src_prof.numeric_mean - tgt_prof.numeric_mean) / (max_mean + 1.0)
                features["numeric_mean_rel_diff"] = float(round(rel_diff, 4))
            else:
                features["numeric_range_overlap"] = 0.0
                features["numeric_mean_rel_diff"] = 0.0

        return features

    def extract_features_from_values(
        self,
        source_column: str,
        target_column: str,
        source_values: Optional[Sequence[str]] = None,
        target_values: Optional[Sequence[str]] = None,
    ) -> Dict[str, float]:
        """Extracts features given source and target column names and optional observed values."""
        src_prof = compute_column_profile(source_values, len(source_values)) if source_values else None
        tgt_prof = compute_column_profile(target_values, len(target_values)) if target_values else None
        return self.extract_features_from_profiles(source_column, target_column, src_prof, tgt_prof)

    def extract_features_for_pair(
        self,
        record: CorrespondenceRecord,
        cache: Optional[TableColumnCache] = None,
    ) -> Dict[str, float]:
        """Extracts all configured feature groups for a single correspondence pair."""
        need_profiles = self.include_types or self.include_profiles or self.include_pairwise
        if need_profiles and cache is not None:
            src_prof = cache.get_column_profile(
                record.split, record.table_name, record.source_column_index, is_source=True
            )
            tgt_prof = cache.get_column_profile(
                record.split, record.table_name, record.target_column_index, is_source=False
            )
        else:
            src_prof = None
            tgt_prof = None

        return self.extract_features_from_profiles(
            source_column=record.source_column_name,
            target_column=record.target_column_name,
            src_prof=src_prof,
            tgt_prof=tgt_prof,
        )

    def transform(
        self,
        records: List[CorrespondenceRecord],
        loader: Optional[T2DLoader] = None,
        split_name: str = "dataset",
    ) -> FeatureMatrix:
        """
        Transforms a sequence of correspondence records into a FeatureMatrix.
        Ensures strict column ordering and zero missing values.
        """
        cache = TableColumnCache(loader) if loader is not None else None
        feature_names = self.feature_names

        feature_rows: List[List[float]] = []
        labels: List[int] = []
        meta_rows: List[Dict[str, Any]] = []

        for rec in records:
            feat_dict = self.extract_features_for_pair(rec, cache=cache)
            # Ensure stable, identical column ordering
            row_vals = [float(feat_dict.get(fname, 0.0)) for fname in feature_names]
            feature_rows.append(row_vals)
            labels.append(int(rec.label))

            meta_rows.append({
                "split": rec.split,
                "table_name": rec.table_name,
                "source_column": rec.source_column_name,
                "source_index": rec.source_column_index,
                "target_column": rec.target_column_name,
                "target_index": rec.target_column_index,
                "label": rec.label,
            })

        df_X = pd.DataFrame(feature_rows, columns=feature_names, dtype=np.float64)
        df_meta = pd.DataFrame(meta_rows)
        y_arr = np.array(labels, dtype=int)

        return FeatureMatrix(
            split_name=split_name,
            feature_names=feature_names,
            X=df_X,
            y=y_arr,
            metadata=df_meta,
            records=records,
        )


def extract_all_splits(
    loader: Optional[T2DLoader] = None,
    extractor: Optional[CompositeFeatureExtractor] = None,
) -> Dict[str, FeatureMatrix]:
    """
    Extracts feature matrices for all benchmark splits (train, valid, test).
    
    Guarantees:
      - Train/valid/test original benchmark splits strictly intact.
      - 100% identical feature column order across all splits.
      - Zero data leakage (deterministic inductive features).
    """
    if loader is None:
        loader = T2DLoader()
    if extractor is None:
        extractor = CompositeFeatureExtractor()

    results: Dict[str, FeatureMatrix] = {}
    for split_name in ("train", "valid", "test"):
        split_data = loader.load_split(split_name, validate=True, strict=False)
        matrix = extractor.transform(
            records=split_data.records,
            loader=loader,
            split_name=split_name,
        )
        results[split_name] = matrix

    return results
