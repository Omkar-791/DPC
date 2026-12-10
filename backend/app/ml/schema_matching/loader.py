"""
Dataset loader and validation module for the T2D-SM-WH schema matching benchmark.

Provides validated, memory-conscious loading for train, valid, and test splits.
Each correspondence record resolves the source table, target DBpedia table,
column names, column indices, and binary match label.
"""

from dataclasses import dataclass, field
import csv
import os
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import pandas as pd


class T2DValidationError(Exception):
    """Raised when correspondence validation fails in strict mode."""
    pass


@dataclass(frozen=True)
class ValidationErrorItem:
    """Represents a single validation error in a correspondence dataset."""
    split: str
    row_index: int
    table_name: str
    error_type: str  # MISSING_TABLE, INVALID_INDEX, HEADER_MISMATCH, INVALID_LABEL, PARSE_ERROR
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "split": self.split,
            "row_index": self.row_index,
            "table_name": self.table_name,
            "error_type": self.error_type,
            "message": self.message,
        }


@dataclass(frozen=True)
class CorrespondenceRecord:
    """
    Structured representation of a single labeled schema correspondence pair.
    
    Attributes:
        table_name: Base table identifier without extension (e.g., '57938705_0_8737506792349461963')
        source_column_name: Header name from the source web table (left)
        source_column_index: 0-based column index in the web table
        target_column_name: Header name from the target DBpedia table (right)
        target_column_index: 0-based column index in the DBpedia table
        label: Binary integer (1 = positive match / semantic match, 0 = negative candidate)
        split: Benchmark split name ('train', 'valid', or 'test')
        raw_index: Original row index in the correspondence CSV if present
    """
    table_name: str
    source_column_name: str
    source_column_index: int
    target_column_name: str
    target_column_index: int
    label: int
    split: str
    raw_index: Optional[int] = None

    @property
    def is_positive(self) -> bool:
        return self.label == 1

    @property
    def table_filename(self) -> str:
        return f"{self.table_name}.csv" if not self.table_name.endswith(".csv") else self.table_name

    def to_dict(self) -> Dict[str, Any]:
        return {
            "table_name": self.table_name,
            "source_column_name": self.source_column_name,
            "source_column_index": self.source_column_index,
            "target_column_name": self.target_column_name,
            "target_column_index": self.target_column_index,
            "label": self.label,
            "split": self.split,
            "raw_index": self.raw_index,
        }


@dataclass
class TableMetadata:
    """Metadata describing a web or DBpedia table without loading all cell data into memory."""
    table_name: str
    file_path: Path
    headers: List[str]
    num_rows: int
    num_columns: int


@dataclass
class T2DSplit:
    """
    Represents a loaded benchmark split with its validated correspondence records.
    """
    split_name: str
    records: List[CorrespondenceRecord]
    validation_errors: List[ValidationErrorItem] = field(default_factory=list)

    @property
    def total_pairs(self) -> int:
        return len(self.records)

    @property
    def positive_count(self) -> int:
        return sum(1 for r in self.records if r.label == 1)

    @property
    def negative_count(self) -> int:
        return sum(1 for r in self.records if r.label == 0)

    @property
    def positive_ratio(self) -> float:
        return (self.positive_count / self.total_pairs) if self.total_pairs > 0 else 0.0

    @property
    def negative_ratio(self) -> float:
        return (self.negative_count / self.total_pairs) if self.total_pairs > 0 else 0.0

    @property
    def unique_tables(self) -> List[str]:
        seen = set()
        tables = []
        for r in self.records:
            if r.table_name not in seen:
                seen.add(r.table_name)
                tables.append(r.table_name)
        return tables

    def get_records_for_table(self, table_name: str) -> List[CorrespondenceRecord]:
        clean_name = table_name[:-4] if table_name.endswith(".csv") else table_name
        return [r for r in self.records if r.table_name == clean_name]

    def to_dataframe(self) -> pd.DataFrame:
        """Converts correspondence records to a Pandas DataFrame."""
        return pd.DataFrame([r.to_dict() for r in self.records])


class T2DLoader:
    """
    Memory-conscious, validated dataset loader for the T2D-SM-WH benchmark.
    
    Supports:
      - Validated loading of 'train', 'valid', and 'test' splits
      - Integrity checks for table files, column indices, header names, and labels
      - Memory-conscious extraction of non-null column samples
      - Table header and metadata inspection with lightweight caching
    """

    SUPPORTED_SPLITS = ("train", "valid", "test")

    def __init__(self, base_dir: Optional[Union[str, Path]] = None, cache_headers: bool = True):
        """
        Initialize the T2DLoader.
        
        Args:
            base_dir: Path to `t2d_sm_wh` benchmark directory. If None, auto-resolves
                      from known repository locations.
            cache_headers: Whether to cache parsed table headers in memory.
        """
        self.base_dir = self._resolve_base_dir(base_dir)
        self.cache_headers = cache_headers
        self._header_cache: Dict[str, List[str]] = {}
        self._row_count_cache: Dict[str, int] = {}

    def _resolve_base_dir(self, custom_path: Optional[Union[str, Path]]) -> Path:
        """Resolves the benchmark path cleanly across environments."""
        if custom_path:
            p = Path(custom_path)
            if p.exists() and p.is_dir():
                return p.resolve()
            raise FileNotFoundError(f"Specified T2D benchmark directory does not exist: {custom_path}")

        # Try relative paths from current file and repository root
        candidates = [
            Path(__file__).resolve().parents[4] / "data" / "ml" / "schema_matching" / "t2d_sm_wh",
            Path.cwd() / "data" / "ml" / "schema_matching" / "t2d_sm_wh",
            Path(r"D:\VIT\TY\SEM1\ML_CP\CP\DPC\data\ml\schema_matching\t2d_sm_wh"),
        ]
        for candidate in candidates:
            if candidate.exists() and candidate.is_dir():
                return candidate.resolve()

        raise FileNotFoundError(
            "Could not automatically locate 'data/ml/schema_matching/t2d_sm_wh'. "
            "Please provide an explicit base_dir."
        )

    @staticmethod
    def normalize_table_name(table_name: str) -> str:
        """Normalizes a table name to strip any .csv suffix."""
        return table_name[:-4] if table_name.endswith(".csv") else table_name

    @staticmethod
    def ensure_csv_filename(table_name: str) -> str:
        """Ensures the table name ends with .csv for filesystem operations."""
        return table_name if table_name.endswith(".csv") else f"{table_name}.csv"

    def get_split_dir(self, split: str) -> Path:
        """Returns the split directory path (e.g., base_dir / 'train')."""
        if split not in self.SUPPORTED_SPLITS:
            raise ValueError(f"Unknown split '{split}'. Must be one of {self.SUPPORTED_SPLITS}")
        return self.base_dir / split

    def get_correspondence_path(self, split: str) -> Path:
        """Returns the path to {split}_correspondences.csv."""
        return self.get_split_dir(split) / f"{split}_correspondences.csv"

    def get_table_path(self, split: str, table_name: str, is_source: bool = True) -> Path:
        """
        Returns the path to a table CSV.
        
        Args:
            split: 'train', 'valid', or 'test'
            table_name: Table identifier (with or without .csv)
            is_source: True for web tables (source), False for DBpedia tables (target)
        """
        sub_folder = "webtables" if is_source else "dbpedia_tables"
        filename = self.ensure_csv_filename(table_name)
        return self.get_split_dir(split) / sub_folder / filename

    def get_table_headers(self, file_path: Path) -> List[str]:
        """
        Memory-conscious header extraction.
        Reads only the first line of the CSV and caches it if enabled.
        """
        path_key = str(file_path.resolve())
        if self.cache_headers and path_key in self._header_cache:
            return self._header_cache[path_key]

        if not file_path.exists():
            raise FileNotFoundError(f"Table file not found: {file_path}")

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            try:
                headers = next(reader)
            except StopIteration:
                headers = []

        if self.cache_headers:
            self._header_cache[path_key] = headers

        return headers

    def get_table_row_count(self, file_path: Path) -> int:
        """Counts the total data rows in a CSV without loading contents into memory."""
        path_key = str(file_path.resolve())
        if path_key in self._row_count_cache:
            return self._row_count_cache[path_key]

        if not file_path.exists():
            raise FileNotFoundError(f"Table file not found: {file_path}")

        count = 0
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            # Skip header line
            next(f, None)
            for _ in f:
                count += 1

        self._row_count_cache[path_key] = count
        return count

    def get_column_samples(
        self,
        file_path: Path,
        col_index: int,
        max_samples: int = 5,
        strip_empty: bool = True,
    ) -> List[str]:
        """
        Memory-conscious generator that streams rows until max_samples non-empty values are found.
        Does not load the whole dataset into memory.
        """
        if not file_path.exists():
            return []

        samples: List[str] = []
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            # Skip header
            next(reader, None)
            for row in reader:
                if len(row) > col_index:
                    val = row[col_index].strip() if strip_empty else row[col_index]
                    if val:
                        samples.append(val)
                        if len(samples) >= max_samples:
                            break
        return samples

    def get_table_metadata(self, split: str, table_name: str, is_source: bool = True) -> TableMetadata:
        """Retrieves lightweight metadata for a single table."""
        path = self.get_table_path(split, table_name, is_source=is_source)
        headers = self.get_table_headers(path)
        row_count = self.get_table_row_count(path)
        return TableMetadata(
            table_name=self.normalize_table_name(table_name),
            file_path=path,
            headers=headers,
            num_rows=row_count,
            num_columns=len(headers),
        )

    def load_split(
        self,
        split: str,
        validate: bool = True,
        strict: bool = False,
    ) -> T2DSplit:
        """
        Loads and validates a single benchmark split.
        
        Args:
            split: 'train', 'valid', or 'test'
            validate: Whether to validate table existence, indices, headers, and labels
            strict: If True, raises T2DValidationError on the first validation failure.
                    If False, collects all errors into T2DSplit.validation_errors.
        """
        corr_path = self.get_correspondence_path(split)
        if not corr_path.exists():
            raise FileNotFoundError(f"Correspondence file not found: {corr_path}")

        records: List[CorrespondenceRecord] = []
        errors: List[ValidationErrorItem] = []

        with open(corr_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row_idx, row in enumerate(reader):
                parsed_record, record_errors = self._parse_and_validate_row(
                    row, split=split, row_idx=row_idx, validate=validate
                )
                if record_errors:
                    errors.extend(record_errors)
                    if strict:
                        first_err = record_errors[0]
                        raise T2DValidationError(
                            f"Validation failed in {split} at row {row_idx}: {first_err.message}"
                        )
                if parsed_record:
                    records.append(parsed_record)

        return T2DSplit(split_name=split, records=records, validation_errors=errors)

    def _parse_and_validate_row(
        self,
        row: Dict[str, str],
        split: str,
        row_idx: int,
        validate: bool = True,
    ) -> Tuple[Optional[CorrespondenceRecord], List[ValidationErrorItem]]:
        """Parses and validates a single correspondence record."""
        errors: List[ValidationErrorItem] = []

        raw_table = row.get("table_name", "").strip()
        table_name = self.normalize_table_name(raw_table)

        col_left = row.get("column_name_left", "").strip()
        raw_idx_left = row.get("column_index_left", "").strip()

        col_right = row.get("column_name_right", "").strip()
        raw_idx_right = row.get("column_index_right", "").strip()

        raw_label = row.get("label", "").strip()
        raw_idx_str = row.get("", "").strip()
        raw_index = int(raw_idx_str) if raw_idx_str.isdigit() else row_idx

        # 1. Parse integer indices
        try:
            idx_left = int(raw_idx_left)
            if idx_left < 0:
                errors.append(ValidationErrorItem(
                    split=split, row_index=row_idx, table_name=table_name,
                    error_type="INVALID_INDEX",
                    message=f"Negative left column index: {idx_left}"
                ))
        except (ValueError, TypeError):
            idx_left = -1
            errors.append(ValidationErrorItem(
                split=split, row_index=row_idx, table_name=table_name,
                error_type="PARSE_ERROR",
                message=f"Could not parse left column index: '{raw_idx_left}'"
            ))

        try:
            idx_right = int(raw_idx_right)
            if idx_right < 0:
                errors.append(ValidationErrorItem(
                    split=split, row_index=row_idx, table_name=table_name,
                    error_type="INVALID_INDEX",
                    message=f"Negative right column index: {idx_right}"
                ))
        except (ValueError, TypeError):
            idx_right = -1
            errors.append(ValidationErrorItem(
                split=split, row_index=row_idx, table_name=table_name,
                error_type="PARSE_ERROR",
                message=f"Could not parse right column index: '{raw_idx_right}'"
            ))

        # 2. Parse and validate label (must be 0 or 1)
        if raw_label not in ("0", "1"):
            errors.append(ValidationErrorItem(
                split=split, row_index=row_idx, table_name=table_name,
                error_type="INVALID_LABEL",
                message=f"Label must be 0 or 1, found: '{raw_label}'"
            ))
            label = -1
        else:
            label = int(raw_label)

        # 3. Validate against actual table files
        if validate and table_name:
            web_path = self.get_table_path(split, table_name, is_source=True)
            if not web_path.exists():
                errors.append(ValidationErrorItem(
                    split=split, row_index=row_idx, table_name=table_name,
                    error_type="MISSING_TABLE",
                    message=f"Source web table does not exist: {web_path.name}"
                ))
            else:
                try:
                    web_headers = self.get_table_headers(web_path)
                    if idx_left >= len(web_headers):
                        errors.append(ValidationErrorItem(
                            split=split, row_index=row_idx, table_name=table_name,
                            error_type="INVALID_INDEX",
                            message=f"Source index {idx_left} >= column count {len(web_headers)}"
                        ))
                    elif web_headers[idx_left] != col_left:
                        errors.append(ValidationErrorItem(
                            split=split, row_index=row_idx, table_name=table_name,
                            error_type="HEADER_MISMATCH",
                            message=f"Source header at idx {idx_left} is '{web_headers[idx_left]}', expected '{col_left}'"
                        ))
                except Exception as e:
                    errors.append(ValidationErrorItem(
                        split=split, row_index=row_idx, table_name=table_name,
                        error_type="PARSE_ERROR",
                        message=f"Error reading source table headers: {e}"
                    ))

            db_path = self.get_table_path(split, table_name, is_source=False)
            if not db_path.exists():
                errors.append(ValidationErrorItem(
                    split=split, row_index=row_idx, table_name=table_name,
                    error_type="MISSING_TABLE",
                    message=f"Target DBpedia table does not exist: {db_path.name}"
                ))
            else:
                try:
                    db_headers = self.get_table_headers(db_path)
                    if idx_right >= len(db_headers):
                        errors.append(ValidationErrorItem(
                            split=split, row_index=row_idx, table_name=table_name,
                            error_type="INVALID_INDEX",
                            message=f"Target index {idx_right} >= column count {len(db_headers)}"
                        ))
                    elif db_headers[idx_right] != col_right:
                        errors.append(ValidationErrorItem(
                            split=split, row_index=row_idx, table_name=table_name,
                            error_type="HEADER_MISMATCH",
                            message=f"Target header at idx {idx_right} is '{db_headers[idx_right]}', expected '{col_right}'"
                        ))
                except Exception as e:
                    errors.append(ValidationErrorItem(
                        split=split, row_index=row_idx, table_name=table_name,
                        error_type="PARSE_ERROR",
                        message=f"Error reading target table headers: {e}"
                    ))

        # Build record even if validation had non-fatal warnings (or if label is valid)
        record = CorrespondenceRecord(
            table_name=table_name,
            source_column_name=col_left,
            source_column_index=idx_left,
            target_column_name=col_right,
            target_column_index=idx_right,
            label=label,
            split=split,
            raw_index=raw_index,
        )

        return record, errors

    def load_all(self, validate: bool = True, strict: bool = False) -> Dict[str, T2DSplit]:
        """Loads all supported benchmark splits: train, valid, test."""
        return {
            split: self.load_split(split, validate=validate, strict=strict)
            for split in self.SUPPORTED_SPLITS
        }
