"""
dataset_routes.py
-----------------
REST API endpoints for uploading, ingesting, and retrieving structured datasets.
"""

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.services.dataset_ingestion_service import ingest_dataset
from app.services.dataset_standardizer import standardize_dataset
from app.services.dataset_metadata import extract_metadata

router = APIRouter()


# ── Response schemas ──────────────────────────────────────────────────────────

class MetadataResponse(BaseModel):
    total_rows: int
    total_columns: int
    column_types: Dict[str, str]


class DatasetIngestionResponse(BaseModel):
    dataset_id: str
    columns: List[str]
    rows: List[Dict[str, Any]]
    metadata: MetadataResponse


class DemoDatasetResponse(BaseModel):
    dataset_id: str
    file_name: str
    file_size: int
    columns: List[str]
    rows: List[Dict[str, Any]]
    total_rows: int
    metadata: MetadataResponse
    raw_csv: str


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/upload", response_model=DatasetIngestionResponse)
async def upload_dataset(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),          # DB injected — enables persistence
):
    if not file:
        raise HTTPException(status_code=400, detail={"error": "File missing"})

    try:
        # ingest_dataset now persists to DB and keeps _current_df in sync
        result = ingest_dataset(file, db=db)
        print("Dataset available in chat:", True)
    except ValueError as e:
        msg = str(e)
        if "Unsupported" in msg:
            raise HTTPException(status_code=415, detail={"error": "Unsupported file type", "details": msg})
        elif "Empty dataset" in msg:
            raise HTTPException(status_code=422, detail={"error": "Empty dataset", "details": msg})
        elif "Corrupt file" in msg:
            raise HTTPException(status_code=400, detail={"error": "Corrupt file", "details": msg})
        else:
            raise HTTPException(status_code=400, detail={"error": "Parsing failure", "details": msg})
    except Exception as e:
        raise HTTPException(status_code=500, detail={"error": "Unexpected failure", "details": str(e)})

    return DatasetIngestionResponse(
        dataset_id=result["dataset_id"],
        columns=result["columns"],
        rows=result["rows"],
        metadata=result["metadata"],
    )


@router.get("/demo", response_model=DemoDatasetResponse)
def get_demo_dataset():
    """
    Returns the standardized demo dataset (demo_transactions.csv)
    including column definitions, row data, metadata, and raw CSV.
    """
    repo_root = Path(__file__).resolve().parents[4]
    demo_csv = repo_root / "uploads" / "demo_transactions.csv"
    if not demo_csv.exists():
        raise HTTPException(status_code=404, detail="Demo dataset not found")

    df = pd.read_csv(demo_csv)
    standardized = standardize_dataset(df)
    metadata = extract_metadata(df)

    return DemoDatasetResponse(
        dataset_id=standardized["dataset_id"],
        file_name="demo_transactions.csv",
        file_size=demo_csv.stat().st_size,
        columns=standardized["columns"],
        rows=standardized["rows"],
        total_rows=len(standardized["rows"]),
        metadata=MetadataResponse(**metadata),
        raw_csv=demo_csv.read_text(encoding="utf-8"),
    )
