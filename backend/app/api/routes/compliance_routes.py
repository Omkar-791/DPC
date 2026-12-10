"""
compliance_routes.py
--------------------
REST API endpoints for cross-referencing datasets against dynamic rules 
to evaluate data policy compliance metrics.
"""

from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

from app.rule_engine.orchestrator import run_compliance_check
from app.services.compliance_pipeline_runner import (
    extract_policy_artifacts,
    run_offline_compliance_pipeline,
)
from app.services.pdf_extractor import extract_text_from_pdf
from app.utils.json_utils import normalize_for_json

router = APIRouter()

# ---------------------------------------------------------------------------
# Contract Definition
# ---------------------------------------------------------------------------

class DatasetPayloadSchema(BaseModel):
    dataset_id: str
    columns: List[str]
    rows: List[Dict[str, Any]]

class MappingPayloadSchema(BaseModel):
    rule_field: str
    mapped_column: Any # Can be str or None
    confidence: float
    match_type: str

class ComplianceRequest(BaseModel):
    dataset: DatasetPayloadSchema
    rules: List[str]
    mappings: List[MappingPayloadSchema]

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/check")
async def check_compliance(request: ComplianceRequest):
    """
    Evaluates a standardized dataset against an array of policy rules 
    and returns a summarized report of violations.
    """
    try:
        # 1. Transform Pydantic mapping schemas into raw dictionaries for the orchestrator
        mappings_raw = [m.model_dump() for m in request.mappings]
        dataset_raw = request.dataset.model_dump()
        
        # 2. Execute orchestration
        compliance_report = run_compliance_check(
            dataset=dataset_raw,
            rules_list=request.rules,
            mappings=mappings_raw
        )
        
        # 3. Return results as strictly normalized JSON
        return normalize_for_json(compliance_report)
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Compliance check engine failure: {str(e)}")


@router.post("/extract-policy")
async def extract_policy_endpoint(
    policy_pdf: UploadFile = File(...),
):
    """
    Extracts clauses, structured rules, executable rules, and required rule fields
    from an uploaded policy PDF document.
    Completely isolated from datasets, schema mappings, and compliance evaluations.
    """
    if not policy_pdf or not policy_pdf.filename:
        raise HTTPException(
            status_code=400,
            detail="A valid policy PDF file must be provided. Uploaded file is missing.",
        )

    content = await policy_pdf.read()
    if not content or len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded policy PDF is empty.")
    if len(content) < 50 or not content.lstrip().startswith(b"%PDF"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded policy file is not a valid PDF document (missing %PDF header or unreadable content).",
        )

    prefix = "aml_" if "AML" in policy_pdf.filename.upper() else "policy_"
    t_pdf = tempfile.NamedTemporaryFile(delete=False, prefix=prefix, suffix=".pdf")
    try:
        t_pdf.write(content)
        t_pdf.close()
        pdf_path = Path(t_pdf.name)

        try:
            extracted_text = extract_text_from_pdf(str(pdf_path))
            if not extracted_text or len(extracted_text.strip()) == 0:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded policy PDF contains no readable text or extractable clauses.",
                )
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Uploaded policy PDF could not be parsed: {str(e)}",
            )

        artifacts = extract_policy_artifacts(pdf_path, force_offline_rules=True)
        return normalize_for_json({
            "clauses": artifacts["clauses"],
            "clause_count": artifacts["clause_count"],
            "extracted_rules": artifacts["extracted_rules"],
            "executable_rules": artifacts["executable_rules"],
            "rule_fields": artifacts["rule_fields"],
            "all_rule_fields": artifacts["all_rule_fields"],
            "unsupported_clauses": artifacts["unsupported_clauses"],
        })

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Policy extraction failed: {str(e)}")
    finally:
        try:
            p = Path(t_pdf.name)
            if p.exists():
                p.unlink()
        except Exception:
            pass


@router.post("/run-pipeline")
async def run_pipeline_endpoint(
    policy_pdf: Optional[UploadFile] = File(None),
    dataset_csv: Optional[UploadFile] = File(None),
    use_demo: bool = Query(False, description="Explicitly use repository demo artifacts instead of uploads"),
):
    """
    Executes the complete compliance pipeline vertical slice.
    Uses uploaded files if provided, or defaults to repository demo artifacts ONLY if explicitly requested via use_demo=True.
    Missing, empty, or invalid uploaded files return an HTTP 400 error.
    """
    repo_root = Path(__file__).resolve().parents[4]
    default_pdf = repo_root / "uploads" / "e4a3aec1-9576-4ae2-ae55-82910a4f6cbd.pdf"
    default_csv = repo_root / "uploads" / "demo_transactions.csv"

    temp_files: List[Path] = []
    try:
        # 1. Validate policy PDF (no silent substitution)
        if policy_pdf is not None and policy_pdf.filename:
            content = await policy_pdf.read()
            if not content or len(content) == 0:
                raise HTTPException(status_code=400, detail="Uploaded policy PDF is empty.")
            if len(content) < 50 or not content.lstrip().startswith(b"%PDF"):
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded policy file is not a valid PDF document (missing %PDF header or unreadable content).",
                )
            prefix = "aml_" if "AML" in policy_pdf.filename.upper() else "policy_"
            t_pdf = tempfile.NamedTemporaryFile(delete=False, prefix=prefix, suffix=".pdf")
            t_pdf.write(content)
            t_pdf.close()
            pdf_path = Path(t_pdf.name)
            temp_files.append(pdf_path)

            try:
                extracted_text = extract_text_from_pdf(str(pdf_path))
                if not extracted_text or len(extracted_text.strip()) == 0:
                    raise HTTPException(
                        status_code=400,
                        detail="Uploaded policy PDF contains no readable text or extractable clauses.",
                    )
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Uploaded policy PDF could not be parsed: {str(e)}",
                )
        elif use_demo:
            pdf_path = default_pdf
        else:
            raise HTTPException(
                status_code=400,
                detail="A valid policy PDF file must be provided. Uploaded file is missing.",
            )

        # 2. Validate dataset CSV (no silent substitution)
        if dataset_csv is not None and dataset_csv.filename:
            content = await dataset_csv.read()
            if not content or len(content.strip()) == 0:
                raise HTTPException(status_code=400, detail="Uploaded dataset CSV is empty.")
            try:
                decoded_head = content[:2048].decode("utf-8", errors="replace")
                lines = [l for l in decoded_head.splitlines() if l.strip()]
                if len(lines) == 0 or "," not in lines[0]:
                    raise HTTPException(
                        status_code=400,
                        detail="Uploaded dataset file does not appear to be a valid comma-separated CSV.",
                    )
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Invalid CSV content: {str(e)}")

            prefix = "aml_" if "AML" in dataset_csv.filename.upper() else "dataset_"
            t_csv = tempfile.NamedTemporaryFile(delete=False, prefix=prefix, suffix=".csv")
            t_csv.write(content)
            t_csv.close()
            csv_path = Path(t_csv.name)
            temp_files.append(csv_path)
        elif use_demo:
            csv_path = default_csv
        else:
            raise HTTPException(
                status_code=400,
                detail="A valid dataset CSV file must be provided. Uploaded file is missing.",
            )

        result = run_offline_compliance_pipeline(
            policy_pdf_path=pdf_path,
            dataset_csv_path=csv_path,
            enable_ml=True,
            force_offline_rules=True,
        )
        return normalize_for_json(result)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Compliance pipeline execution failed: {str(e)}")
    finally:
        for p in temp_files:
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass


@router.get("/demo-report")
async def get_demo_report_endpoint():
    """
    Returns the pre-evaluated compliance report for the demo artifacts
    (Policy PDF and demo_transactions.csv).
    """
    repo_root = Path(__file__).resolve().parents[4]
    default_pdf = repo_root / "uploads" / "e4a3aec1-9576-4ae2-ae55-82910a4f6cbd.pdf"
    default_csv = repo_root / "uploads" / "demo_transactions.csv"

    try:
        result = run_offline_compliance_pipeline(
            policy_pdf_path=default_pdf,
            dataset_csv_path=default_csv,
            enable_ml=True,
            force_offline_rules=True,
        )
        return normalize_for_json(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate demo report: {str(e)}")
