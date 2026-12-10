# Final Project Architecture Audit

**Project:** Data Policy Compliance (DPC) Agent  
**Version:** 1.0.0 (Stage 9 Final Technical Audit)  
**Date:** November 10, 2026  
**Status:** Audited & Verified  

---

## 1. Executive Architecture Summary

The Data Policy Compliance (DPC) Agent is an end-to-end automated platform that bridges unstructured regulatory policy documents (e.g., AML compliance policies, RBI microfinance Master Directions) and structured tabular datasets (e.g., transaction ledgers, loan portfolios).

The system automates the complete compliance lifecycle:
1. Extracting text and segmenting clauses from policy PDFs.
2. Formulating executable rules from regulatory language.
3. Ingesting and profiling structured business datasets.
4. Resolving schema discrepancies between abstract policy fields and concrete dataset columns using a 4-tier hybrid matching architecture (Exact $\rightarrow$ Normalized $\rightarrow$ Supervised ML $\rightarrow$ Fallback/Abstain).
5. Executing deterministic compliance evaluations with three-valued logic (`compliant`, `violation`, `unable_to_assess`).
6. Classifying violation severities (`HIGH`, `MEDIUM`, `LOW`) and providing clause-traceable explainability.
7. Generating interactive dashboard visualizations and downloadable PDF compliance audit reports.
8. Supporting multi-policy simulation/impact comparison and a RAG-powered interactive compliance advisor.

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document & Data Ingestion"]
        A["Policy PDF Upload"] --> B["PDF Text Extraction\n(pdfplumber / PyMuPDF)"]
        B --> C["Clause Segmentation\n(SpaCy Sentencizer + Regulatory Headings)"]
        D["Dataset CSV Upload"] --> E["Dataset Ingestion & Profiling\n(Pandas / SQLite / PostgreSQL)"]
    end

    subgraph Extraction ["2. Policy Rule Extraction"]
        C --> F["Rule Extractor & Adapter\n(Regex + Regulatory Adapter + Gemini LLM Fallback)"]
        F --> G["Parsed Executable Rules\n(DPC Rule Models)"]
    end

    subgraph Alignment ["3. Schema Correspondence Matching"]
        G -. Rule Fields .-> H["Hybrid Schema Mapper"]
        E -. Dataset Columns .-> H
        H --> H1["Tier 1: Exact Match (1.0)"]
        H1 -- Fail --> H2["Tier 2: Normalized Match (0.9)"]
        H2 -- Fail --> H3["Tier 3: Supervised Classical ML\n(Random Forest on 41 Features, tau=0.25)"]
        H3 -- Fail --> H4["Tier 5: Abstain / No Match (0.0)"]
        H1 --> I["Mapped Column Registry"]
        H2 --> I
        H3 --> I
    end

    subgraph Evaluation ["4. Compliance & Violation Engine"]
        G --> J["Compliance Execution Orchestrator"]
        I --> J
        E --> J
        J --> K["Three-Valued Row Evaluator\n(compliant / violation / unable_to_assess)"]
        K --> L["Violation Severity Classifier\n(HIGH / MEDIUM / LOW)"]
        K --> M["Traceability & Explainer Engine\n(Policy Clause Attribution)"]
    end

    subgraph Presentation ["5. Reporting & User Interface"]
        L --> N["Compliance Summary & PDF Report Builder"]
        M --> N
        N --> O["FastAPI REST Endpoints"]
        O --> P["Next.js 16 Web Dashboard\n(App Router + Turbopack)"]
        C -. Clause Vectors .-> Q["FAISS RAG Store"]
        Q --> R["AI Compliance Chat Advisor\n(Groq LLaMA 3.3 / In-Memory RAG)"]
        R --> P
    end
```

---

## 2. End-to-End Architectural Stage Audit

Below is the verified audit of all 12 functional stages of the DPC Agent, detailing source files, core functions, inputs, outputs, and implementation completeness.

### Stage 1: Policy PDF Upload
- **Primary Source Files:**
  - [`backend/app/api/routes/policy_routes.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/api/routes/policy_routes.py)
  - [`backend/app/services/policy_service.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/services/policy_service.py)
- **Functions:** `upload_policy()`, `save_policy_file()`
- **Inputs:** `UploadFile` (multipart/form-data PDF stream).
- **Outputs:** `PolicyUploadResponse` (`file_id: UUID`, `filename: str`, `status: "pending"`).
- **Implementation Status:** **Implemented**. Files are saved to disk under `uploads/<uuid>.pdf` and registered in the database.

### Stage 2: PDF Text Extraction
- **Primary Source Files:**
  - [`backend/app/services/pdf_extractor.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/services/pdf_extractor.py)
- **Functions:** `extract_text_from_pdf()`, `clean_text()`
- **Inputs:** `file_path: str` (absolute path to PDF on filesystem).
- **Outputs:** `raw_text: str` (normalized Unicode NFKC string with preserved paragraph boundaries).
- **Implementation Status:** **Implemented**. Dual-engine strategy: `pdfplumber` serves as primary extractor; `PyMuPDF` (`fitz`) serves as automatic fallback. Cleans hyphenated line breaks and collapses spacing while preserving paragraph breaks.

### Stage 3: Clause Segmentation
- **Primary Source Files:**
  - [`backend/app/services/clause_segmenter.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/services/clause_segmenter.py)
- **Functions:** `segment_clauses()`, `extract_paragraph_identifier()`, `is_standalone_heading()`
- **Inputs:** `raw_text: str`
- **Outputs:** `clauses: List[str]` (array of discrete policy statements).
- **Implementation Status:** **Implemented**. Uses SpaCy (`en_core_web_sm` / `sentencizer`) with custom regulatory logic to retain paragraph numbering (e.g. `Paragraph 3.3`, `Paragraph 6.6`) and prevent splitting compound clauses across descriptive semicolons or conjunctions.

### Stage 4: Policy Rule Extraction and Adaptation
- **Primary Source Files:**
  - [`backend/app/services/llm_extractor.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/services/llm_extractor.py)
  - [`backend/app/services/rule_adapter.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/services/rule_adapter.py)
  - [`backend/app/rule_engine/rule_parser.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/rule_engine/rule_parser.py)
- **Functions:** `extract_rules_from_clause()`, `adapt_regulatory_rules()`, `parse_string_rule()`
- **Inputs:** `clauses: List[str]`
- **Outputs:** Structured DPC Rule objects and executable rule strings (e.g. `amount <= 10000`, `deposit_lien == False`, `prepayment_penalty == 0`, `delayed_penalty_charged == True -> delayed_penalty_basis == 'overdue_amount'`).
- **Implementation Status:** **Implemented**. Uses deterministic generic regex for mathematical inequalities, an adapted regulatory pattern matcher for RBI loan rules, and a graceful fallback to Gemini API (`google-generativeai`) when complex natural language requires LLM parsing. Unsupported clauses return structured explanations rather than disappearing silently.

### Stage 5: Dataset Upload and Parsing
- **Primary Source Files:**
  - [`backend/app/api/routes/dataset_routes.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/api/routes/dataset_routes.py)
  - [`backend/app/services/dataset_ingestion_service.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/services/dataset_ingestion_service.py)
  - [`backend/app/services/dataset_standardizer.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/services/dataset_standardizer.py)
  - [`backend/app/services/dataset_metadata.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/services/dataset_metadata.py)
- **Functions:** `upload_dataset()`, `ingest_dataset()`, `standardize_dataset()`, `extract_metadata()`
- **Inputs:** `file: UploadFile` (CSV tabular stream).
- **Outputs:** `DatasetIngestionResponse` (`dataset_id: str`, `columns: List[str]`, `rows: List[dict]`, `metadata: {total_rows, total_columns, column_types}`).
- **Implementation Status:** **Implemented**. Parses CSV data, strips invalid characters, infers data types, generates column profiles, and synchronizes memory state with database storage.

### Stage 6: Schema Matching via Hybrid Architecture
- **Primary Source Files:**
  - [`backend/app/schema_mapper/mapping_engine.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/schema_mapper/mapping_engine.py)
  - [`backend/app/schema_mapper/matchers/exact_matcher.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/schema_mapper/matchers/exact_matcher.py)
  - [`backend/app/schema_mapper/matchers/normalized_matcher.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/schema_mapper/matchers/normalized_matcher.py)
  - [`backend/app/ml/schema_matching/predict.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/ml/schema_matching/predict.py)
  - [`backend/app/ml/schema_matching/feature_engineering.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/ml/schema_matching/feature_engineering.py)
- **Functions:** `map_fields()`, `map_single_field()`, `rank_candidates()`, `extract_features_from_values()`
- **Inputs:** `rule_fields: List[str]`, `dataset_columns: List[str]`, `column_data: Optional[Dict[str, List[str]]]`
- **Outputs:** `List[Dict]` containing `rule_field`, `mapped_column`, `confidence`, `match_type` (`exact`, `normalized`, `ml`, `none`).
- **Implementation Status:** **Implemented**. Cascades in strict priority:
  1. Tier 1: Exact casing match (Confidence 1.0)
  2. Tier 2: Normalized alphanumeric match (Confidence 0.9)
  3. Tier 3: Supervised Random Forest ML model on 41 engineered features (Threshold 0.25)
  4. Tier 4: Optional legacy semantic embeddings (disabled by default)
  5. Tier 5: Safe abstention (`mapped_column = None`, Confidence 0.0)

### Stage 7: Compliance Rule Execution
- **Primary Source Files:**
  - [`backend/app/rule_engine/row_evaluator.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/rule_engine/row_evaluator.py)
  - [`backend/app/rule_engine/operator_engine.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/rule_engine/operator_engine.py)
  - [`backend/app/rule_engine/execution_engine.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/rule_engine/execution_engine.py)
  - [`backend/app/rule_engine/orchestrator.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/rule_engine/orchestrator.py)
  - [`backend/app/rule_engine/summary.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/rule_engine/summary.py)
- **Functions:** `evaluate_row()`, `apply_operator()`, `execute_rules_on_dataset()`, `generate_summary()`
- **Inputs:** Parsed rules, column mappings, and tabular dataset.
- **Outputs:** Row-level evaluation statuses (`compliant`, `violation`, `unable_to_assess`), violation counts, compliance rates.
- **Implementation Status:** **Implemented**. Implements rigorous 3-valued compliance evaluation. Missing required fields yield `unable_to_assess` rather than false non-compliance. Supports compound conditionals (`premise -> conclusion`), cross-column comparisons, temporal time intervals, and boolean literals.

### Stage 8: Violation Detection & Severity Scoring
- **Primary Source Files:**
  - [`backend/app/violation_engine/severity.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/violation_engine/severity.py)
  - [`backend/app/violation_engine/enricher.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/violation_engine/enricher.py)
  - [`backend/app/violation_engine/orchestrator.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/violation_engine/orchestrator.py)
  - [`backend/app/violation_engine/models.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/violation_engine/models.py)
- **Functions:** `calculate_severity()`, `enrich_violation()`, `process_violations()`
- **Inputs:** Raw rule violations, dataset row values, rule definitions.
- **Outputs:** Enriched violation records categorized as `HIGH`, `MEDIUM`, or `LOW` severity with risk justification.
- **Implementation Status:** **Implemented**. Applies domain heuristic matrices: mandatory regulatory bans (e.g. deposit lien, unauthorized foreclosure fee) and high monetary threshold breaches score `HIGH`; standard policy variance scores `MEDIUM`; minor record-keeping gaps score `LOW`.

### Stage 9: Explainability and Traceability
- **Primary Source Files:**
  - [`backend/app/explainability_engine/explainer.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/explainability_engine/explainer.py)
  - [`backend/app/services/policy_analysis_orchestrator.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/services/policy_analysis_orchestrator.py)
- **Functions:** `generate_explanation()`, `explain_violation()`, `build_explanations()`
- **Inputs:** Enriched violation events, source policy clause texts, offending record cell values.
- **Outputs:** Human-readable natural-language audit narratives linking every flagged record directly to the exact policy clause, threshold, and observed value.
- **Implementation Status:** **Implemented**. Provides deterministic clause attribution without LLM hallucination for standard evaluations, with optional RAG-augmented synthesis for interactive user queries.

### Stage 10: Compliance Reporting and PDF Export
- **Primary Source Files:**
  - [`backend/app/reporting_engine/report_builder.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/reporting_engine/report_builder.py)
  - [`backend/app/api/routes/report_routes.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/api/routes/report_routes.py)
  - [`frontend/app/dashboard/compliance-report/page.tsx`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/frontend/app/dashboard/compliance-report/page.tsx)
- **Functions:** `build_compliance_report()`, `generate_pdf_report()`, `get_compliance_report()`
- **Inputs:** Compliance run summary, violation distributions, severity counts.
- **Outputs:** Downloadable audit-ready PDF report (`application/pdf`) and JSON API payloads.
- **Implementation Status:** **Implemented**. Generates formal PDF compliance reports complete with executive summaries, severity breakdown charts, unassessed record audits, and rule-by-rule statistics.

### Stage 11: Multi-Policy Analysis
- **Primary Source Files:**
  - [`backend/app/services/policy_analysis_orchestrator.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/services/policy_analysis_orchestrator.py)
  - [`backend/app/api/routes/policy_routes.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/api/routes/policy_routes.py)
  - [`frontend/app/dashboard/policy-simulation/page.tsx`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/frontend/app/dashboard/policy-simulation/page.tsx)
  - [`frontend/app/dashboard/policy-analysis/page.tsx`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/frontend/app/dashboard/policy-analysis/page.tsx)
- **Functions:** `run_policy_analysis()`, `analyze_policies()`
- **Inputs:** Baseline rule set, candidate policy rule sets, dataset.
- **Outputs:** Comparative compliance impact deltas, newly introduced violations, eliminated violations, policy stringency ranking.
- **Implementation Status:** **Implemented**. Enables compliance officers to simulate hypothetical policy revisions or regulatory amendments against existing business data before enforcement.

### Stage 12: RAG-Based AI Advisor
- **Primary Source Files:**
  - [`backend/app/services/chat_service.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/services/chat_service.py)
  - [`backend/app/ai/embedding_service.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/ai/embedding_service.py)
  - [`backend/app/api/routes/chat_routes.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/api/routes/chat_routes.py)
  - [`frontend/app/dashboard/chat/page.tsx`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/frontend/app/dashboard/chat/page.tsx)
- **Functions:** `store_clauses()`, `retrieve()`, `generate_chat_response()`, `_query_dataset()`
- **Inputs:** Natural-language user prompts, policy document context, uploaded dataset.
- **Outputs:** Grounded AI responses answering regulatory inquiries, referencing specific clauses, and computing ad-hoc aggregations over dataset columns.
- **Implementation Status:** **Implemented with Optional Cloud Dependencies**. Uses FAISS indexing on Sentence-Transformers embeddings with graceful fallback to in-memory cosine similarity. Supports Groq API (LLaMA 3.3) for conversational synthesis, with deterministic rule/summary fallback when API keys are absent.

---

## 3. Implementation Completeness Matrix

| Architectural Subsystem | Status | Core Module | Notes |
|:---|:---:|:---|:---|
| **PDF Ingestion & Text Extraction** | **Implemented** | `pdf_extractor.py` | Dual engine (pdfplumber + fitz); NFKC normalization |
| **NLP Clause Segmentation** | **Implemented** | `clause_segmenter.py` | SpaCy sentencizer with regulatory paragraph heading preservation |
| **Deterministic Rule Extraction** | **Implemented** | `llm_extractor.py` | Regex patterns for AML + RBI regulatory requirements |
| **LLM Rule Extraction Fallback** | **Implemented** | `llm_extractor.py` | Gemini API fallback; structured error tracking on unsupported text |
| **Dataset Ingestion & Standardization**| **Implemented** | `dataset_ingestion_service.py` | CSV validation, type inference, profile extraction |
| **Hybrid Schema Matcher (Tiers 1 & 2)** | **Implemented** | `mapping_engine.py` | Exact (1.0) and Normalized (0.9) matchers (100% precision) |
| **Classical ML Schema Matcher (Tier 3)**| **Implemented** | `predict.py` | Frozen 41-feature Random Forest ($\tau=0.25$) |
| **3-Valued Rule Evaluation Engine** | **Implemented** | `row_evaluator.py` | Distinguishes compliant, violation, and unable_to_assess |
| **Severity Scoring & Enrichment** | **Implemented** | `severity.py`, `enricher.py` | HIGH, MEDIUM, LOW severity calculation |
| **Audit Traceability & Explanations** | **Implemented** | `explainer.py` | Clause-to-row attribution |
| **PDF Compliance Report Builder** | **Implemented** | `report_builder.py` | Full downloadable PDF report with metrics |
| **Multi-Policy Simulation & Analysis** | **Implemented** | `policy_analysis_orchestrator.py`| Comparative impact analysis and policy ranking |
| **RAG Interactive AI Chat Advisor** | **Implemented** | `chat_service.py` | FAISS index, Sentence-Transformers, Groq LLaMA 3.3 / fallback |
| **Database Persistence (Dual Mode)** | **Implemented** | `session.py` | Supabase PostgreSQL in cloud; local SQLite fallback for offline demo |
| **Full Web Dashboard UI** | **Implemented** | Next.js 16 (App Router) | 13/13 static pages compiled; clean production build |
| **Automated Synonyms Dictionary** | *Planned* | Post-v1.0 Roadmap | Curated dictionary to bridge zero-overlap abbreviations |
| **Polarity Hard-Negative Filter** | *Planned* | Post-v1.0 Roadmap | Antonym filter (`sender` vs `receiver`) prior to ML tier |
