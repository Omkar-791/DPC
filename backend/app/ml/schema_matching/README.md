# T2D-SM-WH Schema Matching Dataset & ML Production Pipeline

This module provides dataset loading, validation, exploratory data analysis (EDA), 41-feature engineering, model selection, and production inference for schema-matching within the Data Policy Compliance Agent (DPC) project.

---

## 1. Production Matching Architecture

The schema mapper resolves abstract rule fields against concrete dataset columns using a hybrid matching architecture:

```text
User / Pipeline Query
        │
        ▼
[Stage 1: Deterministic Exact Match] ───────────► Match Found? (Confidence = 1.0, type = 'exact')
        │ No
        ▼
[Stage 2: Deterministic Normalized Match] ──────► Match Found? (Confidence = 0.9, type = 'normalized')
        │ No
        ▼
[Stage 3: Supervised Classical ML Fallback] ────► Match Found? (Probability >= 0.25, type = 'ml')
        │ No
        ▼
[Stage 4: Optional Legacy Semantic Fallback] ───► Match Found? (Score >= 0.50, type = 'semantic', disabled by default)
        │ No
        ▼
[Default Outcome: No Match] ────────────────────► mapped_column = None, Confidence = 0.0, type = 'none'
```

- **Stage 1 - Exact Match (Deterministic):** Identical casing and whitespace match ($s == t$, confidence 1.0).
- **Stage 2 - Normalized Match (Deterministic):** Matches alphanumeric content ignoring case, underscores, hyphens, and whitespace ($norm(s) == norm(t)$, confidence 0.9).
- **Stage 3 - Primary ML Fallback (Supervised Classical ML):** Evaluates candidate pairs through the trained Random Forest classifier using 41 lexical, data-type, and profile features. If predicted correspondence probability $\ge 0.25$, the mapping is accepted as `match_type='ml'`.
- **Stage 4 - Optional Legacy Fallback (Semantic Similarity):** The legacy Sentence-Transformers `all-MiniLM-L6-v2` semantic matcher is preserved as an optional fallback (`enable_legacy_semantic=True`) or ablation baseline, disabled by default in favor of the classical ML model.
- **Default Outcome (No Match):** If no stage produces a confident match above threshold, returns `mapped_column=None`, `confidence=0.0`, and `match_type='none'`.
- **Scope Note:** The ML model performs **schema correspondence exclusively** (mapping column names/attributes). It does **not** evaluate compliance rules or perform policy enforcement.

---

## 2. Model Performance & Benchmark Summary

Trained and evaluated on the official **T2D-SM-WH** schema-matching benchmark (2,642 total pairs across 178 table pairs):

- **Model:** Random Forest (`n_estimators=200`, `max_depth=None`, `min_samples_leaf=1`, `class_weight='balanced'`, `random_state=42`)
- **Features:** 41 deterministic, leakage-free features (Lexical, Type Compatibility, Profiles, Pairwise Differences)
- **Validation Threshold:** $\tau^* = \mathbf{0.25}$ (selected strictly on validation split to optimize F1)
- **Validation F1:** **0.7597** (Precision: 0.7000, Recall: 0.8305, ROC-AUC: 0.9110)
- **Final Test F1 (Frozen Model):** **0.7500** (Precision: 0.7265, Recall: 0.7751, ROC-AUC: **0.9233**)
- **Test Confusion Matrix (1,265 pairs):** True Negatives: 995 | False Positives: 61 | False Negatives: 47 | True Positives: 162

---

## 3. Dataset Paths & Artifacts

- **Benchmark Root:** `data/ml/schema_matching/t2d_sm_wh/`
  - `train/` (71 table pairs, 1,055 correspondence pairs)
  - `valid/` (18 table pairs, 322 correspondence pairs)
  - `test/` (89 table pairs, 1,265 correspondence pairs)
- **Feature Matrices:**
  - `data/dpc_adaptation/t2d_features_train.csv` (1,055 rows $\times$ 41 features)
  - `data/dpc_adaptation/t2d_features_valid.csv` (322 rows $\times$ 41 features)
  - `data/dpc_adaptation/t2d_features_test.csv` (1,265 rows $\times$ 41 features)
- **Saved Model Artifact:**
  - `data/dpc_adaptation/schema_matching_random_forest.joblib` (Contains trained model, 41-feature order, threshold=0.25, and version metadata)
- **Experiment Reports:**
  - `data/dpc_adaptation/schema_matching_model_results.csv` (48 candidate model evaluations)
  - `data/dpc_adaptation/schema_matching_model_report.md` (Detailed scientific benchmark report)

---

## 4. Feature Groups (41 Features)

1. **Header / Lexical Features (11 features):** Exact equality, case-insensitive equality, normalized-string equality, normalized Levenshtein similarity, character 3-gram Jaccard, token Jaccard, token overlap coefficient, normalized length difference, length ratio, source token count, target token count.
2. **Data-Type Inference Features (6 features):** Inferred types (`numeric`, `date/datetime`, `boolean`, `categorical-like`, `string/text`, `unknown`), type match indicator, numeric compatibility, text compatibility, date compatibility, categorical compatibility, and incompatible-type indicator.
3. **Column Profile Features (18 features):** Missing ratio, non-null ratio, uniqueness ratio, distinct count, numeric indicator, min, max, mean, standard deviation (for both source and target columns). Non-numeric columns use consistent sentinel 0.0 with `is_numeric=0.0`.
4. **Pairwise Compatibility Features (6 features):** Absolute difference in missing ratios, non-null ratios, uniqueness ratios, log distinct-count difference, numeric range overlap ratio, and numeric mean relative difference.

---

## 5. Production Python API Usage

### Batch Schema Mapping (`mapping_engine.py`)
```python
from app.schema_mapper.mapping_engine import map_fields

columns = ["txn_id", "Amount", "computingPlatform", "status"]
rule_fields = ["Amount", "txnid", "Platform", "weather"]

# Executes hybrid mapping
results = map_fields(dataset_columns=columns, rule_fields=rule_fields)

for r in results:
    print(f"Rule: {r['rule_field']:<12} -> Mapped: {str(r['mapped_column']):<18} | Conf: {r['confidence']:.2f} | Type: {r['match_type']}")
```
**Output:**
```text
Rule: Amount       -> Mapped: Amount             | Conf: 1.00 | Type: exact
Rule: txnid        -> Mapped: txn_id             | Conf: 0.90 | Type: normalized
Rule: Platform     -> Mapped: computingPlatform   | Conf: 0.75 | Type: ml
Rule: weather      -> Mapped: None               | Conf: 0.00 | Type: none
```

### Direct ML Inference (`predict.py`)
```python
from app.ml.schema_matching.predict import predict_schema_match

pred = predict_schema_match(
    source_column="Platform",
    target_column="computingPlatform",
    threshold=0.25
)
print(pred)
# {'source_column': 'Platform', 'target_column': 'computingPlatform', 'is_match': True, 'confidence': 0.75, 'threshold': 0.25, 'model_name': 'RandomForest', 'match_type': 'ml'}
```

---

## 6. CLI Usage

### Run Production Smoke Test
```bash
python backend/app/ml/schema_matching/smoke_test.py
```

### Run Model Training & Evaluation Suite
```bash
python backend/app/ml/schema_matching/train.py
```

### Run Feature Analysis & Serialization
```bash
python backend/app/ml/schema_matching/feature_analysis.py --save-csv
```

### Run Benchmark Exploratory Data Analysis
```bash
python backend/app/ml/schema_matching/eda.py
```

### Run All Unit & Integration Tests (35 tests)
```bash
python -m unittest discover -s backend/tests -p "test_*.py"
```
