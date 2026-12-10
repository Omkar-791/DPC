# Final Production ML Model Audit and Generalization Evaluation

**Document Version:** 1.0.0 (Stage 9 Final Technical Audit)  
**Date:** November 10, 2026  
**Status:** Completed & Audited  
**Subject:** Empirical evaluation of classical supervised ML models and the hybrid schema-matching cascade on the T2D benchmark and an independent, zero-leakage held-out evaluation dataset.

---

## 1. Research Objective & Problem Formulation

In automated compliance monitoring, regulatory policies define rules using abstract field concepts (e.g., `prepayment_penalty`, `deposit_lien`, `delayed_penalty_basis`, `sender_account`), whereas enterprise databases employ heterogeneous column naming conventions (e.g., `Prepayment_Penalty`, `deposit-lien`, `foreclosure_fee`, `late_fee`, `receiver_account`).

The schema-matching problem in DPC is:
$$\text{Given an abstract rule field } r \in \mathcal{R} \text{ and candidate dataset columns } c \in \mathcal{C}, \text{ find } c^* = \arg\max_{c \in \mathcal{C}} P(r \sim c) \text{ such that } P(r \sim c^*) \ge \tau$$

The core research objective of this evaluation is to determine whether supervised classical ML models trained on standardized schema-matching benchmarks generalize to unseen, realistically perturbed, abbreviated, and adversarial column names, rather than merely recognizing identical names or memorizing benchmark tokens.

---

## 2. Production Model Audit

We performed a technical audit of the model artifacts and inference implementation across the entire codebase:

### 2.1 Artifact Location & Integrity
- **Artifact Path:** [`data/dpc_adaptation/schema_matching_random_forest.joblib`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/data/dpc_adaptation/schema_matching_random_forest.joblib)
- **File Size:** 3,767,581 bytes (3.77 MB)
- **Cryptographic Hash (MD5):** `b801c78d71be1f1333e5faf5f85e0c2a`
- **Duplicate Check:** An exhaustive filesystem search confirmed that **exactly one** copy of the `.joblib` model exists in the repository. No secondary or outdated models were found in `backend/app/ml/` or temporary folders.

### 2.2 Model Architecture & Hyperparameters
- **Classifier Family:** Scikit-Learn `RandomForestClassifier` (frozen production artifact)
- **Hyperparameters:**
  ```python
  {
      'n_estimators': 200,
      'max_depth': None,
      'min_samples_leaf': 1,
      'class_weight': 'balanced',
      'criterion': 'gini',
      'max_features': 'sqrt',
      'random_state': 42,
      'bootstrap': True,
      'n_jobs': -1
  }
  ```
- **Validated Decision Threshold:** $\tau = \mathbf{0.25}$ (stored within artifact metadata).

### 2.3 Feature Order & Contract Alignment
- The artifact stores `feature_names` containing 41 feature keys.
- We audited the production runtime feature extraction in [`predict.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/ml/schema_matching/predict.py) and [`feature_engineering.py`](file:///d:/VIT/TY/SEM1/ML_CP/CP/DPC/backend/app/ml/schema_matching/feature_engineering.py).
- **Audit Finding:** The feature extraction vector assembled during inference matches the exact 41-feature sequence used during model training with zero index displacement or column mismatch.

### 2.4 Status of Other Model Families
- **Logistic Regression (L1/L2) and Linear SVM (Calibrated):** These algorithms were developed and evaluated during the model selection benchmark (`model_selection.py`, `train.py`) and held-out generalization testing (`evaluate_models_and_cascade.py`).
- **Production Status:** **Experimental / Benchmarking Only**. They are **not** loaded or invoked in production runtime (`mapping_engine.py` or `predict.py`). The production cascade relies solely on the validated Random Forest classifier for Tier 3 ML fallback.

---

## 3. Dataset Characterization & Provenance

To prevent conflation between training, benchmark, and evaluation data, we explicitly distinguish the three data sources:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ 1. T2D-SM-WH Training Benchmark (Mannheim Web Data Commons / DBpedia)                   │
│    - 178 Table Pairs | 2,642 Correspondence Pairs (Web Tables to DBpedia Properties)   │
│    - Purpose: Supervised model training, validation tuning, and baseline test metrics │
└────────────────────────────────────────┬───────────────────────────────────────────────┘
                                         │ Evaluated on
                                         ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ 2. Independent Held-Out Generalization Dataset (Curated Academic Evaluation Suite)     │
│    - 120 Pairs | 4 Regulated Domains | 6 Perturbation Categories                       │
│    - Purpose: Assessing out-of-distribution generalization to unseen & adversarial cols│
│    - Zero-Leakage Guarantee: Programmatically verified 0 overlap with T2D              │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Benchmark Dataset: T2D-SM-WH
- **Source:** University of Mannheim / Web Data Commons schema-matching corpus.
- **Composition:** Web tables matched against DBpedia ontology target classes.
- **Partitions:**
  - `train`: 71 tables, 1,055 candidate pairs (177 match [16.8%], 878 non-match [83.2%])
  - `valid`: 18 tables, 322 candidate pairs (59 match [18.3%], 263 non-match [81.7%])
  - `test`: 89 tables, 1,265 candidate pairs (209 match [16.5%], 1,056 non-match [83.5%])
- **Benchmark Metrics on T2D Test Split:** Accuracy: **91.46%**, Precision: **72.65%**, Recall: **77.51%**, F1-Score: **0.7500**, ROC-AUC: **0.9233** (Confusion Matrix: TP=162, TN=995, FP=61, FN=47).
- **Benchmark Leakage Finding:** Although table partitions were disjoint, 207 of 960 candidate column name pairs in the test split recurred from the training split due to shared DBpedia property names (`rdf-schema#label`, `country`, `caption`, `birthDate`).

### 3.2 Held-Out Generalization Dataset (120 Pairs)
- **Source:** Manually curated by domain experts based on real-world regulatory compliance frameworks (AML, RBI Microfinance, Payments, Healthcare).
- **Zero-Leakage Verification:** An automated bidirectional cross-check confirmed **0 leaks** against T2D `train`, `valid`, and `test` splits.
- **Composition:**
  1. *Exact Matches (15 pairs, label=1):* Identical syntax and semantics (e.g., `loan_amount` vs `loan_amount`).
  2. *Case & Separator Variations (15 pairs, label=1):* camelCase, PascalCase, uppercase, dot, space, and kebab separators (e.g., `AmountPaid`, `loanId`, `interest.rate`).
  3. *Abbreviations & Synonyms (20 pairs, label=1):* Standard industry abbreviations and domain synonyms (e.g., `amt` $\rightarrow$ `amount`, `foreclosure_fee` $\rightarrow$ `prepayment_penalty`).
  4. *Hard Negatives (30 pairs, label=0):* In-domain, semantically related but distinct columns (e.g., `sender_account` vs `receiver_account`, `prepayment_penalty` vs `delayed_penalty`).
  5. *Domain Ambiguities (20 pairs: 5 label=1, 15 label=0):* Subtle regulatory edge cases and distractors (e.g., `deposit_lien` vs `collateral_lien`).
  6. *Unrelated Negatives (20 pairs, label=0):* Disjoint columns (e.g., `customer_name` vs `transaction_amount`).
- **Class Distribution:** 55 Positives (45.8%), 65 Negatives (54.2%).

---

## 4. Standalone Model Generalization Results

All models were evaluated on the 120 held-out pairs. Baseline models were fit strictly on `t2d_features_train.csv` with zero modifications to the production Random Forest artifact.

### 4.1 Comparative Model Performance

| Model Configuration | Decision Threshold ($\tau$) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | TP | TN | FP | FN |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Random Forest (Production)** | **0.25 (T2D tuned)** | **0.5333** | **0.4947** | **0.8545** | **0.6267** | **0.7750** | **47** | **17** | **48** | **8** |
| **Random Forest (Default)** | **0.50 (Standard)** | **0.6917** | **0.6667** | **0.6545** | **0.6606** | **0.7750** | **36** | **47** | **18** | **19** |
| **Random Forest (Lexical-Only)** | 0.25 | 0.6417 | 0.5833 | 0.7636 | 0.6614 | 0.7628 | 42 | 35 | 30 | 13 |
| **Logistic Regression (L1)** | 0.60 (T2D tuned) | 0.6583 | 0.5854 | 0.8727 | 0.7007 | 0.8022 | 48 | 31 | 34 | 7 |
| **Logistic Regression (L1)** | 0.50 | 0.6583 | 0.5814 | 0.9091 | 0.7092 | 0.8022 | 50 | 29 | 36 | 5 |
| **Logistic Regression (L2)** | 0.50 | 0.6583 | 0.5814 | 0.9091 | 0.7092 | 0.8173 | 50 | 29 | 36 | 5 |
| **Linear SVM (Calibrated)** | 0.25 (T2D tuned) | 0.6917 | 0.6125 | 0.8909 | 0.7259 | 0.8281 | 49 | 34 | 31 | 6 |
| **Linear SVM (Calibrated)** | **0.50 (Standard)** | **0.7167** | **0.6909** | **0.6909** | **0.6909** | **0.8281** | **38** | **48** | **17** | **17** |

### 4.2 Key Evaluation Takeaways:
1. **Discriminative Capability (ROC-AUC 0.7750 to 0.8281):** All three model families demonstrate strong underlying ability to rank true matches above non-matches on completely unseen schemas.
2. **Threshold Shift Dynamics:** In T2D, the 83% negative class imbalance justified setting $\tau = 0.25$ to maximize F1. On the balanced held-out set, $\tau = 0.25$ produces 48 false positives, depressing precision to 49.5%. Raising $\tau$ to 0.50 reduces false positives by 62.5% and increases accuracy to 69.2% (RF) and 71.7% (Linear SVM).

---

## 5. Production Hybrid Cascade Evaluation & Exploratory Threshold Sensitivity Analysis

We audited the production cascade:
$$\text{Tier 1: Exact Match (1.0)} \longrightarrow \text{Tier 2: Normalized Match (0.9)} \longrightarrow \text{Tier 3: Classical ML RF (}\tau\text{)} \longrightarrow \text{Tier 5: Abstain (0.0)}$$

### 5.1 Baseline Cascade Performance at Production Threshold ($\tau = 0.25$)
- **Overall Cascade Accuracy:** **58.33%** (70 / 120 correct decisions)
- **Precision:** **53.25%** | **Recall:** **74.55%** | **F1-Score:** **0.6212**
- **Confusion Matrix:** TP = 41, TN = 29, FP = 36, FN = 14
- **Tier 1 (Exact):** 19 resolved $\rightarrow$ **19 correct (100.0%)**
- **Tier 2 (Normalized):** 11 resolved $\rightarrow$ **11 correct (100.0%)**
- **Tier 3 (ML Fallback, $\tau=0.25$):** 47 resolved $\rightarrow$ **11 correct, 36 false positives (23.4%)**
- **Tier 5 (Abstain):** 43 resolved $\rightarrow$ **29 correct rejections, 14 missed matches (67.4%)**

### 5.2 Exploratory Threshold Sensitivity Analysis of the Hybrid Cascade

> [!IMPORTANT]
> The following sensitivity analysis is an **exploratory evaluation** conducted on the held-out research dataset to quantify cascade behavior across thresholds. It is **not** an independently validated production modification. The production threshold remains strictly preserved at $\tau = 0.25$.

To investigate the impact of ML threshold tuning on the full cascade, we evaluated the entire hybrid architecture across thresholds $\tau \in \{0.25, 0.35, 0.45, 0.50\}$:

| Cascade Setting | Accuracy | Precision | Recall | F1-Score | TP | TN | FP | FN | ML Tier (Total / Correct) | Abstentions (Total / Correct) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **$\tau = 0.25$ (Production)** | **0.5833** | **0.5325** | **0.7455** | **0.6212** | 41 | 29 | 36 | 14 | 47 resolved / 11 correct (23.4%) | 43 abstained / 29 correct (67.4%) |
| **$\tau = 0.35$ (Exploratory)** | 0.6250 | 0.5758 | 0.6909 | 0.6281 | 38 | 37 | 28 | 17 | 36 resolved / 8 correct (22.2%) | 54 abstained / 37 correct (68.5%) |
| **$\tau = 0.45$ (Exploratory)** | 0.7417 | 0.7727 | 0.6182 | 0.6869 | 34 | 55 | 10 | 21 | 14 resolved / 4 correct (28.6%) | 76 abstained / 55 correct (72.4%) |
| **$\tau = 0.50$ (Exploratory)** | **0.8000** | **0.9429** | **0.6000** | **0.7333** | 33 | 63 | 2 | 22 | 5 resolved / 3 correct (60.0%) | 85 abstained / 63 correct (74.1%) |

#### Analysis of Cascade Sensitivity:
- **Precision vs. Recall Trade-Off:** As threshold $\tau$ increases from $0.25$ to $0.50$, the cascade shifts from a *high-recall, permissive* matching posture to a *high-precision, cautious* matching posture.
- **Drastic Reduction in False Matches:** At $\tau=0.50$, False Positives in the cascade drop from **36 down to 2** (a **94.4% reduction** in spurious matches), increasing cascade precision to **94.29%** and overall accuracy to **80.00%**.
- **Increased Abstentions on Synonyms:** Concurrently, False Negatives increase from 14 to 22 because the ML tier abstains on low-confidence abbreviations. However, in regulatory compliance, abstaining (which alerts human auditors) is vastly safer than binding a rule to an incorrect database column.

---

## 6. Failure Modes & Scientific Error Analysis

### 6.1 Sub-Token Collisions in Hard Negatives (36 False Positives at $\tau=0.25$)
- **Root Cause:** When pairs share an in-domain noun (e.g. `account` in `sender_account` vs `receiver_account`, `penalty` in `prepayment_penalty` vs `delayed_penalty`, `amount` in `loan_amount` vs `disbursed_amount`), character 3-gram and token overlap metrics rise to $0.40 - 0.60$.
- Because both columns share identical inferred types (`numeric` or `string/id`), the Random Forest probability reaches $0.34 - 0.51$, causing spurious matches under the permissive $\tau=0.25$ threshold.

### 6.2 Vocabulary Limits in Abbreviations & Synonyms (14 False Negatives)
- **Root Cause:** Industry abbreviations (`amt`, `acct_num`, `dob`, `apr`) and domain synonyms (`foreclosure_fee`, `late_fee`) share zero character 3-grams with their policy counterparts (`amount`, `account_number`, `date_of_birth`, `interest_rate`, `prepayment_penalty`, `delayed_penalty`).
- Without lexical overlap, the ML model outputs probabilities near $0.00$, and the cascade safely abstains.

---

## 7. Conclusions & Academic Recommendations

1. **Deterministic Stages are Optimal:** Tiers 1 and 2 achieve 100.0% precision on casing, whitespace, and delimiter variations without ML latency or hallucination.
2. **Classical ML Value & Boundaries:** The 41-feature classical ML model successfully rejects 100% of unrelated negatives and achieves high ROC-AUC ($0.77 - 0.83$), but requires domain-specific threshold tuning or lexical conflict filters to handle adversarial in-domain hard negatives.
3. **Recommended Future Enhancements:**
   - Pre-ML In-Domain Conflict Filter: Automatically reject known antonyms (`sender` $\ne$ `receiver`, `prepayment` $\ne$ `delayed`).
   - Domain Synonym Dictionary: Map common banking abbreviations (`amt` $\rightarrow$ `amount`, `foreclosure_fee` $\rightarrow$ `prepayment_penalty`) deterministically before Tier 2.
   - Threshold Recalibration: Re-evaluating the production threshold to $\tau \ge 0.45$ in future iterations to achieve $>90\%$ precision.
