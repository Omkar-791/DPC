# Comparative Technical Analysis of Schema-Matching Machine Learning Models
## Data Policy Compliance (DPC) Agent — Logistic Regression vs. Random Forest vs. Linear SVM

**Project:** Data Policy Compliance (DPC) Agent  
**Task:** Supervised Binary Schema Correspondence Classification (`1` = Match, `0` = Non-Match)  
**Benchmark Dataset:** T2D-SM-WH (`data/ml/schema_matching/t2d_sm_wh/`)  
**Precomputed Feature Matrices:** `data/dpc_adaptation/t2d_features_{train,valid,test}.csv`  
**Production Artifact Preserved:** `data/dpc_adaptation/schema_matching_random_forest.joblib`  

---

## 1. Introduction

In the **Data Policy Compliance (DPC) Agent**, regulatory policy clauses (such as RBI microfinance directions, AML transaction limits, HMDA, FinCEN, and FDIC rules) are parsed into executable expressions referencing abstract policy field names (e.g., `prepayment_penalty`, `deposit_lien`). Uploaded enterprise datasets, however, frequently use different column headers (e.g., `penalty_on_prepayment`, `security_deposit_lien`).

When deterministic string matching (exact match and normalized alphanumeric match) fails to align a policy rule field with a dataset column, DPC invokes a **supervised binary Machine Learning schema matcher**. During offline experimentation in `backend/app/ml/schema_matching/train.py` and `model_selection.py`, three classical supervised model families were evaluated across **48 hyperparameter configurations**:

1. **Logistic Regression** (8 hyperparameter configurations across L1/L2 regularization and $C$)
2. **Random Forest** (36 hyperparameter configurations across tree count, max depth, leaf size, and class weighting)
3. **Linear Support Vector Machine (Linear SVM)** (4 hyperparameter configurations across $C$ with Platt sigmoid calibration)

This report presents a verified, code-level comparative analysis of the best representative model from each family, strictly separating validation results (used for model and threshold selection) from unseen held-out test results.

---

## 2. Experimental Setup & Methodological Integrity

### 2.1 Source Code & Artifact Audit
- **Feature Extractor:** `CompositeFeatureExtractor` in `backend/app/ml/schema_matching/feature_engineering.py` (41 deterministic features).
- **Candidate Grid & Selection:** `build_candidate_models(random_state=42)` and `train_and_evaluate_candidates()` in `backend/app/ml/schema_matching/model_selection.py`.
- **Training Orchestrator:** `run_training_pipeline()` in `backend/app/ml/schema_matching/train.py`.
- **Original Logged Output:** `data/dpc_adaptation/schema_matching_model_results.csv` and `data/dpc_adaptation/schema_matching_model_report.md`.
- **Saved Model Artifact:** Only the overall validation winner (`RandomForest(n=200, depth=None, leaf=1, cw=balanced)`) was serialized to `data/dpc_adaptation/schema_matching_random_forest.joblib` (3,767,581 bytes).

### 2.2 Important Experimental Verification & Reproduction Note
In the original run of `train.py`:
- **All 48 candidates** were trained on `t2d_features_train.csv` and evaluated on `t2d_features_valid.csv` (to select the winning model and optimal decision threshold $\tau^*$).
- **Only the single winning model (Random Forest)** was evaluated on `t2d_features_test.csv` and saved to disk; therefore, `schema_matching_model_results.csv` leaves test metrics blank (`NaN`) for Logistic Regression and Linear SVM, and no timing logs were originally recorded.

To achieve a **fair, apples-to-apples held-out test comparison** without altering or overwriting any existing artifact:
1. Random Forest was evaluated directly from the preserved frozen artifact `data/dpc_adaptation/schema_matching_random_forest.joblib` (with wall-clock training time measured separately from an identical deterministic `random_state=42` in-memory fit).
2. The exact winning **Logistic Regression** (`LogisticRegression(penalty=l1, C=0.1)`) and **Linear SVM** (`LinearSVM(C=0.1, calib=sigmoid)`) pipelines from `model_selection.py` (`random_state=42`) were reproduced **in memory only** on `t2d_features_train.csv`.
3. Both reproduced models were verified to match `schema_matching_model_results.csv` on the validation split **with 0 discrepancy** (`val_f1 = 0.6105`, `TP=29, TN=256, FP=7, FN=30` for LR; `val_f1 = 0.5979`, `TP=29, TN=254, FP=9, FN=30` for Linear SVM), and then evaluated on the exact same held-out test split (`t2d_features_test.csv`).

### 2.3 Common Data-Leakage Safeguards Across All Three Models
- All models consume the exact same 41 float64 features in identical column order.
- Feature scaling (`StandardScaler`) for Logistic Regression and Linear SVM is encapsulated inside Scikit-Learn `Pipeline` objects fitted **strictly on `X_train`**.
- `CalibratedClassifierCV(cv=3)` for Linear SVM runs cross-validation **strictly inside `X_train`**.
- Threshold optimization (`find_best_threshold()`, sweeping `0.10` to `0.90` in steps of `0.05`) runs **strictly on `X_valid`**.

---

## 3. Dataset and Feature Description

### 3.1 T2D-SM-WH Benchmark Splits
The dataset is partitioned strictly at the **table-pair level** (zero table overlap across splits):

| Split | Table Pairs | Candidate Column Pairs | Positive Matches (`1`) | Negative Non-Matches (`0`) | Positive Ratio | Feature Matrix Shape |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 71 | 1,055 | 177 | 878 | 16.78% | `(1055, 41)` |
| **Validation** | 18 | 322 | 59 | 263 | 18.32% | `(322, 41)` |
| **Test** | 89 | 1,265 | 209 | 1,056 | 16.52% | `(1265, 41)` |
| **Total** | **178** | **2,642** | **445** | **2,197** | **16.84%** | `float64` (0 NaNs) |

Every candidate pair exhibits severe class imbalance (~83.2% negative pairs vs. ~16.8% true matches), making raw accuracy insufficient and requiring F1-score, Precision, Recall, ROC-AUC, and PR-AUC for rigorous evaluation.

### 3.2 The 41 Engineered Schema-Matching Features
| Feature Group | Count | Exact Features Implemented in `CompositeFeatureExtractor` |
| :--- | :---: | :--- |
| **A. Header / Lexical** | 11 | `exact_equality`, `case_insensitive_equality`, `normalized_string_equality`, `normalized_levenshtein_similarity`, `char_3gram_jaccard`, `token_jaccard`, `token_overlap_coefficient`, `normalized_length_diff`, `length_ratio`, `source_token_count`, `target_token_count` |
| **B. Data-Type Compatibility** | 6 | `same_inferred_type`, `numeric_numeric_compat`, `text_text_compat`, `date_date_compat`, `categorical_compat`, `incompatible_type` |
| **C. Column Profile Stats** | 18 | 9 Source + 9 Target: `missing_ratio`, `non_null_ratio`, `uniqueness_ratio`, `distinct_count`, `is_numeric`, `numeric_min`, `numeric_max`, `numeric_mean`, `numeric_std` |
| **D. Pairwise Profile Diffs** | 6 | `diff_missing_ratio`, `diff_non_null_ratio`, `diff_uniqueness_ratio`, `log_distinct_count_diff`, `numeric_range_overlap`, `numeric_mean_rel_diff` |

---

## 4. Logistic Regression Analysis

### 4.1 How It Works in Schema Matching
Logistic Regression models the log-odds of a candidate column pair being a true schema match as a linear combination of the 41 standardized features:
$$P(y = 1 \mid \mathbf{x}) = \sigma\left(w_0 + \sum_{j=1}^{41} w_j \tilde{x}_j\right), \quad \sigma(z) = \frac{1}{1 + e^{-z}}$$
where $\tilde{x}_j = (x_j - \mu_j)/\sigma_j$ is standardized using training split statistics only.

### 4.2 Verified Hyperparameters (Best Configuration)
From `model_selection.py` and `schema_matching_model_results.csv`:
- **Model Identifier:** `LogisticRegression(penalty=l1, C=0.1)`
- **Preprocessing:** `StandardScaler()` inside `Pipeline([('scaler', ...), ('clf', ...)])`
- **Penalty / Regularization:** `penalty='l1'`, `C=0.1` (strong L1 sparsity)
- **Solver:** `solver='liblinear'`
- **Class Imbalance:** `class_weight='balanced'`
- **Max Iterations & Seed:** `max_iter=3000`, `random_state=42`
- **Validation-Selected Threshold:** $\tau^* = 0.60$

### 4.3 Training & Prediction Mechanics
- **Training:** `StandardScaler` fits $\mu, \sigma$ on `X_train` (`1055 x 41`). `LogisticRegression` minimizes L1-penalized weighted binary cross-entropy loss. Due to L1 sparsity at $C=0.1$, **only 21 of 41 features receive non-zero weights** (20 features are zeroed out). Top positive weights include `char_3gram_jaccard` (`+1.0265`), `token_overlap_coefficient` (`+0.4210`), and `same_inferred_type` (`+0.3424`); top negative weights include `diff_uniqueness_ratio` (`-0.6319`) and `src_uniqueness_ratio` (`-0.5610`).
- **Prediction:** Calls `predict_proba(X)[:, 1]` and predicts `1` (Match) if probability $\ge 0.60$. Note that `class_weight='balanced'` shifts the intercept upward (inflating raw probabilities relative to the true 16.8% prior), which explains why validation F1 optimization pushed the optimal threshold upward to **0.60**.

### 4.4 Validation vs. Test Performance
- **Validation (`N = 322`, $\tau = 0.60$):** Accuracy `0.8851` | Precision `0.8056` | Recall `0.4915` | **F1 `0.6105`** | ROC-AUC `0.8584` (`TN=256, FP=7, FN=30, TP=29`)
- **Held-Out Test (`N = 1,265`, $\tau = 0.60$):** Accuracy `0.8909` | Precision `0.7006` | Recall `0.5933` | **F1 `0.6425`** | ROC-AUC `0.8647` | PR-AUC `0.7037` (`TN=1003, FP=53, FN=85, TP=124`)

### 4.5 Strengths & Limitations
- **Strengths:** Ultra-fast training (`0.0218 s`) and sub-microsecond inference (`0.86 us/pair`), automatic L1 feature selection, directly interpretable signed feature weights, lowest false-positive count on test (`FP=53`, Specificity `94.98%`).
- **Limitations:** Strictly linear additive decision boundary cannot naturally model conditional "AND" rules (e.g., high header similarity *only* implies a match when data types are compatible). Misses **40.7%** of genuine matches on test (`FN=85`, Recall `59.33%`).

---

## 5. Random Forest Analysis

### 5.1 How the Ensemble Works
Random Forest constructs an ensemble of $B = 200$ unpruned CART decision trees trained on randomized bootstrap datasets and random feature subsets. Each tree learns hierarchical non-linear `if-then` rules combining lexical similarity, data-type compatibility, and statistical column distributions.

### 5.2 Verified Hyperparameters (Winning Configuration)
Verified directly from `schema_matching_random_forest.joblib` and `model_selection.py`:
- **Model Identifier:** `RandomForest(n=200, depth=None, leaf=1, cw=balanced)`
- **Number of Trees:** `n_estimators = 200`
- **Bootstrap Sampling:** `bootstrap = True` (each tree trains on a bootstrap draw of 1,055 rows with replacement)
- **Feature Subsampling:** `max_features = 'sqrt'` ($\lfloor\sqrt{41}\rfloor = 6$ candidate features evaluated per split)
- **Splitting Criterion:** `criterion = 'gini'` (weighted Gini impurity reduction)
- **Tree Depth & Leaf Constraints:** `max_depth = None` (grown until leaf purity), `min_samples_leaf = 1`, `min_samples_split = 2`
- **Class Imbalance Handling:** `class_weight = 'balanced'` (positive samples weighted $1055/(2 \times 177) \approx 2.98\times$, negatives $1055/(2 \times 878) \approx 0.60\times$)
- **Scaling:** None required (decision tree thresholds are invariant to monotonic scaling)
- **Parallelism & Seed:** `n_jobs = -1`, `random_state = 42`
- **Validation-Selected Threshold:** $\tau^* = 0.25$

### 5.3 Probability Combination & Thresholding
Because `max_depth=None` and `min_samples_leaf=1`, individual trees grow until leaves are pure (each tree votes `0.0` or `1.0`). Scikit-Learn's `predict_proba()` averages the 200 tree probabilities:
$$P(y = 1 \mid \mathbf{x}) = \frac{1}{200} \sum_{b=1}^{200} p_b(y = 1 \mid \mathbf{x})$$
If $P(y = 1 \mid \mathbf{x}) \ge 0.25$ (meaning at least 50 of 200 trees support a match), the pair is classified as `Match (1)`. Top Gini feature importances include `char_3gram_jaccard` (`0.1018`), `normalized_levenshtein_similarity` (`0.0855`), `token_overlap_coefficient` (`0.0681`), `token_jaccard` (`0.0674`), and `diff_uniqueness_ratio` (`0.0546`).

### 5.4 Validation vs. Test Performance
- **Validation (`N = 322`, $\tau = 0.25$):** Accuracy `0.9037` | Precision `0.7000` | Recall `0.8305` | **F1 `0.7597`** | ROC-AUC `0.9110` (`TN=242, FP=21, FN=10, TP=49`)
- **Held-Out Test (`N = 1,265`, $\tau = 0.25$):** Accuracy `0.9146` | Precision `0.7265` | Recall `0.7751` | **F1 `0.7500`** | ROC-AUC `0.9233` | PR-AUC `0.8008` (`TN=995, FP=61, FN=47, TP=162`)

### 5.5 Strengths & Limitations
- **Strengths:** Captures multi-feature non-linear interactions natively without manual polynomial features; handles mixed feature scales (binary flags alongside unbounded `numeric_std`/`numeric_max`) effortlessly; exhibits almost zero generalization drop from Validation F1 (`0.7597`) to Test F1 (`0.7500`).
- **Limitations:** Slower inference than linear models (`64.4 us/pair` vs. `0.86 us/pair`), larger serialized footprint (`3.77 MB`), and reduced interpretability compared to a single sparse coefficient vector.

---

## 6. Linear SVM Analysis

### 6.1 How Linear SVM Separates Schema Pairs
Linear SVM (`LinearSVC`) learns a maximum-margin hyperplane $\mathbf{w}^\top \tilde{\mathbf{x}} + b = 0$ separating matching (`+1`) from non-matching (`-1`) column pairs in the 41-dimensional standardized feature space by minimizing squared hinge loss with L2 regularization.

### 6.2 Verified Hyperparameters & Calibration (Best Configuration)
Verified directly from `model_selection.py` (`lines 238-265`):
- **Model Identifier:** `LinearSVM(C=0.1, calib=sigmoid)`
- **Kernel:** **Linear** (`LinearSVC` — primal/dual linear formulation; no RBF or polynomial kernel is used)
- **Preprocessing:** `StandardScaler()` fitted strictly on `X_train`
- **Regularization Strength:** `C = 0.1` (default L2 penalty, squared hinge loss)
- **Class Imbalance:** `class_weight = 'balanced'`
- **Probability Calibration:** `CalibratedClassifierCV(..., method='sigmoid', cv=3)` (Platt scaling fitted via 3-fold stratified CV inside `X_train` only)
- **Max Iterations & Seed:** `max_iter = 5000`, `random_state = 42`
- **Validation-Selected Threshold:** $\tau^* = 0.25$

### 6.3 How Predictions Are Generated
Because `LinearSVC` natively outputs signed geometric margins (`decision_function`) rather than probabilities, `CalibratedClassifierCV` fits 3 fold-level `LinearSVC` models and trains a sigmoid logistic calibrator $P(y=1 \mid f) = \frac{1}{1 + \exp(a f + b)}$ on each fold's validation predictions (learned Platt parameters across the 3 folds: `a=[-2.1633, -1.5225, -1.3388]`, `b=[1.3384, 1.5638, 1.4690]`). At inference time, `predict_proba()` averages the calibrated probabilities across all 3 fold estimators and compares against $\tau^* = 0.25$.

### 6.4 Validation vs. Test Performance
- **Validation (`N = 322`, $\tau = 0.25$):** Accuracy `0.8789` | Precision `0.7632` | Recall `0.4915` | **F1 `0.5979`** | ROC-AUC `0.8647` (`TN=254, FP=9, FN=30, TP=29`)
- **Held-Out Test (`N = 1,265`, $\tau = 0.25$):** Accuracy `0.8870` | Precision `0.6684` | Recall `0.6268` | **F1 `0.6469`** | ROC-AUC `0.8710` | PR-AUC `0.7072` (`TN=991, FP=65, FN=78, TP=131`)

### 6.5 Strengths & Limitations
- **Strengths:** Fast training (`0.0680 s`) and inference (`1.46 us/pair`), solid linear margin ranking (`0.8710` Test ROC-AUC, slightly better than Logistic Regression's `0.8647`), and calibrated probabilities well-aligned with the natural ~16.8% base rate.
- **Limitations:** Like Logistic Regression, a single hyperplane cannot express non-linear conjunctive conditions across lexical, type, and profile features. Produces the weakest precision (`66.84%`) and highest false positives (`FP=65`) on Test.

---

## 7. Comparative Performance Table

> **Provenance Note:** All **Validation** metrics match `data/dpc_adaptation/schema_matching_model_results.csv` exactly. **Random Forest Test** metrics come directly from the frozen `schema_matching_random_forest.joblib` artifact (`TN=995, FP=61, FN=47, TP=162`). **Logistic Regression and Linear SVM Test** metrics, plus all **timing** measurements, were obtained from deterministic in-memory reproduction (`random_state=42`) on the identical `t2d_features_test.csv` split (`N=1,265`), since the original `train.py` script only saved/tested the single winning model and did not log execution times.

| Evaluation Metric | Logistic Regression | Random Forest | Linear SVM |
| :--- | :---: | :---: | :---: |
| **Best Configuration** | `penalty=l1, C=0.1` | `n=200, depth=None, leaf=1, cw=balanced` | `C=0.1, calib=sigmoid (cv=3)` |
| **Selected Threshold ($\tau^*$)** | `0.60` | `0.25` | `0.25` |
| **Validation Accuracy** (`N=322`) | 88.51% (`0.8851`) | **90.37% (`0.9037`)** | 87.89% (`0.8789`) |
| **Validation Precision** (`N=322`) | **80.56% (`0.8056`)** | 70.00% (`0.7000`) | 76.32% (`0.7632`) |
| **Validation Recall** (`N=322`) | 49.15% (`0.4915`) | **83.05% (`0.8305`)** | 49.15% (`0.4915`) |
| **Validation F1-score** (`N=322`) | 0.6105 | **0.7597** | 0.5979 |
| **Validation ROC-AUC** (`N=322`) | 0.8584 | **0.9110** | 0.8647 |
| **Test Accuracy** (`N=1,265`) | 89.09% (`0.8909`) | **91.46% (`0.9146`)** | 88.70% (`0.8870`) |
| **Test Precision** (`N=1,265`) | 70.06% (`0.7006`) | **72.65% (`0.7265`)** | 66.84% (`0.6684`) |
| **Test Recall** (`N=1,265`) | 59.33% (`0.5933`) | **77.51% (`0.7751`)** | 62.68% (`0.6268`) |
| **Test F1-score** (`N=1,265`) | 0.6425 | **0.7500** | 0.6469 |
| **Test ROC-AUC** (`N=1,265`) | 0.8647 | **0.9233** | 0.8710 |
| **Test PR-AUC (Avg Precision)** | 0.7037 | **0.8008** | 0.7072 |
| **Test Confusion Matrix `(TN, FP, FN, TP)`** | `(1003, 53, 85, 124)` | `(995, 61, 47, 162)` | `(991, 65, 78, 131)` |
| **Training Time** *(reproduced fit on 1,055 rows)* | **0.0218 s** | 0.5916 s | 0.0680 s |
| **Test Batch Inference Time** *(1,265 pairs)* | **1.09 ms** (`0.86 us/pair`) | 81.49 ms (`64.42 us/pair`) | 1.84 ms (`1.46 us/pair`) |

---

## 8. Confusion Matrix Analysis (Test Split, $N = 1,265$)

In schema matching (`0` = Non-Match, `1` = Match; 209 Actual Matches, 1,056 Actual Non-Matches):
- **True Positive (TP):** Genuine semantic column correspondence correctly identified as a Match (enables automated rule execution on the right column).
- **True Negative (TN):** Unrelated column pair correctly rejected (prevents spurious mapping noise).
- **False Positive (FP):** Unrelated dataset column mistakenly mapped to a policy field — *high risk* in automated compliance if left unchecked, because policy thresholds would be enforced against the wrong business attribute.
- **False Negative (FN):** Genuine column correspondence missed by the matcher — causes the policy rule to remain unmapped (`skipped` in `orchestrator.py`), reducing automated compliance audit coverage and requiring manual mapping intervention.

### 8.1 Side-by-Side Test Confusion Matrix Breakdown
| Model | TN (`0->0`) | FP (`0->1`) | FN (`1->0`) | TP (`1->1`) | Specificity (`TN/(TN+FP)`) | Sensitivity / Recall (`TP/(TP+FN)`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **1,003** | **53** | 85 | 124 | **94.98%** | 59.33% |
| **Random Forest** | 995 | 61 | **47** | **162** | 94.22% | **77.51%** |
| **Linear SVM** | 991 | 65 | 78 | 131 | 93.84% | 62.68% |

### 8.2 Comparative Error Trade-Off
- **Matching Effectiveness (Recall / FN):** Random Forest discovers **162 out of 209** true matches (`77.51%`), recovering **+38 more matches** than Logistic Regression (`124`) and **+31 more matches** than Linear SVM (`131`), while cutting missed correspondences (FN) nearly in half (**47** vs. **85** and **78**).
- **Non-Match Rejection (Specificity / FP):** Logistic Regression produces slightly fewer false positives (`53` vs. `61`), only 8 fewer than Random Forest across 1,056 non-matches (`94.98%` vs. `94.22%` specificity). Linear SVM suffers **both** worse false positives (`65`) and far worse false negatives (`78`).
- **Practical DPC Impact:** Because `rank_candidates()` in `predict.py` selects the **top-scoring column** among dataset candidates rather than accepting every pair blindly, Random Forest's strong probability separation (`ROC-AUC = 0.9233`) keeps false positives well-controlled while preventing the catastrophic silent rule-skipping caused by high False Negatives (`FN=85` in LR).

---

## 9. Performance Visualizations

All charts are generated from verified evaluation predictions on identical test data (`N=1,265`) and saved in `reports/model_comparison/`:

1. **Accuracy, Precision, Recall & F1-Score Comparison:**  
   ![Test Metrics Bar Chart](01_metrics_comparison_bar.png)

2. **ROC-AUC Comparison (Validation vs. Test):**  
   ![ROC-AUC Comparison](02_roc_auc_comparison_bar.png)

3. **Confusion Matrix Heatmaps (Shared Color Scale `0–1,056`):**  
   - Logistic Regression: `03a_confusion_matrix_logistic_regression.png`  
   - Random Forest: `03b_confusion_matrix_random_forest.png`  
   - Linear SVM: `03c_confusion_matrix_linear_svm.png`

   ![Logistic Regression Confusion Matrix](03a_confusion_matrix_logistic_regression.png)  
   ![Random Forest Confusion Matrix](03b_confusion_matrix_random_forest.png)  
   ![Linear SVM Confusion Matrix](03c_confusion_matrix_linear_svm.png)

4. **ROC Curves Across All Thresholds:**  
   ![ROC Curves](04_roc_curves_comparison.png)

5. **Precision-Recall Curves with Operating Threshold Markers:**  
   ![Precision-Recall Curves](05_precision_recall_curves_comparison.png)

---

## 10. Discussion and Interpretation

### 10.1 Why Non-Linear Interactions Separate Random Forest from Linear Models
Schema matching over our **41 features** is inherently **conjunctive and conditional**:
- **Lexical similarity alone can mislead:** Columns like `birth_year` and `death_year` share high `char_3gram_jaccard` and `normalized_levenshtein_similarity`, or `amount` vs. `account_id` share prefix/length traits, yet differ in `numeric_range_overlap` or `uniqueness_ratio`.
- **Single lexical rules vs. tree splits:** A linear model sums $w_1 \cdot \text{char\_3gram} + w_2 \cdot \text{diff\_uniqueness} + \dots$, meaning an extremely high value in one feature can overpower a disqualifying mismatch in `incompatible_type` or `numeric_range_overlap`. Random Forest explicitly partitions along `if char_3gram_jaccard > t1 AND incompatible_type == 0 AND diff_uniqueness_ratio <= t2`, explaining its **+10.31 percentage point Test F1 advantage** over Linear SVM (`0.7500` vs. `0.6469`) and **+10.75 percentage point advantage** over Logistic Regression (`0.6425`).

### 10.2 Why Logistic Regression and Linear SVM Perform Similarly
Both models compute a single 41-dimensional hyperplane over the exact same `StandardScaler` representation:
- **Logistic Regression (`penalty='l1', C=0.1`):** Zeroes out 20 weaker/correlated features (`21` active weights), yielding slightly cleaner precision (`70.06%`) and minimal false positives (`53`), at the cost of lower recall (`59.33%`).
- **Linear SVM (`C=0.1`):** Keeps dense L2 weights across features and maximizes margin, achieving marginally better Test ROC-AUC (`0.8710` vs. `0.8647`) and Test F1 (`0.6469` vs. `0.6425`) than LR, despite scoring slightly lower on the smaller Validation split (`0.5979` vs. `0.6105`).

### 10.3 Effect of Class Imbalance, Decision Thresholds, and Probability Calibration
- **Class Imbalance (~83.2% negative):** All three models use `class_weight='balanced'`, penalizing missed matches ~5x more heavily during training.
- **How Probability Calibration Explains the Different Thresholds ($\tau^* = 0.60$ vs. $0.25$):**
  - `LogisticRegression(class_weight='balanced')` optimizes weighted log-loss directly, which shifts predicted probabilities upward toward `0.50` even when true positive base rate is `16.8%`. Thus, validation F1 tuning raised LR's threshold to **$\tau^* = 0.60$** to curb false positives.
  - Conversely, `CalibratedClassifierCV(method='sigmoid', cv=3)` on `LinearSVC` fits Platt scaling directly against the **unweighted validation fold empirical prior (~16.8%)** inside each CV fold! This re-centers Linear SVM's probabilities to match the true ~16.8% positive frequency, so its optimal F1 cutoff drops to **$\tau^* = 0.25$**.
  - Similarly, Random Forest averages uncalibrated weighted leaf votes across 200 trees; hard/borderline matches with abbreviated headers receive moderate ensemble vote fractions (`0.25–0.45`), making **$\tau^* = 0.25$** optimal on validation (`Val F1 = 0.7597`, `Test F1 = 0.7500`).

---

## 11. Best Model Selection & Production Role in DPC

### 11.1 Winner: Random Forest (`RandomForest(n=200, depth=None, leaf=1, cw=balanced)`)
Based on held-out test metrics across **all** primary selection criteria (not accuracy alone):
- **Highest Test F1-score:** **0.7500** (+0.1031 over Linear SVM, +0.1075 over Logistic Regression)
- **Highest Test Precision:** **72.65%** (beats both LR's 70.06% and SVM's 66.84%)
- **Highest Test Recall:** **77.51%** (captures 38 more true matches than LR and 31 more than SVM)
- **Highest Test ROC-AUC & PR-AUC:** **0.9233** ROC-AUC and **0.8008** PR-AUC (clearly dominates across all precision-recall operating regimes, as seen in `05_precision_recall_curves_comparison.png`)
- **Negligible Latency Overhead:** `64.4 microseconds` per pair (~0.8 milliseconds for a 13-column CSV) is instantaneous relative to PDF parsing and rule evaluation.

### 11.2 Role of ML vs. Rule Engine in the Live DPC Production Pipeline
Logistic Regression, Random Forest, and Linear SVM were **competing experimental candidates** evaluated offline — they do **not** run simultaneously in production. Only the winning **Random Forest** artifact (`schema_matching_random_forest.joblib`) is deployed in `backend/app/schema_mapper/mapping_engine.py`:

1. **Tier 1 — Exact String Match** (`exact_matcher.py`, confidence `1.0`, `match_type='exact'`)
2. **Tier 2 — Normalized Alphanumeric Match** (`normalized_matcher.py`, confidence `0.9`, `match_type='normalized'`)
3. **Tier 3 — Random Forest Schema Matching** (`predict.py`, `CompositeFeatureExtractor` + 200-tree RF, threshold $\tau^* = 0.25$, `match_type='ml'`)
4. **Tier 4 — Optional Legacy Semantic Fallback** (MiniLM cosine similarity, **disabled by default**: `enable_legacy_semantic=False`)

**Crucial Architectural Boundary:** The Random Forest model predicts **schema correspondence only** (mapping an abstract rule field like `prepayment_penalty` to a CSV column like `penalty_on_prepayment`). Once mappings are resolved, a completely separate **deterministic compliance rule engine** (`backend/app/rule_engine/orchestrator.py`) parses the policy expression and evaluates every dataset row to flag violations.

---

## 12. Conclusion

Across the leakage-free T2D-SM-WH schema matching benchmark (`1,055` train / `322` valid / `1,265` held-out test pairs, `41` features), **Random Forest (`n_estimators=200, max_depth=None, min_samples_leaf=1, class_weight='balanced', threshold=0.25`)** is empirically verified as the strongest model on every ranking and classification metric (`Test F1 = 0.7500`, `Precision = 72.65%`, `Recall = 77.51%`, `ROC-AUC = 0.9233`, `PR-AUC = 0.8008`), outperforming both L1 Logistic Regression (`Test F1 = 0.6425`) and calibrated Linear SVM (`Test F1 = 0.6469`) by over **10 percentage points in F1-score**. Its ability to capture non-linear combinations of lexical similarity, type compatibility, and column profile statistics makes it the optimal Tier-3 ML matcher for the Data Policy Compliance Agent.
