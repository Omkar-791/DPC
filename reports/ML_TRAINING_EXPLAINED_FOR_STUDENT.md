# Machine Learning Training Explained: A Student's Guide for Viva & Presentation
## How the Data Policy Compliance (DPC) Agent Learns to Match Schemas

**Target Audience:** ML Course Viva / Presentation Preparation  
**Tone:** Intuitive, clear, mathematically grounded, and beginner-friendly  

---

## 1. What Problem Does Our Machine Learning Model Solve?

Imagine you are building a compliance checking system for banks. 

A regulatory policy issued by the Reserve Bank of India (RBI) or CFPB says:
> *"There shall be no pre-payment penalty on microfinance loans."*

Our system automatically extracts a rule:
```python
prepayment_penalty == 0
```

Now, the bank uploads its transaction spreadsheet. In that spreadsheet, the column is named:
`penalty_on_prepayment` or `Prepayment Charges`

A standard computer program doing `if "prepayment_penalty" == column_name` will say:
> *"Column not found! Cannot evaluate compliance."*

### Why Deterministic Code Fails
- Casing and punctuation can be handled by basic rules (e.g., `amount_paid` vs `AmountPaid`).
- But human beings name columns in hundreds of ways:
  - `prepayment_penalty` vs `penalty_on_prepayment` (reordered words)
  - `computingPlatform` vs `Platform` (word subset)
  - `txn_amt` vs `transaction_amount` (abbreviations)
  - `Birth Date` vs `Date of Birth` (reordered words with prepositions)

### Our Solution: Supervised Machine Learning
Instead of writing thousands of brittle `if/else` statements, we train a **Machine Learning model** to look at any two column names and tell us:
> *"What is the probability (from 0% to 100%) that these two columns refer to the exact same concept?"*

- **Class 0 (Non-Match):** The columns mean different things (e.g., `loan_amount` vs `borrower_age`).
- **Class 1 (Match):** The columns mean the same thing (e.g., `prepayment_penalty` vs `penalty_on_prepayment`).

---

## 2. Where Did We Get the Training Data? (T2D-SM-WH Benchmark)

Computers cannot learn without examples. We used an established academic benchmark called **T2D-SM-WH** (*T2D Schema Matching Web-to-DBpedia*):

1. **What is it?** A collection of 178 real table pairs containing **2,642 labeled column pairs**.
2. **Left side (`webtables`):** Real, noisy HTML tables scraped from websites across the internet.
3. **Right side (`dbpedia_tables`):** Clean, standard reference tables from DBpedia (Wikipedia's structured database).
4. **The Ground Truth Labels:**
   - If human annotators confirmed that column A and column B represent the same attribute, `label = 1`.
   - If they represent different attributes, `label = 0`.

### Real Example from Our Training File:
```csv
table_name,column_name_left,column_name_right,label
57938705,Platform,computingPlatform,1
57938705,Year,computingPlatform,0
57938705,Genre,computingPlatform,0
```
- Row 1: `Platform` and `computingPlatform` $\rightarrow$ Match (`1`)
- Row 2: `Year` and `computingPlatform` $\rightarrow$ Not a match (`0`)

### The 83% Class Imbalance
In schema matching, true matches are rare. If a table has 5 columns and another has 5 columns, there are $5 \times 5 = 25$ possible pairings, but at most 5 can be true matches!
In our dataset:
- **Positive matches (`1`):** 445 pairs (**16.8%**)
- **Negative pairs (`0`):** 2,197 pairs (**83.2%**)

We handled this severe imbalance using `class_weight='balanced'` in our Random Forest algorithm.

---

## 3. How Do We Turn Two Column Names into Numbers? (The 41 Features)

Machine Learning models cannot read English words directly; they only understand numbers.
We built a feature extractor (`CompositeFeatureExtractor`) that computes **41 numerical clues** for every candidate column pair:

### Group A: Lexical / Spelling Features (11 features)
These examine how similar the column names look and sound:
- **Exact match:** Are they 100% identical? (1.0 or 0.0)
- **Case-insensitive match:** Are they identical ignoring uppercase/lowercase? (1.0 or 0.0)
- **Normalized match:** Strip spaces and punctuation (`amount_paid` $\rightarrow$ `amountpaid`). Are they identical?
- **Levenshtein similarity:** How many letter edits (insertions, deletions) are needed to change one name into the other?
- **Character 3-grams Jaccard:** Break names into 3-letter chunks (`^am`, `amo`, `mou`, `oun`, `unt`, `nt$`). How many chunks do they share?
- **Word Token Jaccard:** Break names into words. For `Birth Date` and `Date of Birth`, shared words are `{"birth", "date"}`, so token similarity is high ($\approx 0.67$).
- **Token Overlap Coefficient:** Is one name a subset of the other? For `Platform` vs `computingPlatform`, overlap is 1.0!

### Group B: Data-Type Compatibility (6 features)
These check whether the cell values have compatible types:
- Does one column have numbers while the other has dates? (Incompatible!)
- Are both columns dates? (`date_date_compat = 1.0`)
- Are both columns numeric? (`numeric_numeric_compat = 1.0`)

### Group C: Column Statistics (18 features: 9 for Source + 9 for Target)
These inspect the statistical distribution of values:
- Missing value percentage (is the column mostly empty?)
- Uniqueness ratio (are all values unique IDs, or are there few categories?)
- Minimum, maximum, average (mean), and standard deviation of numbers.

### Group D: Pairwise Differences (6 features)
These compare the distributions directly:
- Difference in missing percentages.
- Difference in number of unique values.
- Do their numerical ranges overlap? (e.g., if one column has values 0 to 100 and the other has 1,000,000 to 5,000,000, they are unlikely to match!).

---

## 4. The Training Matrix: What are X and y?

When your professor asks: *"What exactly did you pass into `model.fit()`?"*

Here is the exact answer:

1. **`X_train` (The Features):**
   - A 2D table of shape **$(1055, 41)$**.
   - **Rows (1,055):** Each row represents one candidate column pair from the training tables.
   - **Columns (41):** The 41 numerical features computed for that pair.
   - **Data type:** All numbers are 64-bit floats (`float64`).
2. **`y_train` (The Target Labels):**
   - A 1D array of length **$1055$**.
   - Contains integers: `1` if the pair is a true match (177 rows), `0` if not (878 rows).

When we execute:
```python
model.fit(X_train, y_train)
```
The model searches through all 41 features across all 1,055 rows to learn patterns that distinguish true matches (`1`) from false pairings (`0`).

---

## 5. Why Did Random Forest Win Against Logistic Regression and SVM?

We tested three distinct algorithms:
1. **Logistic Regression (Linear baseline):** Draws a single straight decision boundary. Achieved **0.6105 Validation F1**.
2. **Linear SVM (Support Vector Machine):** Maximizes the margin between classes. Achieved **0.5979 Validation F1**.
3. **Random Forest (Decision Tree Ensemble):** Builds 200 independent decision trees. Achieved **0.7597 Validation F1** (+14.92% higher!).

### Why Trees Work Better for Schema Matching
Schema matching is based on **conjunctive rules** (combinations of conditions):
- *"If token overlap is high AND data types are compatible $\rightarrow$ Match"*
- *"If token overlap is high BUT one is text and the other is a date $\rightarrow$ Non-match"*

Linear models struggle with these "AND" conditions unless you manually create polynomial features. A Random Forest naturally learns non-linear splits across multiple features.

---

## 6. Why Did We Use a Threshold of 0.25 Instead of 0.50?

By default, classification models predict class 1 if probability $\ge 0.50$.

However, because positive matches are rare in schema matching (only ~17% of candidate pairs), standard models output cautious probabilities (often hovering between $0.25$ and $0.45$ for valid matches with minor word differences).

During validation on 322 held-out pairs, we swept thresholds from $0.05$ to $0.95$:
- At **$\tau = 0.50$**, the model was too conservative, missing many valid correspondences (Recall dropped to ~50%).
- At **$\tau = 0.25$**, the model achieved the optimal balance: **Recall rose to 83.05%** and **Validation F1 peaked at 0.7597**.
- Therefore, **$\tau^* = 0.25$** was frozen as our production decision threshold.

---

## 7. What Do the Final Test Results Mean?

On our unseen held-out test split of **1,265 column pairs**, the frozen model achieved:
- **Accuracy: 91.46%** (1,157 out of 1,265 pairs correctly classified)
- **Precision: 72.65%** (when the model predicts a match, it is correct 72.7% of the time)
- **Recall: 77.51%** (it captures 77.5% of all real matches in the dataset)
- **F1-Score: 75.00%** (harmonic mean of precision and recall)
- **ROC-AUC: 92.33%** (excellent ranking ability across all candidate pairs)

### The Test Confusion Matrix Explained:
```
                Predicted: 0 (No)    Predicted: 1 (Yes)
Actual: 0 (No)      TN = 995              FP = 61
Actual: 1 (Yes)     FN = 47               TP = 162
```
- **TN = 995:** 995 non-matching pairs were correctly identified and rejected.
- **FP = 61:** 61 non-matching pairs were mistakenly flagged as matches (false alarms).
- **FN = 47:** 47 real matches were missed because the names were too abbreviated or unfamiliar.
- **TP = 162:** 162 real matches were correctly identified!

---

## 8. Critical Insight: How Does It Work in the Actual DPC Application?

This is a subtle, advanced concept that professors love to ask about:

### Training vs. Production Asymmetry
- **During Training:** Both the web table and the DBpedia table had real column values, so both columns had full statistical profiles.
- **In the Live Application:**
  - The dataset has real rows (e.g., 1,000 transactions).
  - But the policy rule field (`deposit_lien` or `prepayment_penalty`) came from a **PDF text document**, not a table! It has no cell values!
  
### How Our Code Handles This Gracefully
In `backend/app/ml/schema_matching/predict.py`:
- When a policy field has no values, our feature extractor assigns neutral default values (`compute_column_profile([], 0)`):
  - Missing ratio = 1.0
  - Numeric moments = 0.0
- The model then relies primarily on the **11 lexical/spelling features** (token overlap, edit distance, character 3-grams) combined with the dataset column's profile.
- This transparent architectural design ensures the application runs smoothly without crashing on missing data.
