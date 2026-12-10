# Data Policy Compliance (DPC) Agent — Final Project Results Summary

**Academic Course:** Machine Learning Course Project (TY B.Tech AI & DS)  
**Project Title:** Data Policy Compliance (DPC) Agent: Automated Regulatory Policy Extraction, Schema Matching, and Deterministic Compliance Evaluation  
**Date:** November 11, 2026  
**Auditor / System:** Antigravity (Advanced Agentic Coding Assistant)  
**Status:** VALIDATED, CONSOLIDATED & FROZEN FOR PRESENTATION  
**Test Suite Status:** 161 / 161 Backend Tests Passing (100% Green, 0 Regressions)  
**Production Model Invariant:** `schema_matching_random_forest.joblib` (SHA-256: `8efd5c21ae17353ff7245615be9bf76f977f3bde0448cf19db09505ce54c7598`)

---

## 1. Executive Summary

The **Data Policy Compliance (DPC) Agent** is an end-to-end artificial intelligence and formal methods platform that translates unstructured financial regulatory policies into executable compliance verification pipelines over institutional databases.

To rigorously demonstrate the generality, robustness, and academic defensibility of the system, the project evaluates **four diverse regulatory jurisdictions, policy frameworks, and data modalities**:
1. **RBI Microfinance Lending:** Consumer protection rules limiting fees, banning collateral liens, and restricting prepayment penalties on microfinance credit.
2. **CFPB HMDA Regulation C:** Federal mortgage disclosure rules validating filing and disposition consistency across home loan applications.
3. **FinCEN BSA / AML Screening:** Bank Secrecy Act currency transaction screening identifying individual physical cash movements exceeding $10,000.
4. **FDIC Capital Adequacy (12 CFR Part 324):** Balance-sheet solvency screening distinguishing between Standard Basel III risk-weighted minimums and the Community Bank Leverage Ratio (CBLR) framework.

The system combines a **Supervised Random Forest schema matching engine** (200 trees, 41 multimodal features, trained on the T2D-SM-WH benchmark) with a **deterministic mathematical row evaluation engine**, backed by structured **unsupported clause diagnostics**, **supervisory agency isolation**, and **strict reporting denominator integrity**.

---

## 2. Consolidated Results Matrix (Presentation Ready)

The following table summarizes the quantitative results across all four experiments with exact denominators, explicit metrics, and legally precise interpretations.

### Table 1: Consolidated Multi-Regulatory Compliance Results

| Experiment & Jurisdiction | Regulatory Mandate & Citations | Evaluated Dataset & Provenance | Evaluated Sample Size | Executable Rules Evaluated | Primary Result & Distribution | Legal & Operational Interpretation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. RBI Microfinance**<br>*(Reserve Bank of India)* | RBI Master Direction 2022 (Para 3.3, Para 6.6)<br>Fee caps, lien prohibition, penalty limits | Synthetic loan portfolio with edge-case controls (`rbi_microfinance_loans.csv`) | 1,000 loans | **3 Rules:**<br>• `deposit_lien == False`<br>• `prepayment_penalty == 0`<br>• `delayed_penalty` overdue check | **Compliant:** 650 (65.0%)<br>**Violations:** 320 records (430 instances)<br>**Unable to Assess:** 30 (3.0%)<br>**Concordance:** 100% with oracle | Evaluates loan-level contractual terms against statutory consumer protection caps on synthetic benchmark. |
| **2. CFPB HMDA**<br>*(Consumer Financial Protection Bureau)* | 12 CFR Part 1003 (Regulation C); FFIEC FIG Edits `V613`, `V613-4` | Official 2023 Vermont Public LAR (`hmda_2023_vt_lar.csv` & `hmda_compliance_eval_1000.csv`) | 1,000 eval sample<br>*(18,900 authentic full)* | **2 Rules:**<br>• Action taken vs denial reason code consistency<br>• Preapproval disposition consistency | **Eval Sample:**<br>• 990 Compliant (99.0%)<br>• 10 Inconsistent (1.0%)<br>**Authentic Full (18.9k):**<br>• 0 Inconsistencies (100% pass) | Verifies statutory reporting consistency across filing fields. Does **not** verify applicant financial truthfulness due to privacy masking. |
| **3. FinCEN BSA / AML**<br>*(Financial Crimes Enforcement Network)* | 31 CFR § 1010.311<br>Currency Transaction Report (CTR) physical cash threshold | IBM HI-Small AML Transaction Dataset (`aml_transactions_1000.csv`) | 1,000 transactions | **1 Rule:**<br>• `payment_format == 'Cash' -> amount <= 10000` | **Potential CTR Candidates:** 33 (3.3%)<br>**Sub-Threshold Cash:** 44 (4.4%)<br>**Non-Cash Out of Scope:** 923 (92.3%)<br>**Screening Pass Rate:** 96.7% | Identifies individual physical cash screening candidates requiring review. Does **not** certify institutional BSA compliance across unassessed areas (SAR, Travel Rule). |
| **4. FDIC Capital Adequacy**<br>*(Federal Deposit Insurance Corp)* | 12 CFR Part 324 (Subpart B)<br>Basel III (§ 324.10) vs CBLR (§ 324.12) | FDIC BankFind Suite API (Q3 2024 certified Call Report filings, `fdic_capital_eval_1000.csv`) | 1,000 banks<br>*(906 FDIC, 94 OCC/Fed)* | **5 Rules:**<br>• 4 Basel III ratio checks (CET1, Tier 1, Total, Lev)<br>• 1 CBLR Tier 1 leverage check ($\ge 9.0\%$) | **FDIC Supervised (906):**<br>• Fully Compliant: 895 (99.44% of assessable)<br>• Confirmed Violations: 0 (0.0%)<br>• Potential Shortfall Candidates: 5 (0.5%)<br>• Framework Unestablished: 6 (0.6%)<br>**Out of Scope:** 94 OCC/Fed (9.4%) | Evaluates reported capital ratios against statutory standards. 5 sub-9% CBLR banks are potential shortfall candidates requiring prior-quarter review under § 324.12(c). |

---

## 3. Key Technical Contributions and Architecture

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        DATA POLICY COMPLIANCE (DPC) ARCHITECTURE                       │
└────────────────────────────────────────────────────────────────────────────────────────┘
  Unstructured PDF / Text Policy                            Relational Database / CSV
                 │                                                      │
                 ▼                                                      ▼
  ┌──────────────────────────────┐                       ┌──────────────────────────────┐
  │   Regulatory Rule Adapter    │                       │  Column Standardization &    │
  │   - Regex / LLM Extraction   │                       │  Profile Extraction          │
  │   - Condition Standardization│                       │  (Data types, distributions) │
  └──────────────┬───────────────┘                       └──────────────┬───────────────┘
                 │ Extracted Rules                                      │ DB Columns
                 │ & Target Fields                                      │
                 └───────────────────────┬──────────────────────────────┘
                                         ▼
                 ┌──────────────────────────────────────────────┐
                 │    Supervised ML Schema Matching Cascade     │
                 │    - Tier 1: Exact String Matching           │
                 │    - Tier 2: Normalized / Fuzzy Matching     │
                 │    - Tier 3: Supervised Random Forest        │
                 │              (200 Trees, 41 Features,        │
                 │               T2D Benchmark, tau = 0.25)     │
                 │    - Tier 4: Legacy Semantic Fallback        │
                 │    - Tier 5: Safe Deterministic Abstention   │
                 └───────────────────────┬──────────────────────┘
                                         │ Mapped Field Schema
                                         ▼
                 ┌──────────────────────────────────────────────┐
                 │       Deterministic Row-Level Evaluator      │
                 │       - Formal Relational Algebra            │
                 │       - 3-Valued Logic (Pass, Fail, Unknown) │
                 │       - Framework Branching (Basel vs CBLR)  │
                 │       - Supervisory Jurisdiction Gateways    │
                 └───────────────────────┬──────────────────────┘
                                         │ Raw Compliance Booleans
                                         ▼
                 ┌──────────────────────────────────────────────┐
                 │     Explainability & Diagnostic Engine       │
                 │     - Regulatory Clause Attribution          │
                 │     - Unsupported Clause Diagnostics         │
                 │     - Natural Language Justifications        │
                 │     - Audit Trail PDF & JSON Generation      │
                 └──────────────────────────────────────────────┘
```

### 3.1 Five Key Architectural Innovations
1. **The Separation Principle:** Confines probabilistic Machine Learning strictly to schema alignment where vocabulary ambiguity exists, while executing compliance rules via deterministic relational logic where statutory liability exists.
2. **Framework-Aware Statutory Branching:** Automatically branches evaluation pathways based on institutional elections (e.g., evaluating CBLR community banks on Tier 1 leverage while enforcing statutory risk-based exemption under 12 CFR § 324.12(b)).
3. **Supervisory Agency Boundary Enforcement:** Isolates legal enforcement strictly to entities under the regulator's statutory jurisdiction (e.g., evaluating FDIC-supervised state nonmember banks while routing OCC and Federal Reserve banks to `out_of_supervisory_scope`).
4. **Transparent Unsupported Clause Diagnostics:** Replaces silent clause discarding with structured diagnostics detailing why a clause cannot be automated from tabular records (e.g., subjective standards, external multi-bureau aggregation).
5. **Safe ML Abstention:** Demonstrates that the Random Forest model achieves $100\%$ safe abstention on opaque regulatory mnemonics (MDRM codes), preventing dangerous false-positive schema alignments.

---

## 4. Key Takeaways for Presentation Slide Deck

### Slide 1: The Problem — The Regulatory Compliance Chasm
- Financial institutions spend billions manually checking database records against regulatory circulars.
- Existing tools are either brittle hardcoded SQL scripts (which break when database schemas change) or black-box LLMs (which hallucinate legal facts and lack deterministic auditability).

### Slide 2: The Solution — The DPC Architecture
- Combines the adaptability of Supervised ML (for schema matching) with the auditability of formal mathematical logic (for compliance checking).
- Hybrid 5-tier cascade: Exact $\rightarrow$ Fuzzy $\rightarrow$ Supervised Random Forest (200 trees, 41 features) $\rightarrow$ Semantic $\rightarrow$ Abstain.

### Slide 3: Cross-Regulatory Breadth
- Evaluated across 4 major regulators: RBI (India), CFPB (USA), FinCEN (USA), FDIC (USA).
- Evaluated across 4 dataset modalities: Synthetic loan portfolios, authentic public mortgage registers, semi-synthetic AML transaction graphs, and certified bank balance-sheet Call Reports.

### Slide 4: Empirical Highlights
- **100% Ground-Truth Concordance:** Across all 4 benchmarks against independent validation oracles.
- **Real-World Scalability:** Successfully processed $18,900$ authentic HMDA mortgage records with zero runtime errors.
- **Defensible Reporting:** Explicitly distinguishes screening candidates ($33$ CTR records) from confirmed legal violations, and potential capital shortfalls ($5$ CBLR banks) from verified breaches.

### Slide 5: Academic Rigor & Limitations
- High synthetic accuracy does not equal production banking telemetry robustness.
- Public privacy masking limits HMDA checks to reporting consistency.
- Single-quarter Call Report snapshots cannot verify multi-quarter grace periods.
- Compliance engine is NOT an ML classifier; rule execution is 100% deterministic.

---

## 5. Experiment Reproduction Commands

To reproduce the exact quantitative results reported above:

```powershell
# 1. Run Complete Backend Regression Suite (161 tests)
python -m pytest backend/tests -q

# 2. Verify Model Artifact SHA-256 Invariant
Get-FileHash data\dpc_adaptation\schema_matching_random_forest.joblib -Algorithm SHA256
# Expected: 8EFD5C21AE17353FF7245615BE9BF76F977F3BDE0448CF19DB09505CE54C7598

# 3. Execute End-to-End Cross-Experiment Verification Script
python scratch/verify_stage7e_metrics.py
```
