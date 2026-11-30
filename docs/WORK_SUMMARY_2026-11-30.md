# Biological Features and Model Audit: Work Summary

Prepared on **2026-11-30**. This document summarizes the two preceding requests: implementing manual biological features and auditing overfitting, leakage, and sequence shortcuts. It records completed work and outstanding limitations; it does not introduce new experiments.

## 1. Dataset and Evaluation Context

- Input: `data/processed/clustering/curated_pet_clusters.csv`.
- Dataset: **634 unique sequences**, comprising **317 PAZy PET positives** and **317 UniProt Swiss-Prot esterase controls**.
- Target: `pet_degradation_label`.
- Group columns: `cluster_id_70`, `cluster_id_50`, and `cluster_id_30`, with **370**, **240**, and **153** groups respectively.
- Evaluation: five-fold `StratifiedGroupKFold`, preserving group separation. Scaling and any PCA are fitted inside each training-fold pipeline.
- Negative lengths remain **200–450 aa**, median **297 aa**, versus a positive median of **296 aa**. Positive lengths span **178–766 aa**.
- Negative labels mean no verified PET activity; they are not experimental demonstrations of inactivity.

## 2. Manual Biological Features

Implemented simple sequence-only functions in [src/features.py](../src/features.py), producing a **634 × 142** matrix with no missing or nonfinite values.

| Feature family | Columns | Content |
| :--- | ---: | :--- |
| Sequence length | 1 | Full sequence length |
| Global amino acid composition | 20 | Standard residue frequencies |
| Global physicochemical properties | 12 | GRAVY, aromaticity, pI, charge at pH 7, instability, secondary-structure propensities, IVYWREL, Arg/(Arg+Lys), Pro, Gly |
| Regional composition | 60 | Separate N-terminal, core, and C-terminal composition |
| Cysteine patterns | 7 | Counts, parity, terminal enrichment, pair presence, spacing, and relative position |
| Motif-window summaries | 6 | Candidate counts and averaged position, distance, aromaticity, and hydrophobicity around `GxSxG` |
| Reduced-alphabet dipeptides | 36 | Directed pair frequencies over six biochemical groups |

Terminal regions contain up to 60 residues without overlap. Motif descriptors average all candidates, including overlapping matches, using serine-centered windows extending ten residues on either side. Cysteine patterns do not assign disulfide bonds, and motif matches are not confirmed catalytic sites. Invalid sequences are rejected rather than silently modified.

Completed and executed [notebooks/03_features_models.ipynb](../notebooks/03_features_models.ipynb) with separate model cells, the five requested metrics, three individual plots, and AAC-only/length-only controls.

### Results at 30% Identity, Seed 42

Values are unweighted means across five validation folds.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8142 | 0.7513 | 0.7884 | 0.7628 | 0.8508 |
| Histogram Gradient Boosting | 0.8389 | 0.7994 | 0.7306 | 0.7533 | 0.8767 |
| SVM (RBF) | 0.8836 | 0.9828 | 0.6775 | 0.7679 | 0.9172 |

The full representation improved F1 and ROC-AUC over AAC-only for all three classifiers. This comparison does not isolate which feature family contributes or establish a biological mechanism.

### Supporting Changes

- Removed unnecessary non-group-aware internal SVM calibration; ROC-AUC uses decision scores.
- Wrapped Histogram Gradient Boosting in a pipeline.
- Consolidated duplicate plotting functions and enlarged the plots.
- Required Biopython **1.82 or newer** for corrected secondary-structure fraction ordering.
- Added eight descriptor tests and documented definitions/results in [CHECKPOINT_2.md](CHECKPOINT_2.md), Section 9.
- This implementation was committed as **`7df3da4`**.

## 3. Overfitting, Leakage, and Shortcut Audit

Reviewed `src/`, notebooks 03/04, the embedding helper, and the project progress document. Added [notebooks/05_model_audit.ipynb](../notebooks/05_model_audit.ipynb), shared model construction, and fold-level audit functions in [src/models.py](../src/models.py).

Completed **375 training-fold fits** at 30% identity using seeds **42, 123, and 999**. Experiments covered the baseline models, stronger LR/SVM regularization, PCA with 20/50 components, terminal-only composition, removal of the first 30 residues, and a length consistency control. Training and validation metrics come from `cross_validate(return_train_score=True)`.

### Training–Validation Gaps

Five-fold means for the original settings at seed 42:

| Model | Training F1 | Validation F1 | F1 gap |
| :--- | ---: | ---: | ---: |
| Logistic Regression | 0.9858 | 0.7628 | 0.2230 |
| Histogram Gradient Boosting | 1.0000 | 0.7533 | 0.2467 |
| SVM (RBF) | 0.9729 | 0.7679 | 0.2051 |

These are substantial generalization gaps, compatible with overfitting and differences between held-out families. The gap alone cannot separate these explanations.

### Regularization and Dimensionality

The following values average the three seed-level fold means. The ± values are the sample standard deviations of those three means, not confidence intervals.

| Logistic Regression setting | Validation F1 | Validation ROC-AUC | Mean F1 gap |
| :--- | ---: | ---: | ---: |
| Baseline, C=1 | 0.7484 ± 0.0196 | 0.8393 ± 0.0108 | 0.2393 |
| C=0.1 | 0.7787 ± 0.0357 | 0.8728 ± 0.0119 | 0.1849 |
| C=0.01 | 0.7668 ± 0.0171 | 0.8760 ± 0.0131 | 0.1656 |
| PCA-20, C=1 | 0.7591 ± 0.0152 | 0.8522 ± 0.0131 | 0.1571 |

Stronger LR regularization reduced the gap while improving validation scores. Reducing SVM C or applying PCA lost performance relative to its baseline. At **SVM C=0.01**, all 15 folds predicted a single class and mean MCC was zero: a smaller gap here reflected underfitting. PCA did not resolve boosting's near-perfect training fit.

These comparisons diagnose sensitivity using reused outer folds. No final configuration was selected or deployed; unbiased evaluation after selection requires nested group-aware validation or an independent test set.

### Terminal Controls

- First-30-residue composition reached mean ROC-AUC **0.7877–0.8032** across classifiers.
- The matched last-30-residue control also predicted labels: ROC-AUC **0.7679–0.7940**.
- Removing the first 30 residues preserved LR/SVM performance. For SVM, full/trimmed F1 was **0.7676/0.7694**, and ROC-AUC **0.9049/0.9114** across seeds.
- Terminal composition therefore contains class-associated information, but these tests do **not** establish a dominant signal-peptide shortcut. Fixed-length trimming is not cleavage-site prediction.

### Fold Imbalance and Seed Stability

The largest 30% cluster contains **159 sequences, including 157 positives**, or **49.53% of all positives**. Balanced five-fold stratification is impossible while preserving that cluster.

At seed 42, validation folds contain **92–219 sequences** and **31.52%–71.69% positives**.

| Model | Validation F1 across seeds | Validation ROC-AUC across seeds |
| :--- | ---: | ---: |
| Logistic Regression | 0.7484 ± 0.0196 | 0.8393 ± 0.0108 |
| Histogram Gradient Boosting | 0.7367 ± 0.0145 | 0.8648 ± 0.0225 |
| SVM (RBF) | 0.7676 ± 0.0016 | 0.9049 ± 0.0152 |

Small variation between seed means does not imply consistent family-level performance. SVM F1 ranges from **0.5238 to 0.9782** between the seed-42 folds, and within-seed fold F1 standard deviations are **0.2108–0.2265** across the three seeds.

### Code Review Findings

- No held-out preprocessing leakage was found in the evaluated pipelines. Manual extraction learns no dataset-level statistics and uses no labels or metadata. Tests verify scaler means and PCA sample counts against training folds.
- Notebook 04 loads a raw embedding array without checking sequence-order correspondence. Matching dimensions alone cannot exclude stale or misaligned embeddings.
- The clustering code can fall back to k-mer cosine clustering while retaining `cluster_id_70/50/30` names. Those thresholds are not sequence identity. There is no evidence that the current CSV used this fallback, but rerunning without MMseqs2 could silently change the methodology.
- Disjoint cluster groups do not certify that every cross-fold sequence pair is below the stated identity threshold. A separate cross-fold similarity check is needed for that stronger claim.
- Database source is perfectly associated with class. Sequence-only models can still exploit source-associated sequence processing, taxonomy, or family composition.
- Cached negative data omit EC, reviewed-status, and taxonomy fields. The query constraints remain present, but those annotations cannot be independently revalidated from the cache alone.

## 4. Verification and Artifacts

- **Eleven tests passed:** eight descriptor tests and three audit tests for train-only preprocessing, row alignment, and fold accounting.
- Notebooks 03 and 05 executed the available manual-feature calculations without errors or warnings.
- Python syntax and notebook JSON/schema checks passed, including notebook 04; its ESM-2 numerical evaluation was not run.
- All main seed-42 manual validation scores were preserved after sharing the model factory.
- Detailed definitions, all configurations, and recommendations are in [CHECKPOINT_2.md](CHECKPOINT_2.md), Sections 9–10.
- Raw audit CSVs are saved under the ignored directory `data/processed/baseline/audit/`; the executed audit notebook retains the displayed results.
- Dataset SHA-256: `602bf64e65f61e78e9320e1d343b9721ecf40619749f9ac32ba8e19912f745d3`.

## 5. Pending Work

1. Recover `esm2_t33_650M_UR50D_layerneg1.npy` and independently recorded extraction-order provenance. Neither the array nor the ordered manifest was available locally or in the connected Drive searches, so ESM-2 train/test gaps, PCA comparisons, and seed stability remain **unmeasured**.
2. Evaluate promising LR settings with nested group-aware selection before adopting a final configuration.
3. Report per-fold class counts and performance alongside aggregate metrics; consider pooled out-of-fold thresholded metrics and cluster-weighted sensitivity analyses.
4. Preserve and verify clustering provenance and cross-fold similarity before claiming strict identity separation or unseen-family generalization.
5. Obtain processing/secretion metadata and better matched sources to investigate remaining confounding.

The audit and this summary are included in the commit requested on **2026-11-30**. No push was performed.
