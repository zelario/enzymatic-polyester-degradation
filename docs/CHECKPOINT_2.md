# Checkpoint 2: Homology Evaluation, Feature Engineering & Progress Log

## 1. Project Setup

* **Research Question:** How accurately can sequence-based models predict enzymatic PET degradation across remote homology enzyme clusters?
* **Working Dataset (`data/processed/clustering/curated_pet_clusters.csv`):** 634 sequences (balanced 50/50):
  * **317 Positives:** PAZy-verified PET-active enzymes (cutinases, PETases, $\alpha/\beta$-hydrolase lipases/esterases).
  * **317 Microbial Hard Negatives:** Reviewed UniProt Swiss-Prot **bacterial and fungal** carboxylic ester hydrolases (`EC 3.1.1.*`, `200–450` aa), with zero sequence or accession overlap with PAZy.
* **Evaluation Protocol:** 5-fold `StratifiedGroupKFold` over MMseqs2 clusters at **70%** (370 clusters), **50%** (240 clusters), and **30%** (153 clusters) sequence identity to keep the supplied cluster groups disjoint during evaluation. This alone does not establish a maximum identity for every cross-fold sequence pair or prove that all held-out proteins belong to unseen families. The 200–450 aa filter applies to negatives only; positives span 178–766 aa in the current file.

---

## 2. Biology: What Separates PET Hydrolases from Ordinary Esterases

Both positive PETases and negative `EC 3.1.1.*` esterases are $\alpha/\beta$-hydrolases containing a Ser-His-Asp catalytic triad and a `GxSxG` nucleophilic elbow motif. Therefore, **the presence of the catalytic motif alone does not discriminate**. Candidate differences from structural literature include:

| Characteristic | Biological Reason | Sequence-Level Signal |
| :--- | :--- | :--- |
| **Open active site, no lid** | PET is an insoluble solid polymer; true lipases carry lids | Shorter length, fewer loop insertions |
| **Aromatic subsite** | $\pi\text{--}\pi$ stacking with the terephthalate ring | Enriched F/W/Y/H near the active site |
| **Oxyanion hole context** | Stabilizes the tetrahedral reaction intermediate | Local biochemical context around `GxSxG` |
| **C-terminal disulfide bonds** | Thermal stability and active-site rigidity | Cysteine count, parity, C-terminal spacing |
| **Thermostability** | PET softens near its glass transition ($T_g \approx 65\text{--}70^\circ\text{C}$) | GRAVY, Arg/(Arg+Lys), IVYWREL, Pro, Gly |
| **Triad architecture** | Relative spacing of Ser/Asp/His | Relative position of `GxSxG` and distance to C-terminus |

---

## 3. Feature Engineering Roadmap (By Priority)

### Tier 1: Fast, Alignment-Free, Biologically Interpretable
1. **Global physicochemical properties:** GRAVY (hydrophobicity), pI, aromaticity, instability index, net charge at pH 7.0, and composition-based secondary-structure propensity fractions (`Bio.SeqUtils.ProtParam`), not structural predictions.
2. **Region-wise composition (N-terminus, core, C-terminus):** Prevents global AAC from diluting C-terminal and signal-peptide differences.
3. **Cysteine features:** Total count, parity (even/odd), count in the last ~60 residues, spacing between the last two cysteines, and relative position of the C-terminal cysteine.
4. **`GxSxG` local window features:** Relative position of the nucleophilic Ser, distance to the C-terminus, and window physicochemical properties (aromaticity, hydrophobicity, volume) rather than rigid residue identities.
5. **CTD descriptors (Composition / Transition / Distribution):** Hydrophobicity, polarity, and charge group patterns along the sequence.
6. **Reduced-alphabet dipeptides (3–7 physicochemical classes):** Avoids the high sparsity of a full 400-dimensional dipeptide matrix on 634 samples.
7. **Autocorrelation (Moran/Geary)** on AAindex scales.

### Tier 2: Remote Homology Representation
8. **Protein Language Model Embeddings (`ESM-2`):** Frozen mean-pooled representations (excluding `<cls>` and `<eos>` tokens), extracted on Google Colab GPU and saved to `.npy` for fast local evaluation.

### Tier 3: Optional Controls
9. Signal peptide prediction as a shortcut-control feature only.
10. Fold-restricted HMM/PSSM profiles (only if computed strictly inside each training fold).

---

## 4. Literature Context (Verify Citations Before Final Report)

| Study | Approach | Key Result |
| :--- | :--- | :--- |
| **PED** (Jiang et al., 2023) | 13 classifiers on encoded sequence features | Tree-based boosting best (~90.2% accuracy); small dataset (129 sequences), only first 100 aa |
| **PEPIC** (Appl. Environ. Microbiol., 2026) | CNN on one-hot sequences | F1 0.989 in CV dropping to 0.757 on diverse curated set; saliency highlights nucleophilic elbow |
| **InterPET** (bioRxiv preprint, 2026) | ESM-2 / ProtT5 / AAC-CTD vs. boosting / RF / GraphSAGE | Embeddings (F1 0.825–0.91) outperform handcrafted AAC/CTD (F1 0.753); Proline and solvent accessibility top SHAP features |
| **PETML** (Norton-Baker et al., 2025) | Embeddings + ridge regression, pHMM | ESM1v mean-pool + ridge best in CV (Spearman ~0.54); 55% hit rate |
| **PlasticEnz** (PLoS Comput. Biol., 2026) | Boosting / small NN with cluster-based splits | F1 > 0.7 for PET with ML alone |
| **AhPETase** (Adv. Sci., 2026) | Fine-tuned ESM-1b | Discovered active PETase with <50% identity to known enzymes; non-canonical subsite residues |

**Key Take-aways:**
* No reviewed study combines `EC 3.1.1.*` biological hard negatives with strict 70%/50%/30% MMseqs2 cluster splits.
* Embeddings consistently outperform handcrafted features, though performance drops as sequence diversity increases.
* Rigid motif rules can fail under remote homology because non-canonical PETases use alternative subsite residues.
* Negative label noise remains the main data limitation ("untested on PET" $\neq$ "experimentally inactive").

---

## 5. Methodological Risks & Safeguards

* **Shortcut learning:** Sequence length, signal peptides, or taxon biases can separate classes without catalytic biology. Always run control baselines (`length-only`, `AAC-only`, signal peptide-only).
* **Inconsistent processing:** Mature protein vs. signal-peptide-containing sequences between positives and negatives.
* **Data leakage:** Standardizers (`StandardScaler`), PCA, feature selection, anisotropy correction (mean-centering), and any HMM must be fitted strictly inside each training fold using `sklearn.pipeline.Pipeline`.
* **ESM-2 pretraining overlap:** ESM-2 was pretrained on UniRef50, which includes homologues of test enzymes. Although unsupervised, "unseen family" differs from MMseqs2 strict holdouts and must be noted as a limitation.
* **Dimensionality:** 634 samples vs. 640–1280-dim embeddings requires strong L2 regularization or inside-fold PCA.
* **Metrics:** Report **MCC** and **PR-AUC** alongside **ROC-AUC**, **F1-Score**, and **Accuracy**.

---

## 6. Experimental Design & Future Extensions

**Two Representations $\times$ Three Classifiers $\times$ Three Identity Thresholds (70%, 50%, 30%)**

| Representation | Logistic Regression | HistGradientBoosting | SVM (RBF) |
| :--- | :---: | :---: | :---: |
| **Handcrafted Biological Features** | Yes | Yes | Yes |
| **ESM-2 Embeddings** *(frozen, Colab-extracted)* | Yes | Yes | Yes |

* **Classifier rationale (native `scikit-learn`):**
  * `LogisticRegression` (L2 / ElasticNet): safest for high-dimensional embeddings with few samples.
  * `HistGradientBoostingClassifier`: fast native histogram-based gradient boosting, strong on heterogeneous tabular biological features.
  * `SVC` (RBF kernel, decision scores without probability calibration): maximum-margin non-linear classifier, good middle ground between linear and tree models.
* **Planned tuning & reduction (not implemented in the main fixed-setting evaluations):** Fit strictly inside each fold via `Pipeline` (PCA or L2 regularization for embeddings; L1/ElasticNet for handcrafted features; inner group-aware CV with a small 4–6 config grid per model).
* **Planned extensions (if time allows, in priority order):**
  1. Complete $2 \times 3$ grid across 70%, 50%, and 30% thresholds.
  2. Control baselines (`length-only`, `AAC-only`).
  3. Feature-group ablation and concatenated features + embeddings.
  4. Biological sanity check: feature importance and alanine-scanning on reference enzymes (`IsPETase`, `LCC` positive; `CalB` negative).
  5. Optional zero-shot cross-polymer check on excluded PAZy enzymes (PBAT/PEF vs. PLA/PUR).

---

## 7. Chronological Log of Decisions & Problems Encountered

1. **Focusing on PET Only:** Non-PET plastics in PAZy have too few positives for 5-fold homology splits (PUR: 53, PLA: 45, PBAT: 21). Focused primary modeling on PET (317 positives) and documented single-polymer scope as a limitation.
2. **Replacing PAZy `0` Labels with UniProt Hard Negatives:** Excluded the 168 unverified non-PET PAZy entries (`reported_on_pet = 0` $\neq$ inactive) and retrieved 317 reviewed `EC 3.1.1.*` esterases from UniProt Swiss-Prot.
3. **Fixing MMseqs2 on Windows:** `mmseqs.bat` masked errors and `easy-cluster` segfaulted on `result2flat`. Switched to calling `mmseqs.exe` directly via `createdb` $\rightarrow$ `cluster` $\rightarrow$ `createtsv`.
4. **Frozen ESM-2 vs. Fine-Tuning:** Rejected fine-tuning (15 folds $\times$ inner early stopping too expensive and high overfitting risk on 634 samples). Adopted frozen `esm2_t33_650M_UR50D` feature extraction in Colab + local `scikit-learn` evaluation.
5. **Dropping Intermediate ESM-2 Layer (`Layer -8`):** `layerneg8.npy` failed `StandardScaler` with `ValueError: Input X contains infinity` due to `float16` overflow. Kept only `Layer -1` (normalized by `LayerNorm`).
6. **Eliminating Taxonomic/Length Shortcut in Negatives:** Initial `Layer -1` evaluation gave `MCC = 0.9744` at 30% identity, but control baselines exposed a shortcut (`length-only` MCC `0.447`, `AAC-only` MCC `0.885`) caused by eukaryotic esterases. Restricted UniProt negatives to **Bacteria (`taxonomy_id:2`) and Fungi (`taxonomy_id:4751`)** within `200–450` aa and re-clustered. Controls at 30% dropped to `length-only` MCC `0.086–0.140` and `AAC-only` MCC `0.538–0.674`, reducing evidence for this particular shortcut without excluding residual family, taxonomy, or source effects.

---

## 8. Next Steps

1. Re-extract frozen ESM-2 (`Layer -1`) embeddings in Colab for the updated microbial-negative `curated_pet_clusters.csv`.
2. Review the implemented Tier 1 biological descriptors with the Biology team; CTD and autocorrelation remain optional, unimplemented extensions.
3. Complete the representation comparison using `03_features_models.ipynb` and `04_embeddings_trained_models.ipynb`. Manual-feature evaluation is complete; rerun embeddings with the current shared evaluator for a consistent SVM comparison.
4. Report **MCC**, **PR-AUC**, and **ROC-AUC** per threshold and the performance drop from 70% $\rightarrow$ 50% $\rightarrow$ 30%.
5. Add ablations, biological sanity checks, and document limitations.

---

## 9. Manual Biological Feature Evaluation (2026-11-29)

### Implementation and Descriptor Definitions

Implemented in `src/features.py` and executed in the granular `notebooks/03_features_models.ipynb`, which now contains per-model tables, three individual large plots, and representation controls.

The feature matrix is **634 × 142**, with **zero missing or nonfinite values**:

| Feature family | Columns | Definition |
| :--- | :--- | :--- |
| Length | 1 | Full input sequence length |
| Global amino acid composition | 20 | Relative frequencies of all standard residues |
| Global physicochemical properties | 12 | GRAVY, F/W/Y aromaticity, pI, charge at pH 7, instability index, helix/turn/sheet propensities, IVYWREL fraction, Arg/(Arg+Lys), Pro fraction, Gly fraction |
| Regional amino acid composition | 60 | Twenty fractions each for N-terminus, core, and C-terminus |
| Cysteine patterns | 7 | Count, odd parity, count in final 60 residues, pair presence, last-pair spacing (absolute and normalized), last relative position |
| Motif-window summaries | 6 | Candidate count, mean serine relative position, mean C-terminal distance, mean local aromaticity, F/W/Y/H fraction, and GRAVY |
| Reduced-alphabet dipeptides | 36 | Directed adjacent-pair fractions over six biochemical groups |

- Terminal regions use 60 residues each, reduced to floor(length/3) when needed to prevent overlap; the core contains all remaining residues. Each composition denominator is its own region length.
- The reduced alphabet is hydrophobic `AILMV`, aromatic `FWY`, polar `CNQST`, basic `HKR`, acidic `DE`, and flexible `GP`. The groups partition the 20 standard residues; pair fractions divide by length minus one. This explicit grouping is not a canonical CTD scale. CTD, volume scales, and autocorrelation were not implemented in this iteration.
- Every `GxSxG` candidate contributes equally, including overlapping matches. Windows extend ten residues on each side of the candidate serine and are clipped at sequence boundaries. No candidate is assigned as the true catalytic serine. Positions are one-based fractions of length; distances count residues after serine.
- Missing motifs or cysteine patterns use zeros, distinguished by counts or pair-presence indicators. A zero Arg+Lys denominator yields zero. Nonempty standard sequences are required; lowercase is normalized, while ambiguous residues and missing values raise an error without silently changing sequence content.
- Biopython now requires **version 1.82 or newer** because earlier versions returned secondary-structure fractions in the wrong order. The values are composition propensities, not secondary-structure predictions. Cysteine features do not assign disulfide bonds, and IVYWREL is a proteome-level adaptation proxy, not a validated individual-enzyme melting-temperature estimator.

### Evaluation Protocol and Results

Used five-fold `StratifiedGroupKFold`, `shuffle=True`, and `random_state=42` at each supplied cluster threshold. All three models use `Pipeline`; scaling for Logistic Regression and SVM is learned only on each training fold. Confirmed disjoint training/test groups and both labels in every test fold at all three thresholds. Reported values are unweighted fold means rounded to four decimals, using fixed settings rather than tuned estimates or pooled out-of-fold metrics.

The shared SVM evaluator now uses `SVC.decision_function` for ROC-AUC and standard SVC predictions for thresholded metrics. Removed its previous non-group-aware internal calibration, which is unnecessary for the requested metrics. This does not imply outer-fold leakage in previous results, but historical calibrated SVM results should be rerun before direct comparison. Histogram Gradient Boosting is now wrapped in a pipeline without unnecessary scaling. Duplicate definitions of the shared plotting functions were consolidated; plots are larger and the heatmap uses the full 0–1 scale.

| identity_threshold | model | accuracy | precision | recall | f1_score | roc_auc |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 70% | Logistic Regression | 0.8721 | 0.8653 | 0.8828 | 0.8724 | 0.9440 |
| 50% | Logistic Regression | 0.8711 | 0.8694 | 0.8608 | 0.8613 | 0.9207 |
| 30% | Logistic Regression | 0.8142 | 0.7513 | 0.7884 | 0.7628 | 0.8508 |
| 70% | Histogram Gradient Boosting | 0.9053 | 0.9332 | 0.8736 | 0.9019 | 0.9603 |
| 50% | Histogram Gradient Boosting | 0.8839 | 0.9417 | 0.8129 | 0.8621 | 0.9456 |
| 30% | Histogram Gradient Boosting | 0.8389 | 0.7994 | 0.7306 | 0.7533 | 0.8767 |
| 70% | SVM (RBF) | 0.9210 | 0.9890 | 0.8515 | 0.9148 | 0.9614 |
| 50% | SVM (RBF) | 0.8994 | 0.9745 | 0.8050 | 0.8726 | 0.9493 |
| 30% | SVM (RBF) | 0.8836 | 0.9828 | 0.6775 | 0.7679 | 0.9172 |

### Representation Controls at 30% Identity

AAC-only contains exactly 20 global residue fractions and excludes length. Length-only contains one column. Controls use the same three classifiers, folds, seed, and fixed settings as the full representation. Full-feature rows below reuse the main evaluation.

| representation | model | f1_score | roc_auc |
| :--- | :--- | :--- | :--- |
| Biological features | Logistic Regression | 0.7628 | 0.8508 |
| Biological features | Histogram Gradient Boosting | 0.7533 | 0.8767 |
| Biological features | SVM (RBF) | 0.7679 | 0.9172 |
| AAC-only | Logistic Regression | 0.7277 | 0.8260 |
| AAC-only | Histogram Gradient Boosting | 0.6951 | 0.8112 |
| AAC-only | SVM (RBF) | 0.7481 | 0.8956 |
| Length-only | Logistic Regression | 0.4788 | 0.5920 |
| Length-only | Histogram Gradient Boosting | 0.4840 | 0.5895 |
| Length-only | SVM (RBF) | 0.3978 | 0.6079 |

The biological representation improves F1 over AAC-only by **0.0351** for Logistic Regression, **0.0582** for Histogram Gradient Boosting, and **0.0198** for SVM. ROC-AUC also improves in all three comparisons. These are descriptive differences on the same folds, without statistical uncertainty estimates; they do not isolate which descriptor family contributes or establish causal residue effects.

At 30% identity, SVM has the highest observed full-feature F1 (**0.7679**) and ROC-AUC (**0.9172**), with high precision (**0.9828**) but lower recall (**0.6775**). Length-only ROC-AUC is **0.5895–0.6079**, substantially below the full representation. This weakens evidence for a dominant length shortcut but does not exclude taxonomy, family, terminal-processing, or source effects. Negative labels still mean no verified PET activity, not experimentally demonstrated inactivity. Follow-up feature-group ablation is needed before attributing gains to active-site context or cysteine patterns. MCC and PR-AUC remain future reporting additions; this run reports the five requested metrics.

### Verification and Reproducibility

- Syntax checked for the changed Python modules and every notebook code cell; notebook JSON/schema validated.
- Eight focused unit tests passed, covering known properties, regional boundaries, cysteine spacing, overlapping motifs, reduced-pair directionality, short/absent patterns, invalid inputs, and dataframe index/schema preservation.
- All model and control evaluations completed with Python warnings treated as errors during notebook computations. The saved notebook includes the resulting tables and all three plots; plot layout was visually inspected.
- Environment: Python **3.13.15**, Biopython **1.88**, NumPy **2.5.5**, pandas **3.1.1**, scikit-learn **1.9.1**, Matplotlib **3.11.2**, seaborn **0.13.2**. A local ignored `.venv` was created for verification.
- Input CSV SHA-256: `602bf64e65f61e78e9320e1d343b9721ecf40619749f9ac32ba8e19912f745d3`.
- No commits or pushes were performed.

### Sources Checked for This Implementation

- [Biopython ProteinAnalysis documentation](https://biopython.org/docs/latest/api/Bio.SeqUtils.ProtParam.html): descriptor definitions and the pre-1.82 secondary-structure ordering issue.
- [Han et al. (2017), Structural insight into catalytic mechanism of PET hydrolase](https://doi.org/10.1038/s41467-017-02255-z): substrate-binding environment and disulfide context; these motivate sequence proxies without establishing their specificity across all enzyme families.
- [Zeldovich et al. (2007), Protein and DNA Sequence Determinants of Thermophilic Adaptation](https://doi.org/10.1371/journal.pcbi.0030005): proteome-level IVYWREL association.

---

## 10. Overfitting, Leakage, and Shortcut Audit (2026-11-29)

### Scope, Status, and Reproducibility

Reviewed every `src/` module, both main model notebooks, the embedding-extraction helper, and this document. Completed **375 training-fold fits** at 30% identity for the available manual sequence representations. Results, train scores, fold membership hashes, and all seven metrics are reproducible in `notebooks/05_model_audit.ipynb`; reusable evaluation logic is in `src/models.py`. Raw numerical outputs are in the ignored directory `data/processed/baseline/audit/` (`fold_scores.csv`, `seed_means.csv`, `seed_summary.csv`, `fold_variation.csv`, `fold_balance.csv`).

**ESM-2 numerical audit remains pending.** `data/processed/embeddings/esm2_t33_650M_UR50D_layerneg1.npy` is absent. No copy was found in the searched local document/download/desktop/cloud-storage locations or the connected primary Drive searches. The helper's saved output records an extraction of **634 × 1280**, but neither the array nor an independently saved sequence-order manifest is available to verify it against the current data. No ESM-2 train/test gaps, PCA comparisons, or seed-stability numbers are invented or inferred from manual features. The audit notebook will run these comparisons when both the array and its ordered `protein_id`/`sequence` manifest are supplied.

Dataset SHA-256 remains `602bf64e65f61e78e9320e1d343b9721ecf40619749f9ac32ba8e19912f745d3`. Used the same Python/package versions recorded in Section 9, with native numerical-library threads limited during execution for efficiency. Each baseline uses the original model settings. The model factory was shared between normal evaluation and auditing without changing those settings; the existing seed-42 manual validation scores reproduce Section 9 to four decimals.

The previous implementation was committed as **`7df3da4`**, at the user's explicit request before this audit. The audit and a [work summary](WORK_SUMMARY_2026-11-30.md) are included in the subsequent commit explicitly requested on **2026-11-30**. No push was performed.

### Existing Safeguards: Brief Confirmation

- The current file contains 634 unique full sequences and unique protein IDs, with 317 positives and 317 negatives. Current positive sequences retain PAZy PET annotations; negative sequences/accessions do not overlap PAZy. The 168 unverified non-PET entries are not relabeled as negatives.
- Negative lengths remain 200–450 aa, median **297**, versus positive median **296**. The query still requests reviewed bacterial/fungal `EC 3.1.1.*` proteins. Cached TSV fields omit taxonomy IDs, reviewed status, and EC numbers, so these annotations cannot be independently revalidated from the cache alone; this audit did not redownload or rebuild the dataset.
- The seed-42 length-only MCC reproduces the stated range: **0.1397** (LR), **0.1313** (boosting), **0.0856** (SVM). This confirms a weak length-only control, not elimination of every taxonomy/processing shortcut.
- Cluster counts remain 370/240/153. All audited train/test group intersections are empty; all validation folds contain both labels. No repeated accession spans multiple 30% clusters.
- LR/SVM scaling is inside `Pipeline`. Extraction is frozen (`eval()` and `no_grad()`), uses only layer -1 by default, excludes special/padding tokens during pooling, and restores the original order after length-based batching. No supervised ESM-2 fine-tuning is present. Current maximum length is 766 aa, below the helper's 1024-token truncation limit.

### 1. Direct Training–Validation Gaps

Five-fold means at seed 42, using `cross_validate(..., return_train_score=True)`:

| Model | Train F1 | Validation F1 | F1 gap | Train ROC-AUC | Validation ROC-AUC | ROC-AUC gap |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 0.9858 | 0.7628 | 0.2230 | 0.9981 | 0.8508 | 0.1472 |
| Histogram Gradient Boosting | 1.0000 | 0.7533 | 0.2467 | 1.0000 | 0.8767 | 0.1233 |
| SVM (RBF) | 0.9729 | 0.7679 | 0.2051 | 0.9963 | 0.9172 | 0.0792 |

All three show substantial group-held-out generalization gaps. Boosting fits the training folds perfectly. This is compatible with overfitting and family/domain shift; the gap alone does not separate those mechanisms, and no preprocessing leakage was needed to produce it. Training scores are resubstitution estimates, not independent validation.

### 2. Dimensionality and Regularization

Manual features have 142 columns; training folds contain **413–542** observations across the tested seeds. The unavailable ESM-2 matrix would have 1280 columns, more than training observations in every fold. That ratio motivates stronger controls but does not by itself establish overfitting.

Predeclared diagnostic settings: baseline `C=1`, LR/SVM `C=0.1` and `C=0.01`, and 20/50 principal components for each model. Scaling and full-SVD PCA are fitted only inside each training-fold pipeline. Each setting uses all three seeds. Values below are means of seed-level fold means; ± is the sample SD of those three means.

| Model | Setting | Train F1 | Validation F1 | F1 gap | Validation ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | Baseline | 0.9876 | 0.7484 ± 0.0196 | 0.2393 | 0.8393 ± 0.0108 |
| Logistic Regression | C=0.1 | 0.9636 | 0.7787 ± 0.0357 | 0.1849 | 0.8728 ± 0.0119 |
| Logistic Regression | C=0.01 | 0.9324 | 0.7668 ± 0.0171 | 0.1656 | 0.8760 ± 0.0131 |
| Logistic Regression | PCA 20 | 0.9162 | 0.7591 ± 0.0152 | 0.1571 | 0.8522 ± 0.0131 |
| Logistic Regression | PCA 50 | 0.9503 | 0.7372 ± 0.0123 | 0.2131 | 0.8533 ± 0.0127 |
| Histogram Gradient Boosting | Baseline | 1.0000 | 0.7367 ± 0.0145 | 0.2633 | 0.8648 ± 0.0225 |
| Histogram Gradient Boosting | PCA 20 | 0.9996 | 0.7333 ± 0.0289 | 0.2664 | 0.8427 ± 0.0076 |
| Histogram Gradient Boosting | PCA 50 | 0.9999 | 0.7408 ± 0.0105 | 0.2591 | 0.8477 ± 0.0113 |
| SVM (RBF) | Baseline | 0.9737 | 0.7676 ± 0.0016 | 0.2061 | 0.9049 ± 0.0152 |
| SVM (RBF) | C=0.1 | 0.8811 | 0.7170 ± 0.0017 | 0.1641 | 0.8881 ± 0.0041 |
| SVM (RBF) | C=0.01 | 0.4158 | 0.2962 ± 0.0051 | 0.1196 | 0.8762 ± 0.0080 |
| SVM (RBF) | PCA 20 | 0.9405 | 0.7508 ± 0.0178 | 0.1897 | 0.8864 ± 0.0166 |
| SVM (RBF) | PCA 50 | 0.9628 | 0.7610 ± 0.0113 | 0.2018 | 0.8970 ± 0.0130 |

**Findings:**

- LR `C=0.01` reduces the average F1 gap from **0.2393 to 0.1656**, while validation F1 improves from **0.7484 to 0.7668** and ROC-AUC from **0.8393 to 0.8760**. LR `C=0.1` has higher observed mean F1 (**0.7787**), but greater seed sensitivity (**SD 0.0357**).
- LR PCA-20 also reduces the gap (**0.1571**) with modest validation improvement (**F1 0.7591**, ROC-AUC **0.8522**). PCA-50 does not improve F1 over baseline.
- SVM `C=0.1` reduces its gap but loses validation F1 (**0.7676 to 0.7170**). At `C=0.01`, **all 15 fitted folds predict a single class**: six all-negative, nine all-positive. Mean MCC is **0**, despite ROC-AUC **0.8762**. This is underfitting at the default decision threshold, not successful overfitting reduction.
- SVM PCA-20/50 loses mean validation F1 and ROC-AUC relative to its baseline. Boosting PCA-50 slightly increases F1 (**0.7367 to 0.7408**) but lowers ROC-AUC (**0.8648 to 0.8477**) and leaves near-perfect training fit. PCA is not an effective general remedy for boosting here; it changes axes without directly constraining tree complexity.

These reused validation folds are suitable for diagnosing sensitivity, **not for claiming an unbiased final score after selecting a setting**. Promising LR settings need inner group-aware model selection and an independent outer evaluation before adoption. No permanent hyperparameter change was made from these comparisons.

### 3. N-terminal / Processing Shortcut Controls

Both terminal-only controls contain exactly 20 residue fractions computed from the first or last 30 residues. The trimming control removes the first 30 residues and recomputes all 142 manual features, while preserving the original cluster assignments. All three models and seeds are used.

| Representation | Model | Validation F1 | Validation ROC-AUC |
| :--- | :--- | :--- | :--- |
| N-terminal 30 AAC | Logistic Regression | 0.6372 ± 0.0024 | 0.7877 ± 0.0061 |
| N-terminal 30 AAC | Histogram Gradient Boosting | 0.6639 ± 0.0232 | 0.7997 ± 0.0217 |
| N-terminal 30 AAC | SVM (RBF) | 0.6773 ± 0.0070 | 0.8032 ± 0.0057 |
| C-terminal 30 AAC | Logistic Regression | 0.5950 ± 0.0171 | 0.7679 ± 0.0032 |
| C-terminal 30 AAC | Histogram Gradient Boosting | 0.6204 ± 0.0155 | 0.7823 ± 0.0122 |
| C-terminal 30 AAC | SVM (RBF) | 0.6157 ± 0.0144 | 0.7940 ± 0.0148 |
| Manual features after removing first 30 residues | Logistic Regression | 0.7504 ± 0.0056 | 0.8578 ± 0.0080 |
| Manual features after removing first 30 residues | Histogram Gradient Boosting | 0.7149 ± 0.0119 | 0.8327 ± 0.0169 |
| Manual features after removing first 30 residues | SVM (RBF) | 0.7694 ± 0.0164 | 0.9114 ± 0.0134 |

The first 30 residues contain substantial class-associated information (ROC-AUC **0.7877–0.8032**), so terminal processing remains a plausible confounder. However, the matching C-terminal control also predicts labels (ROC-AUC **0.7679–0.7940**), and removing the first 30 residues preserves or slightly improves LR/SVM scores. For SVM, full/trimmed F1 is **0.7676/0.7694**, and ROC-AUC **0.9049/0.9114**. Boosting declines after trimming. This supports terminal/family composition as a signal but **does not demonstrate a dominant or specifically signal-peptide shortcut**. Thirty-residue trimming is not validated cleavage-site identification.

Database source is perfectly confounded with label: every positive is from PAZy and every negative from UniProt. Models consume sequence-derived values, not the source column; nevertheless, source-associated biology, annotation practices, and sequence processing can remain predictable. Neither a weak length control nor cluster grouping resolves that confounding.

### 4. Seeds, Cluster Sizes, and Fold Variability

The largest 30% cluster contains **159 sequences, including 157 positives**: **49.53% of all positives**. The ideal five-fold positive count is only 63.4. Balanced stratification is therefore impossible while keeping this cluster intact.

| Fold (seed 42) | Training size | Validation size | Positives | Negatives | Positive fraction |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 415 | 219 | 157 | 62 | 71.69% |
| 2 | 501 | 133 | 70 | 63 | 52.63% |
| 3 | 538 | 96 | 31 | 65 | 32.29% |
| 4 | 540 | 94 | 30 | 64 | 31.91% |
| 5 | 542 | 92 | 29 | 63 | 31.52% |

For seeds 123 and 999, validation sizes are **221, 127, 98, 94, 94** with positive fractions **71.49%, 50.39%, 33.67%, 32.98%, 32.98%**. Their counts match, but the membership hashes confirm different actual partitions. These seeds still repeatedly hold out the same large biological groups; they are not independent new datasets.

| Model | Train F1 across seeds | Validation F1 across seeds | Validation ROC-AUC across seeds | Within-seed fold F1 SD range |
| :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 0.9876 ± 0.0018 | 0.7484 ± 0.0196 | 0.8393 ± 0.0108 | 0.1297–0.1794 |
| Histogram Gradient Boosting | 1.0000 ± 0.0000 | 0.7367 ± 0.0145 | 0.8648 ± 0.0225 | 0.1817–0.2182 |
| SVM (RBF) | 0.9737 ± 0.0007 | 0.7676 ± 0.0016 | 0.9049 ± 0.0152 | 0.2108–0.2265 |

The very small across-seed SVM F1 SD (**0.0016**) conceals much larger within-seed fold SD (**0.2108–0.2265**). At seed 42, SVM fold F1 ranges from **0.5238 to 0.9782**; LR ranges **0.6176–0.9235** and boosting **0.5091–0.9345**. The mean performance depends strongly on the held-out cluster mixture. Unweighted fold means also give a 92-sequence fold the same contribution as a 219-sequence fold. Report per-fold values and class counts alongside the aggregate; add pooled out-of-fold thresholded metrics and cluster-weighted sensitivity analyses in a later reporting step. Do not treat three-seed SD as a confidence interval.

### 5. Leakage and Reproducibility Review

| Finding | Evidence / code location | Assessment and action |
| :--- | :--- | :--- |
| Fold-local learned preprocessing | `src/models.py`, main notebooks 03/04, and audit evaluator | No observed scaler/PCA/imputer/feature-selection leakage into held-out folds. No learned feature selector or imputer is currently present. Added a test that verifies fitted scaler means and PCA sample counts against each training fold. |
| Per-sequence manual extraction | `src/features.py`; notebook 03 fixed column-name filtering | Computing pure sequence descriptors before splitting is safe here: extraction learns no dataset statistics and consumes no target, ID, source, or cluster columns. AAC column filtering is fixed by names, not validation performance. |
| ESM-2 row provenance is unchecked | Notebook 04 loading cell and `notebooks/helpers/esm2_embeddings.ipynb` | Main evaluation loads a raw array without shape/finite checks or sequence IDs/hashes. Same-shape stale arrays can silently misalign labels, and the dataset changed while retaining 634 rows. Save an independently generated ordered manifest plus input/model revision hashes; reject mismatches before evaluation. The new audit notebook requires that manifest. |
| Clustering can silently change methodology | `src/clustering.py:cluster_dataset_by_identity` | If MMseqs2 is unavailable, the function falls back to k-mer cosine clustering while still exporting `cluster_id_70/50/30`. Cosine thresholds are not percent sequence identity. MMseqs2 is absent in this local environment; do not rerun notebook 02 and assume equivalent groups. Preserve method/version/arguments and fail explicitly when identity clustering is required. No evidence proves that the current CSV used the fallback. |
| Group disjointness is not a maximum-identity certificate | `run_mmseqs2_clustering`, `--cov-mode 0`, coverage 0.8, default clustering algorithm | Current tests certify group separation only. Greedy/cascaded representative clustering and coverage criteria do not establish that every cross-fold pair lies below 30% identity or excludes a shared domain. A dedicated cross-fold alignment/search check is required for that stronger claim. Existing clusters were not rebuilt in this audit. |
| Main evaluators discard uncertainty and training fit | `evaluate_homology_models` and the main notebook tables | They report rounded fold means only. No current fit failures were observed, but default `cross_validate` behavior can turn failures into warnings/NaN. Preserve fold results and use fail-fast checks for future runs; the audit evaluator uses `error_score="raise"`. |
| Exploratory ungrouped baseline is separate | `evaluate_baseline_models`, used in notebook 00 | It uses ordinary `StratifiedKFold`. Appropriate only as an exploratory scope baseline; its estimates must not be presented as remote-homology evaluation. |
| Planned nested tuning was worded as current implementation | Section 6 of this document | Main models use fixed settings; there is no nested search there. Wording now explicitly labels nested tuning as planned. The audit compares fixed alternatives without selecting a final configuration. |
| Cached negative annotations cannot be revalidated | `fetch_uniprot_negative_hydrolases` | Query filters remain present, but existing caches bypass query execution and omit EC/reviewed/taxonomy fields. Save provenance and validate cached annotations when rebuilding; length checks alone cannot verify taxonomy. |
| Frozen inference and remaining ESM-2 limits | Embedding helper | No supervised fitting or label access during extraction. UniRef pretraining overlap remains a distinct limitation. Record package/model revision, pool in float32, and check finite values at save/load; conversion to float32 only after pooling cannot repair earlier overflow. No current numerical overflow is asserted without the array. |

### Prioritized Recommendations

1. **Recover and verify the ESM-2 array and original row provenance** before reporting its numerical audit. A saved extraction log or matching row count is insufficient.
2. **Report the large train/validation gaps and per-fold composition**, and qualify any claim of unseen-family generalization. Retain group separation; do not split the large cluster merely to improve scores.
3. **Evaluate LR `C=0.01` / `C=0.1` and optional PCA-20 using nested group-aware selection**, rather than choosing from the current outer validation scores. Keep the current SVM baseline as the diagnostic reference; avoid the collapsed `C=0.01` setting. For boosting, test direct complexity constraints in a separate prespecified study rather than assuming PCA regularizes it.
4. **Resolve source/processing confounding with additional metadata and matched data**, including mature-sequence status and secretion annotations. Terminal composition controls and trimming do not replace those annotations.
5. **Make clustering provenance explicit and validate cross-fold similarity** before stronger homology claims. Prevent the k-mer fallback from being represented as identity clustering.

### Validation

The audit notebook executed every available computation without warnings or errors; missing ESM-2 results are explicitly marked pending. **Eleven tests passed**, including the eight descriptor tests and three new tests for train-only preprocessing, row-index alignment, and fold accounting. Python syntax, notebook JSON/schema/code cells, and whitespace checks passed. Audit computations use the same shared model factory as the original evaluation and preserve the original main-model hyperparameters.

### Sources for Methodological Claims

- [scikit-learn: common pitfalls and leakage](https://scikit-learn.org/stable/common_pitfalls.html): learned preprocessing must use only training observations.
- [scikit-learn: StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html): stratification is approximate under group constraints.
- [scikit-learn: nested versus non-nested evaluation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html): selecting settings on the evaluated folds biases the selected score.
- [MMseqs2 user guide](https://github.com/soedinglab/MMseqs2/wiki): clustering methods, coverage criteria, and representative-based assignments.
