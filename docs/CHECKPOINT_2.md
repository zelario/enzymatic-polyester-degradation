# Checkpoint 2: Homology Evaluation, Feature Engineering & Progress Log

## 1. Project Setup

* **Research Question:** How accurately can sequence-based models predict enzymatic PET degradation across remote homology enzyme clusters?
* **Working Dataset (`data/processed/clustering/curated_pet_clusters.csv`):** 634 sequences (balanced 50/50):
  * **317 Positives:** PAZy-verified PET-active enzymes (cutinases, PETases, $\alpha/\beta$-hydrolase lipases/esterases).
  * **317 Microbial Hard Negatives:** Reviewed UniProt Swiss-Prot **bacterial and fungal** carboxylic ester hydrolases (`EC 3.1.1.*`, `200–450` aa), with zero sequence or accession overlap with PAZy.
* **Evaluation Protocol:** 5-fold `StratifiedGroupKFold` over MMseqs2 clusters at **70%** (370 clusters), **50%** (240 clusters), and **30%** (153 clusters) sequence identity to prevent homology leakage and test generalization to unseen enzyme families. The 200–450 aa filter applies to negatives only; positives span 178–766 aa in the current file.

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
* **Tuning & reduction:** Fitted strictly inside each fold via `Pipeline` (PCA or L2 regularization for embeddings; L1/ElasticNet for handcrafted features; inner group-aware CV with a small 4–6 config grid per model).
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
