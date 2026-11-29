# Checkpoint 2: Homology Evaluation, Feature Engineering & Progress Log

## 1. Project Setup

* **Research Question:** How accurately can sequence-based models predict enzymatic PET degradation across remote homology enzyme clusters?
* **Working Dataset (`data/processed/clustering/curated_pet_clusters.csv`):** 634 sequences (balanced 50/50):
  * **317 Positives:** PAZy-verified PET-active enzymes (cutinases, PETases, $\alpha/\beta$-hydrolase lipases/esterases).
  * **317 Microbial Hard Negatives:** Reviewed UniProt Swiss-Prot **bacterial and fungal** carboxylic ester hydrolases (`EC 3.1.1.*`, `200–450` aa), with zero sequence or accession overlap with PAZy.
* **Evaluation Protocol:** 5-fold `StratifiedGroupKFold` over MMseqs2 clusters at **70%** (370 clusters), **50%** (240 clusters), and **30%** (153 clusters) sequence identity to prevent homology leakage and test generalization to unseen enzyme families.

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
1. **Global physicochemical properties:** GRAVY (hydrophobicity), pI, aromaticity, instability index, net charge at pH 7.0, and predicted secondary structure fractions (`Bio.SeqUtils.ProtParam`).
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
  * `SVC` (RBF kernel, `probability=True`): maximum-margin non-linear classifier, good middle ground between linear and tree models.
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
6. **Eliminating Taxonomic/Length Shortcut in Negatives:** Initial `Layer -1` evaluation gave `MCC = 0.9744` at 30% identity, but control baselines exposed a shortcut (`length-only` MCC `0.447`, `AAC-only` MCC `0.885`) caused by eukaryotic esterases. Restricted UniProt negatives to **Bacteria (`taxonomy_id:2`) and Fungi (`taxonomy_id:4751`)** within `200–450` aa and re-clustered. Controls at 30% dropped to `length-only` MCC `0.086–0.140` and `AAC-only` MCC `0.538–0.674`, confirming shortcut removal.

---

## 8. Next Steps

1. Re-extract frozen ESM-2 (`Layer -1`) embeddings in Colab for the updated microbial-negative `curated_pet_clusters.csv`.
2. Implement Tier 1 biological features in `src/features.py` (with Biology team input).
3. Run the full $2 \times 3$ evaluation grid in `03_model_evaluation.ipynb` with `StratifiedGroupKFold` inside `Pipeline` objects.
4. Report **MCC**, **PR-AUC**, and **ROC-AUC** per threshold and the performance drop from 70% $\rightarrow$ 50% $\rightarrow$ 30%.
5. Add ablations, biological sanity checks, and document limitations.
