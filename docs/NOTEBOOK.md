# Checkpoint 2: Homology Evaluation, Feature Engineering & Progress Log

**Course:** Introduction to Bioinformatics (2026/27)  
**Topic:** Enzymatic Degradation of Polyesters  
**Research Question:** *"How accurately can sequence-based models predict enzymatic PET degradation across remote homology enzyme clusters?"*

---

## 1. Dataset & Homology-Reduced Setup

- **Input:** `data/processed/dataset/curated_pet_dataset.csv` (**634 unique sequences**).
  - **Positives (317):** Verified PET-degrading enzymes from PAZy (`reported_on_pet == 1`), harmonized (`176–770 aa`, initial `M` stripped). The 168 PAZy enzymes annotated only on other plastics are excluded rather than falsely labeled `0`.
  - **Negative Controls (317):** Reviewed microbial carboxylic ester hydrolases (`EC 3.1.1.*`, `NOT ec:3.1.1.101`, `176–770 aa`) from UniProt Swiss-Prot, excluding PAZy overlaps and `>= 70%` identity PAZy homologs, and stratified jointly by taxonomic domain (`Bacteria`/`Fungi`), 50-aa length bin, and secretion (`is_secreted`).
- **Clustering (MMseqs2):** Sequences clustered at **70%** (373 groups), **50%** (253 groups), and **30%** (152 groups) sequence identity (`--cov-mode 0`, coverage `0.8`).
- **Evaluation:** 5-fold `StratifiedGroupKFold` grouped by `cluster_id_*` (Train + Test only, fixed hyperparameters, scaling fitted inside each training fold).

---

## 2. Manual Biological Features (`src/features.py`)

A **634 × 142** sequence-only feature matrix (no missing or nonfinite values):

| Feature Family | Columns | Description |
| :--- | ---: | :--- |
| Sequence length | 1 | Full sequence length |
| Global amino acid composition (AAC) | 20 | Standard residue frequencies |
| Physicochemical properties | 12 | GRAVY, aromaticity, pI, charge at pH 7, instability, secondary-structure propensities, IVYWREL, Arg/(Arg+Lys), Pro, Gly |
| Regional composition | 60 | Separate N-terminal, core, and C-terminal composition (up to 60 aa each) |
| Cysteine patterns | 7 | Counts, parity, terminal enrichment, pair presence, spacing, relative position |
| Motif-window summaries | 6 | `GxSxG` candidate counts, averaged position, distance, aromaticity, hydrophobicity ($\pm 10$ aa) |
| Reduced-alphabet dipeptides | 36 | Directed pair frequencies over 6 biochemical groups |

---

## 3. Evaluation Results (30% Identity, Seed 42)

Unweighted means across 5 `StratifiedGroupKFold` test folds:

**Manual Biological Features (`PCA=30`, `notebooks/03_features_models.ipynb`):**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** *(selected)* | 0.8389 | 0.7424 | 0.7304 | 0.7256 | 0.8394 |
| **Histogram Gradient Boosting** | 0.8238 | 0.8528 | 0.5789 | 0.6769 | 0.8432 |
| **SVM (RBF)** | 0.8712 | 0.8917 | 0.6165 | 0.6858 | 0.8694 |

**Frozen ESM-2 Embeddings (`PCA=50`, `notebooks/04_embeddings_trained_models.ipynb`):**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | 0.8652 | 0.8614 | 0.7296 | 0.7855 | 0.9203 |
| **Histogram Gradient Boosting** | 0.8821 | 0.9003 | 0.6776 | 0.7495 | 0.9154 |
| **SVM (RBF)** *(selected)* | 0.9049 | 0.9504 | 0.7124 | 0.7850 | 0.9453 |

---

## 4. Key Limitations & Diagnostic Findings (Defense Reference)

1. **30% Mega-Cluster Fold Imbalance:**
   - The largest 30% cluster (`cluster_id_30 == 65`) contains **158 sequences (157 positives)** and is assigned to **Fold 1**, causing high fold-to-fold variance when held out.
2. **Database Source & Processing Confounding (Resolved):**
   - Initial `M` stripping, `176–770 aa` harmonization, `>= 70%` PAZy homolog exclusion, and `(taxonomic_domain, 50-aa length_bin, is_secreted)` stratification in `01_data_curation.ipynb` removed the `M`-start and length-range shortcuts (`sequence_length` ranks **31/142** in projected feature importance).
3. **Putative Negative Controls:**
   - UniProt `EC 3.1.1.*` controls are *putative biological negative controls* (absent from PAZy), not experimentally disproved in wet-lab PET assays.

---

## 5. Chronological Log of Decisions & Problems Encountered

- **2026-11-28 — Scope & Curation (`00_scope_exploration.ipynb`, `01_data_curation.ipynb`):**
  - Narrowed primary training to **PET** (317 positives) because other PAZy substrates lack sample size for multi-fold homology splits.
  - Excluded the 168 non-PET PAZy entries (`reported_on_pet = 0` means not reported, not inactive) and added 317 UniProt Swiss-Prot `EC 3.1.1.*` microbial esterases as biological hard negatives.
- **2026-11-29 — Biological Features & Audit (`7df3da4`, `87aea11`):**
  - Implemented the 142-feature biological matrix in `src/features.py` and evaluated LR, HGB, and SVM in `notebooks/03_features_models.ipynb`.
  - Audited overfitting, leakage, and shortcuts: confirmed **no preprocessing leakage** (scaling/PCA fitted inside training folds) and ruled out a dominant 30-aa N-terminal shortcut, while identifying the 30% mega-cluster fold imbalance and PAZy/UniProt source confounding.
- **2026-11-30 — Simplification, Clustering Visuals & Source Confounding:**
  1. **Train + Test Only:** Removed the separate audit notebook (`05_model_audit.ipynb`), test bloat, and training-score outputs; kept fixed hyperparameters and 5-fold `StratifiedGroupKFold` train/test evaluation in `notebooks/03_features_models.ipynb` and `src/models.py`.
  2. **Clustering Composition Visualizations (`notebooks/02_homology_clustering.ipynb`):** Added `plot_top_clusters_composition` in `src/visualizations.py` to plot stacked bar charts of PET positives vs. negative controls in the largest clusters across 70%, 50%, and 30% identity, making the 30% mega-cluster visually explicit.
  3. **Accepted Limitations:** Kept `cluster_id_30` groups intact (no cluster splitting) and accepted UniProt `EC 3.1.1.*` as *putative biological negative controls*.
  4. **Database Source Confounding Mitigation Options:** Documented the `95/317` vs `3/317` missing-`M` and `30/317` length-range discrepancy. Two mitigation paths: **(A)** document as a source/processing limitation (and optionally test stripping N-terminal `M`), or **(B)** fetch canonical UniProt sequences for the **126 / 317** positives that have a `uniprot_accession` (191 lack a `uniprot_accession`).
- **2026-12-01 — Negative Control Harmonization, Model Selection & Feature Audit (`01`, `03`–`06`):**
  - Harmonized all curated sequences (`176–770 aa`, initial `M` stripped), excluded `>= 70%` identity PAZy homologs, and stratified UniProt negatives by `(taxonomic_domain, 50-aa length_bin, is_secreted)`.
  - Selected two final models at 30% identity: **Logistic Regression (`PCA=30`)** for manual features and **SVM RBF (`PCA=50`, `decision_function`, without `probability=True`)** for ESM-2 embeddings.
  - Moved projected biological feature importance (`pca.components_.T @ lr.coef_[0]`) to the end of `03_features_models.ipynb` (`sequence_length` ranks `31/142`, confirming no length shortcut).
- **2026-12-03 — External Specificity & Cross-Polymer Zero-Shot (`07_external_generalization.ipynb`, `08_cross_polymer_zeroshot.ipynb`):**
  - Generated `uniprot_external_screening.csv` (1,430 unseen Swiss-Prot enzymes with strict Python EC validation and `< 30%` ID to PET training) and `pazy_non_pet_zeroshot.csv` (168 held-out PAZy non-PET enzymes), with ESM-2 embeddings verified by `protein_id` order.
  - Split external evaluation into `07_external_generalization.ipynb` (specificity stress test) and `08_cross_polymer_zeroshot.ipynb` (cross-polymer zero-shot), keeping native score scales (`features_score` in `[0, 1]`, `embeddings_score` in `(-∞, +∞)`) with consistent column order.
  - **Part 1 (`07`):** ESM-2 SVM achieved **0.00% FPR** on Unseen Microbial Esterases (`0/102`) and Non-Hydrolases (`0/475`), **0.60%** on Other Microbial Hydrolases (`3/497`), and **1.97%** on Eukaryotic Esterases (`7/356`), outperforming Manual Features LR (`4.00%`–`9.86%`). Top ESM-2 external hit (`Q9LE89`, *Chenopodium album* chlorophyllase) is a structurally homologous α/β-hydrolase.
  - **Part 2 (`08`):** Zero-shot positive prediction rates across 3 polymer groups (91 PAZy non-PET enzymes) followed a clean chemical gradient for ESM-2 SVM: **Aromatic / Semi-Aromatic Polyesters 36.36%** (`4/11`) → **Aliphatic Polyesters 18.60%** (`8/43`) → **Polyurethanes 0.00%** (`0/37`).

---

## 6. Next Steps

- [x] Resolved PAZy/UniProt `M`-start discrepancy and length-range confounding via harmonization and stratified sampling in `01_data_curation.ipynb`.
- [x] Run `03_features_models.ipynb`, `04_embeddings_trained_models.ipynb`, `05_model_comparison.ipynb`, and `06_biological_interpretation.ipynb` on the harmonized dataset.
- [x] Generate external screening (`uniprot_external_screening.csv`) and PAZy non-PET zero-shot (`pazy_non_pet_zeroshot.csv`) datasets in `data/processed/external/`.
- [x] Extract ESM-2 embeddings for both external CSVs in Colab (`notebooks/helpers/esm2_embeddings.ipynb`).
- [x] Build and run `notebooks/07_external_generalization.ipynb` (external specificity stress test) and `notebooks/08_cross_polymer_zeroshot.ipynb` (cross-polymer zero-shot).
