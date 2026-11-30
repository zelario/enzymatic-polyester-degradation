# Checkpoint 2: Homology Evaluation, Feature Engineering & Progress Log

**Course:** Introduction to Bioinformatics (2026/27)  
**Topic:** Enzymatic Degradation of Polyesters  
**Research Question:** *"How accurately can sequence-based models predict enzymatic PET degradation across remote homology enzyme clusters?"*

---

## 1. Dataset & Homology-Reduced Setup

- **Input:** `data/processed/clustering/curated_pet_clusters.csv` (**634 unique sequences**).
  - **Positives (317):** Verified PET-degrading enzymes from PAZy (`reported_on_pet == 1`). The 168 PAZy enzymes annotated only on other plastics are excluded rather than falsely labeled `0`.
  - **Negative Controls (317):** Reviewed microbial carboxylic ester hydrolases (`EC 3.1.1.*`, `200–450 aa`, median `297 aa`) from UniProt Swiss-Prot, excluding PAZy overlaps.
- **Clustering (MMseqs2):** Sequences clustered at **70%** (370 groups), **50%** (240 groups), and **30%** (153 groups) sequence identity (`--cov-mode 0`, coverage `0.8`).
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

Unweighted means across 5 `StratifiedGroupKFold` test folds (`notebooks/03_features_models.ipynb`):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | 0.8142 | 0.7513 | 0.7884 | 0.7628 | 0.8508 |
| **Histogram Gradient Boosting** | 0.8389 | 0.7994 | 0.7306 | 0.7533 | 0.8767 |
| **SVM (RBF)** | 0.8836 | 0.9828 | 0.6775 | 0.7679 | 0.9172 |

All three models outperformed the AAC-only and length-only baselines.

---

## 4. Key Limitations & Diagnostic Findings (Defense Reference)

1. **30% Mega-Cluster Fold Imbalance:**
   - The largest 30% cluster contains **159 sequences (157 positives = 49.53% of all positives)**.
   - Keeping clusters intact under `StratifiedGroupKFold` forces validation folds to range from **31.52% to 71.69% positives**, causing high fold-to-fold variance (e.g., SVM F1 ranges from **0.5238 to 0.9782** across folds).
2. **Database Source & Processing Confounding:**
   - All positives come from PAZy and all negatives from UniProt (`EC 3.1.1.*`).
   - Direct inspection of `curated_pet_dataset.csv` shows **95 / 317** PAZy positives (~30%) do not start with `M` (mature/truncated sequences) vs. **3 / 317** UniProt negatives, and **30 / 317** positives fall outside `200–450 aa` vs. **0 / 317** negatives (`HHHHHH` tags: `0` in both). Models can exploit missing initial `M` or length extremes as database-origin shortcuts.
   - *Note on N-terminal shortcut:* Trimming the first 30 residues preserved LR/SVM performance (SVM F1 `0.7676` $\rightarrow$ `0.7694`), ruling out a dominant signal-peptide-only shortcut.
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

---

## 6. Next Steps

- [ ] Decide on Option A vs. Option B for the PAZy/UniProt `M`-start discrepancy.
- [ ] Run and verify `notebooks/04_embeddings_trained_models.ipynb` (ESM-2 embeddings) with sequence-order alignment checks.
- [ ] Populate final comparison tables (manual features vs. ESM-2 across 70%, 50%, 30% identity) and per-fold variance for the final report.
