# Notebook & Experiment Log

**Course:** Introduction to Bioinformatics (2026/27)
**Topic:** Enzymatic Degradation of Polyesters
**Research Question:** *"How accurately can sequence-based models predict enzymatic PET degradation across remote homology enzyme clusters?"*

Every number here comes from running `notebooks/01` through `notebooks/08` in order with seed 42.

---

## 1. Dataset & Homology-Reduced Setup

- **Input:** `data/processed/dataset/curated_pet_dataset.csv` (**634 unique sequences**).
  - **Positives (317):** Verified PET-degrading enzymes from PAZy (`reported_on_pet == 1`), harmonized (`176–770 aa`, initial `M` stripped). The 168 PAZy enzymes annotated only on other plastics are excluded rather than falsely labeled `0`.
  - **Negative Controls (317):** Reviewed microbial carboxylic ester hydrolases (`EC 3.1.1.*`, `NOT ec:3.1.1.101`, `176–770 aa`) from UniProt Swiss-Prot, drawn from a pool of 719 candidates. 8 entries at `>= 70%` identity to a PAZy sequence were removed, and the remaining 317 were sampled stratified jointly by taxonomic domain (`Bacteria`/`Fungi`), 50-aa length bin, and secretion (**187 secreted**).
- **Class balance:** forced **50/50** (317 / 317). Accuracy and ROC-AUC are then read against a 0.50 baseline, and there is no class weight to tune.
- **Clustering (MMseqs2):** `--cov-mode 0`, coverage `0.8`.

| Identity | Clusters | Singletons | Largest cluster | Median size |
| :--- | ---: | ---: | ---: | ---: |
| 70% | 373 | 292 | 32 | 1 |
| 50% | 253 | 186 | 94 | 1 |
| 30% | 152 | 92 | 157 | 1 |

- **Evaluation:** 5-fold `StratifiedGroupKFold` grouped by `cluster_id_*`, fixed hyperparameters, no separate validation split. Scaling and PCA are fitted **inside each training fold** (`Pipeline`), so the held-out fold never touches preprocessing.

---

## 2. Manual Biological Features (`src/features.py`)

We built the descriptors in **three nested rounds (blocks)** and pruned them against the 30% split. The 20 global `composition_*` columns went first, since they are a weighted average of the regional profiles. The rest form the blocks compared in `03_features_models.ipynb`.

| Block | Features | Composition | PCA |
| :--- | ---: | :--- | :--- |
| Block 1 — Core markers | 26 | `sequence_length` (1) + `global_*` (12) + `cysteine_*` (7) + `motif_*` (6) | None |
| **Block 2 — Core + Regional (finalized)** | **86** | Block 1 (26) + N-terminal / core / C-terminal composition (60) | 30 |
| Block 3 — Full non-redundant | 122 | Block 2 (86) + reduced-alphabet dipeptides (36) | 30 |

`src/features.py` exports **Block 2 only** (`extract_biological_features` → 634 × 86, no missing or nonfinite values). The dipeptide function stays in the module so the ablation in `03` can rebuild Block 3.

| Feature Family | Columns | Description |
| :--- | ---: | :--- |
| Sequence length | 1 | Full sequence length |
| Physicochemical properties | 12 | GRAVY, aromaticity, pI, charge at pH 7, instability, secondary-structure propensities, IVYWREL, Arg/(Arg+Lys), Pro, Gly |
| Cysteine patterns | 7 | Counts, parity, terminal enrichment, pair presence, spacing, relative position |
| Motif-window summaries | 6 | `GxSxG` candidate counts, averaged position, distance, aromaticity, hydrophobicity (±10 aa) |
| Regional composition | 60 | Separate N-terminal, core, and C-terminal composition (up to 60 aa each) |

---

## 3. Evaluation Results (Seed 42)

Unweighted means across the 5 `StratifiedGroupKFold` test folds.

**Manual Biological Features — Block 2, 86 features, `PCA=30` (`notebooks/03_features_models.ipynb`):**

| Identity | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 70% | Logistic Regression | 0.8927 | 0.9109 | 0.8741 | 0.8908 | 0.9510 |
| 70% | Histogram Gradient Boosting | 0.8943 | 0.9261 | 0.8583 | 0.8901 | 0.9414 |
| 70% | SVM (RBF) | 0.9022 | 0.9578 | 0.8426 | 0.8957 | 0.9532 |
| 50% | Logistic Regression | 0.8796 | 0.8995 | 0.8339 | 0.8603 | 0.9382 |
| 50% | Histogram Gradient Boosting | 0.8587 | 0.9095 | 0.7720 | 0.8318 | 0.9153 |
| 50% | SVM (RBF) | 0.8914 | 0.9709 | 0.7899 | 0.8597 | 0.9410 |
| 30% | **Logistic Regression** *(selected)* | 0.8333 | 0.7432 | 0.7089 | 0.7130 | 0.8667 |
| 30% | Histogram Gradient Boosting | 0.7944 | 0.6887 | 0.5712 | 0.6128 | 0.8105 |
| 30% | SVM (RBF) | 0.8514 | 0.9252 | 0.5820 | 0.6501 | 0.8655 |

**Frozen ESM-2 (650M) Embeddings — `PCA=50` (`notebooks/04_embeddings_trained_models.ipynb`):**

| Identity | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 70% | Logistic Regression | 0.9243 | 0.9276 | 0.9213 | 0.9243 | 0.9744 |
| 70% | Histogram Gradient Boosting | 0.9101 | 0.9557 | 0.8613 | 0.9054 | 0.9676 |
| 70% | SVM (RBF) | 0.9385 | 0.9762 | 0.8993 | 0.9359 | 0.9813 |
| 50% | Logistic Regression | 0.8691 | 0.8990 | 0.8171 | 0.8535 | 0.9655 |
| 50% | Histogram Gradient Boosting | 0.9217 | 0.9819 | 0.8505 | 0.9054 | 0.9708 |
| 50% | SVM (RBF) | 0.9296 | 0.9847 | 0.8621 | 0.9150 | 0.9827 |
| 30% | Logistic Regression | 0.8511 | 0.8508 | 0.7399 | 0.7815 | 0.9147 |
| 30% | Histogram Gradient Boosting | 0.8930 | 0.9491 | 0.6871 | 0.7637 | 0.9400 |
| 30% | **SVM (RBF)** *(selected)* | 0.8979 | 0.9523 | 0.6958 | 0.7713 | 0.9418 |

**Feature-block ablation at 30% identity (`03_features_models.ipynb`, mean over the 3 classifiers):**

| Block | Mean F1 | Mean ROC-AUC | Combined |
| :--- | ---: | ---: | ---: |
| Block 3 — 122 features | 0.6759 | 0.8459 | 0.7609 |
| **Block 2 — 86 features** *(retained)* | 0.6586 | 0.8476 | 0.7531 |
| Block 1 — 26 features | 0.5661 | 0.7970 | 0.6816 |

Block 1 to Block 2 is where the gain is (+0.0715 combined): the regional N/core/C composition carries most of the signal. Block 2 to Block 3 adds +0.0078 and loses mean ROC-AUC, which is inside the fold-to-fold noise of this benchmark. We dropped the 36 reduced-alphabet dipeptides for parsimony and for lack of PETase-specific support in the literature, not because they measurably hurt.

---

## 4. Biological Interpretation (30% Identity, `06_biological_interpretation.ipynb`)

- **Out-of-fold error concordance:** 527 enzymes correct under both models, 59 only ESM-2 SVM, 19 only features LR, 29 wrong under both.
- **Projected feature importance (LR weights back-projected through PCA):** the top drivers are regional composition terms (`n_terminal_composition_L`, `core_composition_C`, `n_terminal_composition_G/T/Y`), `motif_mean_serine_relative_position` and `cysteine_count`. **`sequence_length` ranks 47/86**, so length is not acting as a shortcut.
- **False negatives:** 28 PETases are missed by both models, concentrated in archaeal / metagenomic entries (`PET46`, `204`, `211`) and in enzymes whose PET activity is secondary to another reported substrate.
- **False positives:** the ESM-2 SVM produces 6 out-of-fold false positives. The top one (`Q9WYH1`, *Thermotoga maritima* esterase EstD) is a thermostable α/β-hydrolase, so it may be an annotation gap rather than an error.

---

## 5. External Validation

**Specificity stress test — 1,430 unseen Swiss-Prot enzymes at `< 30%` identity to training (`07_external_generalization.ipynb`):**

| Cohort | n | Features LR FP | Features FPR | ESM-2 SVM FP | ESM-2 FPR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Unseen Microbial Esterases (`EC 3.1.1.*`) | 102 | 13 | 12.75% | 0 | 0.00% |
| Other Microbial Hydrolases (`EC 3.*` excl. `3.1.1.*`) | 497 | 36 | 7.24% | 3 | 0.60% |
| Eukaryotic Esterases (`EC 3.1.1.*`) | 356 | 14 | 3.93% | 7 | 1.97% |
| Non-Hydrolase Enzymes (`EC 1,2,4,5,6`) | 475 | 24 | 5.05% | 0 | 0.00% |

The ESM-2 SVM's highest external score is `Q9LE89` (*Chenopodium album* chlorophyllase), an α/β-hydrolase that cleaves a hydrophobic ester bond. The features LR puts ubiquitin ligases and RNA helicases at the top of its ranking instead, which says its score is not reading catalytic architecture.

**Cross-polymer zero-shot — 91 held-out PAZy non-PET enzymes (`08_cross_polymer_zeroshot.ipynb`):**

| Polymer group | n | Mean max. ID to PET train | Features LR rate | ESM-2 SVM rate |
| :--- | ---: | ---: | ---: | ---: |
| Aromatic / Semi-Aromatic Polyesters | 11 | 54.21% | 36.36% (4/11) | 36.36% (4/11) |
| Aliphatic Polyesters | 43 | 17.44% | 13.95% (6/43) | 18.60% (8/43) |
| Polyurethanes (PUR) | 37 | 1.97% | 10.81% (4/37) | 0.00% (0/37) |

The ESM-2 SVM follows the chemistry (aromatic 36.36%, aliphatic 18.60%, PUR 0.00%). The features LR breaks the ordering by calling 4 of the 37 polyurethanases PET-like.

---

## 6. Key Limitations

1. **30% mega-cluster fold imbalance.** The largest 30% cluster (`cluster_id_30 == 69`) holds **157 sequences, all 157 of them PET positives** (49.5% of all positives), and `StratifiedGroupKFold` sends it entirely to **Fold 1**. Fold 1 therefore tests on 222 sequences at a 71.6% positive rate and scores F1 0.9500 (features) / 0.9937 (embeddings), while Fold 3 tests on 90 sequences at a 28.9% positive rate and scores 0.3684 / 0.4242. The reported 30% means average both regimes. We did not split the cluster, because splitting it would put near-identical sequences on both sides of a fold, which is the leakage the grouping is there to stop.
2. **Putative negative controls.** The UniProt `EC 3.1.1.*` controls are *putative* negatives (absent from PAZy), not enzymes disproved on PET in the lab. Some may be PET-active cutinases that nobody has assayed, so the false positive rates we report are an upper bound.
3. **Whole sequences, signal peptides included.** No signal-peptide prediction is applied; secretion is handled by stratifying the negatives on `is_secreted` so the first 60 residues cannot act as a secreted-vs-intracellular shortcut.
4. **Recall is the weak metric.** At 30% identity both selected models sit near 0.70 recall, so PETases from families unlike anything in training are still missed.

---

## 7. Chronological Log of Decisions & Problems Encountered

- **2026-11-28 — Scope & curation (`01_data_curation.ipynb`):**
  - Narrowed primary training to **PET** (317 positives) because other PAZy substrates lack sample size for multi-fold homology splits.
  - Excluded the 168 non-PET PAZy entries (`reported_on_pet = 0` means *not reported*, not *inactive*) and used UniProt Swiss-Prot `EC 3.1.1.*` microbial esterases as hard negatives rather than random proteins. Both classes then share the fold, the catalytic triad and the `GxSxG` motif, so none of those can separate them.
- **2026-11-29 — Biological features & audit:**
  - Implemented the biological feature matrix in `src/features.py` and evaluated LR, HGB and SVM in `03_features_models.ipynb`.
  - Audited overfitting, leakage and shortcuts: confirmed **no preprocessing leakage** (scaling and PCA fitted inside the training folds) and ruled out a dominant 30-aa N-terminal shortcut, while identifying the 30% mega-cluster fold imbalance and the PAZy/UniProt source confounding.
- **2026-11-30 — Simplification, clustering visuals & source confounding:**
  1. **Train + test only:** removed the separate audit notebook and all training-score output; kept fixed hyperparameters and 5-fold `StratifiedGroupKFold`.
  2. **Clustering composition visuals:** added `plot_top_clusters_composition` in `src/visualizations.py` to make the 30% mega-cluster visually explicit.
  3. **Accepted limitations:** kept `cluster_id_30` groups intact (no cluster splitting) and accepted UniProt `EC 3.1.1.*` as *putative* negative controls.
  4. **Source confounding:** documented the `95/317` vs `3/317` missing-`M` and `30/317` length-range discrepancy between PAZy and UniProt.
- **2026-12-01 — Negative-control harmonization & model selection:**
  - Harmonized all curated sequences (`176–770 aa`, initial `M` stripped), excluded `>= 70%` identity PAZy homologs, and stratified the UniProt negatives by `(taxonomic_domain, 50-aa length_bin, is_secreted)`. Without this step a model can separate PAZy from UniProt on the `M`-start, the length range or secretion alone, none of which has anything to do with catalysis.
  - Selected the two final models at 30% identity: **Logistic Regression (`PCA=30`)** on manual features and **SVM RBF (`PCA=50`, `decision_function`, no `probability=True`)** on ESM-2 embeddings.
- **2026-12-03 — External specificity, cross-polymer zero-shot & feature pruning:**
  - Generated `uniprot_external_screening.csv` (1,430 unseen Swiss-Prot enzymes, strict Python EC validation, `< 30%` identity to PET training) and `pazy_non_pet_zeroshot.csv` (168 held-out PAZy non-PET enzymes, 91 of them in the 3 analysed polymer groups), with ESM-2 embeddings verified by `protein_id` order.
  - Split external evaluation into `07` (specificity) and `08` (cross-polymer zero-shot), keeping native score scales (`features_score` in `[0, 1]`, `embeddings_score` in `(-∞, +∞)`).
  - **Pruned the feature set from 142 to 86 (Block 2)** after the three-block ablation: dropped the 20 global AAC columns (redundant with the regional profiles) and the 36 reduced-alphabet dipeptides (gain within noise, no PETase-specific support in the literature). `docs/BIO_QUESTIONS.md` §2 holds the literature justification for what was kept.
  - Re-ran `01` → `08` end to end on the pruned feature set and regenerated every figure in `visualizations/`.
