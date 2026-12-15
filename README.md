# Sequence-Based Prediction of Enzymatic PET Degradation

> *"How accurately can sequence-based models predict enzymatic PET degradation across remote homology enzyme clusters?"*

**[Read the Paper (PDF)](Enzymatic_PET_Degradation_Paper.pdf)** · [Data Sources & Reuse](data/README.md)

## Overview

Screening environmental hydrolases for polyethylene terephthalate (PET) degradation in the lab is slow, and newly sequenced candidates often share less than 30% sequence identity with known PETases.

This project benchmarks two sequence-based representations under strict **30% sequence identity** clustering (MMseqs2 + 5-fold Stratified Group K-Fold, with 70% and 50% splits as homology-decay baselines):

- **Handcrafted biochemical descriptors (86 features):** amino acid composition, physicochemical properties, structural propensity, and catalytic/surface descriptors.
- **Frozen protein language model embeddings (1,280 dimensions):** mean-pooled representations from `ESM-2 (650M)`.

Both representations are trained with the same three classifiers (Logistic Regression, Histogram Gradient Boosting, and RBF SVM) on a balanced, source-harmonized corpus of **634 unique sequences**: 317 experimentally verified PET-degrading enzymes from [PAZy](https://pazy.eu/) and 317 putative negative microbial carboxylic ester hydrolases (`EC 3.1.1.*`) from UniProt Swiss-Prot.

## Key Results (30% Remote Homology)

Under the strict 30% identity split, where test sequences belong to unseen enzyme families, frozen ESM-2 embeddings outperform handcrafted descriptors across all ranking and precision metrics (both representations degrade from 70% and 50% down to 30%):

| Representation & Model | F1 | ROC-AUC | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **ESM-2 (650M) + RBF SVM (PCA=50)** | **0.771** | **0.942** | **0.952** | 0.696 |
| Biochemical Features (86) + LR (PCA=30) | 0.713 | 0.867 | 0.743 | **0.709** |

![Model comparison at 30% sequence identity](visualizations/05_comparison_roc_auc_30pct.png)

### External Specificity & Cross-Polymer Transfer

Refitted on the full 634-sequence corpus without threshold tuning:

- **External specificity (1,430 unseen Swiss-Prot enzymes, `< 30%` identity):** ESM-2 SVM keeps the false positive rate to **0.7% (10/1,430)** compared with **6.1% (87/1,430)** for manual features, with **0%** false calls on unseen microbial esterases and non-hydrolases.
- **Cross-polymer zero-shot transfer (91 held-out PAZy non-PET enzymes):** ESM-2 SVM positive rates track chemical similarity to PET, dropping from **36.4%** on aromatic and semi-aromatic polyesters to **18.6%** on aliphatic polyesters and **0%** on polyurethanes.

We recommend frozen ESM-2 embeddings with an RBF SVM as the primary screening filter, paired with Logistic Regression on biochemical descriptors when feature-level attribution is needed.

![Cross-polymer zero-shot transfer](visualizations/08_cross_polymer_zeroshot_recall.png)

### Limitations

Sequence clusters approximate homology and do not strictly define enzyme families. One 30% cluster contains 157 of the 317 positives, making fold scores sensitive to cluster distribution. Negative controls rely on putative annotations and artificial 1:1 balance, so external and zero-shot calls identify candidates for experimental validation rather than proving activity or substrate specificity.

## Repository Structure

```text
.
├── Enzymatic_PET_Degradation_Paper.pdf   # Final 10-page paper
├── notebooks/                            # End-to-end numbered analysis pipeline (01 to 08)
│   └── helpers/esm2_embeddings.ipynb     # Standalone Colab/GPU ESM-2 extraction helper
├── src/                                  # Reusable pipeline modules (data, clustering, features, models, visualizations)
├── data/
│   ├── README.md                         # Data provenance, reuse terms, and rebuild guide
│   ├── raw/                              # Raw PAZy JSON and UniProt TSV sources
│   └── processed/                        # Curated datasets, frozen ESM-2 embeddings, CV results, external sets
├── models/                               # Exported final models (.joblib)
├── visualizations/                       # All 16 publication figures (.png)
├── requirements.txt
└── LICENSE
```

## Pipeline Notebooks

1. `notebooks/01_data_curation.ipynb`: 317 verified PAZy PET positives + 317 harmonized, stratified UniProt Swiss-Prot `EC 3.1.1.*` negative controls (50/50 balance).
2. `notebooks/02_homology_clustering.ipynb`: MMseqs2 sequence clustering at 70%, 50%, and 30% identity.
3. `notebooks/03_features_models.ipynb`: 86-feature biological representation, homology-split evaluation, three-block feature ablation, and projected feature importance audit.
4. `notebooks/04_embeddings_models.ipynb`: Frozen ESM-2 (650M) embedding evaluation across 70%, 50%, and 30% homology splits.
5. `notebooks/05_model_comparison.ipynb`: Side-by-side comparison of manual features vs. ESM-2 embeddings, final model selection at 30% identity, and model export to `models/`.
6. `notebooks/06_biological_interpretation.ipynb`: Error concordance, 30% mega-cluster fold shift, and false negative / false positive deep dive.
7. `notebooks/07_external_generalization.ipynb`: External specificity stress test on 1,430 unseen UniProt Swiss-Prot enzymes (`< 30%` identity) and model agreement analysis.
8. `notebooks/08_cross_polymer_zeroshot.ipynb`: Cross-polymer zero-shot generalization on 91 held-out PAZy non-PET polyester and polyurethane enzymes.
9. `notebooks/helpers/esm2_embeddings.ipynb`: Standalone Colab/GPU helper for extracting frozen ESM-2 embeddings.

## Running

- **Google Colab:** Open any notebook from GitHub in [Google Colab](https://colab.research.google.com/) and run this setup cell before the first import:
  ```python
  !git clone https://github.com/zelario/enzymatic-polyester-degradation.git
  %cd /content/enzymatic-polyester-degradation
  %pip install -q -r requirements.txt
  ```
- **Locally:**
  ```bash
  pip install -r requirements.txt
  jupyter lab
  ```
  Pre-computed datasets, ESM-2 embeddings, and exported models are tracked in the repository, so notebooks `03` through `08` run out of the box without a GPU or MMseqs2. Re-running data curation or homology clustering from scratch (`01` and `02`) requires [MMseqs2](https://github.com/soedinglab/MMseqs2) (`mmseqs`) on `PATH`.

## Authors

Afonso Carvalho, Francisca Freixo, José Amado, Manel Carvalho, Matilde Oliveira  
Faculty of Sciences and Technology, University of Coimbra, Portugal

## License

Code is released under the [MIT License](LICENSE). See [data/README.md](data/README.md) for source data attribution and reuse terms (UniProt CC BY 4.0 and PAZy citation).
