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

We held out entire MMseqs2 sequence clusters in each fold. The table shows five-fold means for the two exported models and the highest-F1 model at 30% identity. See the complete results for [biochemical descriptors](data/processed/results/features_cv_results.csv) and [ESM-2](data/processed/results/embeddings_cv_results.csv).

| Representation & Model | F1 | ROC-AUC | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| ESM-2 + RBF SVM (PCA=50) | 0.7713 | **0.9418** | **0.9523** | 0.6958 |
| ESM-2 + Logistic Regression (PCA=50) | **0.7815** | 0.9147 | 0.8508 | **0.7399** |
| Biochemical Features + Logistic Regression (PCA=30) | 0.7130 | 0.8667 | 0.7432 | 0.7089 |

We selected the ESM-2 SVM for its ROC-AUC and precision. ESM-2 logistic regression achieved the highest F1, while logistic regression on biochemical descriptors also had slightly higher recall than the selected SVM.

![Model comparison at 30% sequence identity](visualizations/05_comparison_roc_auc_30pct.png)

### External Specificity & Cross-Polymer Transfer

Refitted on the full 634-sequence corpus without threshold tuning:

- **External screening.** The ESM-2 SVM flagged **10/1,430 (0.7%)** Swiss-Prot enzymes and the biochemical model flagged **87/1,430 (6.1%)**. These rates estimate false positives only if the screened enzymes are inactive on PET.
- **Cross-polymer zero-shot transfer.** Among 91 PAZy enzymes with activity reported on other polymers, the SVM flagged **4/11 (36.4%)** in the aromatic or semi-aromatic polyester group, **8/43 (18.6%)** in the aliphatic polyester group and **0/37** in the polyurethane group. Sequence similarity to PET training positives also varies across these groups.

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

1. [notebooks/01_data_curation.ipynb](notebooks/01_data_curation.ipynb): 317 verified PAZy PET positives + 317 putative negative controls from UniProt Swiss-Prot `EC 3.1.1.*` (50/50 balance).
2. [notebooks/02_homology_clustering.ipynb](notebooks/02_homology_clustering.ipynb): MMseqs2 sequence clustering at 70%, 50%, and 30% identity.
3. [notebooks/03_features_models.ipynb](notebooks/03_features_models.ipynb): 86-feature biological representation, homology-split evaluation, three-block feature ablation, and projected feature importance audit.
4. [notebooks/04_embeddings_models.ipynb](notebooks/04_embeddings_models.ipynb): Frozen ESM-2 (650M) embedding evaluation across 70%, 50%, and 30% homology splits.
5. [notebooks/05_model_comparison.ipynb](notebooks/05_model_comparison.ipynb): Side-by-side comparison of manual features vs. ESM-2 embeddings, final model selection at 30% identity, and model export to `models/`.
6. [notebooks/06_biological_interpretation.ipynb](notebooks/06_biological_interpretation.ipynb): Error concordance, 30% mega-cluster fold shift, and false negative / false positive deep dive.
7. [notebooks/07_external_generalization.ipynb](notebooks/07_external_generalization.ipynb): Screening of 1,430 UniProt Swiss-Prot enzymes after MMseqs2 filtering and model agreement analysis.
8. [notebooks/08_cross_polymer_zeroshot.ipynb](notebooks/08_cross_polymer_zeroshot.ipynb): Cross-polymer zero-shot generalization on 91 held-out PAZy non-PET polyester and polyurethane enzymes.
9. [notebooks/helpers/esm2_embeddings.ipynb](notebooks/helpers/esm2_embeddings.ipynb): Standalone Colab/GPU helper for extracting frozen ESM-2 embeddings.

## Run locally

Use Python 3.13 and a separate clone for reruns. Notebook 05 overwrites the exported models. Only load joblib files from trusted sources.

```bash
git clone https://github.com/zelario/enzymatic-polyester-degradation.git
cd enzymatic-polyester-degradation
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

On Windows PowerShell, use `py -3.13 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for creation and activation.

Run 07 and 08 first to evaluate the archived models. Run 03–06 in order to repeat the benchmark and refit the pipelines. These steps use the included embeddings and require no GPU. Rebuilding inputs with 01–02 requires [MMseqs2](https://github.com/soedinglab/MMseqs2) on PATH. See [reproduction limits](data/README.md#reproduction-limits) before regenerating inputs.

## Google Colab

Open any notebook from GitHub in [Google Colab](https://colab.research.google.com/) and run this setup cell before the first import:
  ```python
  !git clone https://github.com/zelario/enzymatic-polyester-degradation.git
  %cd /content/enzymatic-polyester-degradation
  %pip install -q -r requirements.txt
  ```

## Authors

Afonso Carvalho, Francisca Freixo, José Amado, Manel Carvalho, Matilde Oliveira  
Faculty of Sciences and Technology, University of Coimbra, Portugal

## License

The [MIT License](LICENSE) covers the project code. UniProtKB and PAZy have separate terms. See [data attribution and reuse](data/README.md#attribution-and-redistribution) for the PAZy citation, the historical license record and the outstanding question about redistribution of the API snapshot.
