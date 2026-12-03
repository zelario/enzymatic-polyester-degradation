# Enzymatic Degradation of Polyesters

> *"How accurately can sequence-based models predict enzymatic PET degradation across remote homology enzyme clusters?"*

## Notebooks

1. `notebooks/00_scope_exploration.ipynb` — Exploratory analysis of the PAZy snapshot and baseline scope.
2. `notebooks/01_data_curation.ipynb` — Verified PET positives (PAZy) + harmonized UniProt Swiss-Prot `EC 3.1.1.*` negative controls.
3. `notebooks/02_homology_clustering.ipynb` — MMseqs2 sequence clustering at 70%, 50%, and 30% identity.
4. `notebooks/03_features_models.ipynb` — 142-feature biological representation, homology-split evaluation, and projected feature importance audit.
5. `notebooks/04_embeddings_trained_models.ipynb` — Frozen ESM-2 (650M) embedding evaluation across 70% → 50% → 30% homology splits.
6. `notebooks/05_model_comparison.ipynb` — Side-by-side comparison of manual features vs. ESM-2 embeddings and final model selection at 30% identity.
7. `notebooks/06_biological_interpretation.ipynb` — Error concordance, 30% mega-cluster fold shift, and false negative / false positive deep dive.
8. `notebooks/07_external_generalization.ipynb` — External specificity stress test on 1,430 unseen UniProt Swiss-Prot enzymes (`< 30%` identity).
9. `notebooks/08_cross_polymer_zeroshot.ipynb` — Cross-polymer zero-shot generalization on 91 held-out PAZy non-PET polyester and polyurethane enzymes.
10. `notebooks/helpers/esm2_embeddings.ipynb` — Standalone Colab/GPU helper for extracting frozen ESM-2 embeddings.

## Running

- **Google Colab:** Open the desired notebook from GitHub in [Google Colab](https://colab.research.google.com/).
- **Locally:**
  ```bash
  pip install biopython scikit-learn pandas numpy matplotlib seaborn
  jupyter lab
  ```

## Docs

- [Notebook & Experiment Log](docs/NOTEBOOK.md)
- [Biological Questions](docs/BIO_QUESTIONS.md)
- [Agents & Architecture Guide](AGENTS.md)
