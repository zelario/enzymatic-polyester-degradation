# Enzymatic Degradation of Polyesters

> *"How accurately can sequence-based models predict enzymatic PET degradation across remote homology enzyme clusters?"*

## Notebooks

1. `notebooks/01_data_curation.ipynb` — 317 verified PAZy PET positives + 317 harmonized, stratified UniProt Swiss-Prot `EC 3.1.1.*` negative controls (50/50 balance).
2. `notebooks/02_homology_clustering.ipynb` — MMseqs2 sequence clustering at 70%, 50%, and 30% identity.
3. `notebooks/03_features_models.ipynb` — 86-feature biological representation (Block 2), homology-split evaluation, three-block feature ablation, and projected feature importance audit.
4. `notebooks/04_embeddings_models.ipynb` — Frozen ESM-2 (650M) embedding evaluation across 70% → 50% → 30% homology splits.
5. `notebooks/05_model_comparison.ipynb` — Side-by-side comparison of manual features vs. ESM-2 embeddings, final model selection at 30% identity, and model export to `models/`.
6. `notebooks/06_biological_interpretation.ipynb` — Error concordance, 30% mega-cluster fold shift, and false negative / false positive deep dive.
7. `notebooks/07_external_generalization.ipynb` — External specificity stress test on 1,430 unseen UniProt Swiss-Prot enzymes (`< 30%` identity).
8. `notebooks/08_cross_polymer_zeroshot.ipynb` — Cross-polymer zero-shot generalization on 91 held-out PAZy non-PET polyester and polyurethane enzymes.
9. `notebooks/helpers/esm2_embeddings.ipynb` — Standalone Colab/GPU helper for extracting frozen ESM-2 embeddings.

Reusable pipeline modules live in `src/` (`data.py`, `clustering.py`, `features.py`, `models.py`, `visualizations.py`), pre-computed datasets and embeddings in `data/processed/`, exported models in `models/`, and figures in `visualizations/`.

## Running

- **Google Colab:** Open the desired notebook from GitHub in [Google Colab](https://colab.research.google.com/).
- **Locally:**
  ```bash
  pip install -r requirements.txt
  jupyter lab
  ```
  Note: Re-running data curation or homology clustering from scratch (`01_data_curation.ipynb` and `02_homology_clustering.ipynb`) also requires the external [MMseqs2](https://github.com/soedinglab/MMseqs2) binary (`mmseqs`) in `PATH`. Pre-computed datasets, embeddings, and models are already tracked for notebooks 03–08.

## Docs

- [Final Report (Paper)](docs/Enzymatic_PET_Degradation_Paper.pdf)
- [Biological Investigation (PT)](docs/Investigação%20Biológica.pdf)
