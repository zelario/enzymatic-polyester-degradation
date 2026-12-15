# Sequence-Based Prediction of Enzymatic PET Degradation

**How well can amino acid sequences predict PET-degrading activity in enzymes from unseen sequence clusters?**

Enzymatic recycling could help recover materials from polyethylene terephthalate (PET) waste. Testing every candidate in the lab is costly. We compare two ways to prioritize enzymes for experiments, using only their sequences.

[Read the paper (PDF)](Enzymatic_PET_Degradation_Paper.pdf) · [Data sources and reuse](data/README.md) · [Saved metrics](data/processed/results/)

## Study design

The benchmark pairs 317 PAZy enzymes with reported PET activity and 317 putative negative controls from UniProtKB/Swiss-Prot (microbial esterases, EC 3.1.1.*). The 634 unique sequences were harmonized across sources and clustered with MMseqs2 at 70%, 50% and 30% identity with 80% coverage.

We evaluated logistic regression (LR), histogram gradient boosting and an RBF support vector machine (SVM) on **86 handcrafted biochemical descriptors** and **1,280 frozen ESM-2 features** (650M parameters, mean over residues). Each five-fold stratified split keeps whole clusters together. Scaling and PCA are fitted inside each training fold, with 30 components for descriptors and 50 for embeddings.

## Results

Mean scores across folds from the archived [descriptor](data/processed/results/features_cv_results.csv) and [embedding](data/processed/results/embeddings_cv_results.csv) tables.

| Representation and classifier | F1 at 70% | F1 at 50% | F1 at 30% | ROC-AUC at 30% | Precision at 30% | Recall at 30% |
|---|---:|---:|---:|---:|---:|---:|
| Descriptors + LR | 0.8908 | 0.8603 | 0.7130 | 0.8667 | 0.7432 | 0.7089 |
| ESM-2 + LR | 0.9243 | 0.8535 | **0.7815** | 0.9147 | 0.8508 | **0.7399** |
| ESM-2 + RBF SVM | **0.9359** | **0.9150** | 0.7713 | **0.9418** | **0.9523** | 0.6958 |

At 30%, we selected the ESM-2 SVM for ranking and precision. ESM-2 LR achieved the highest F1. Descriptor LR gave slightly higher recall than the selected SVM and supports feature-level interpretation.

![ROC-AUC of all six pipelines at 30% identity](visualizations/05_comparison_roc_auc_30pct.png)

### External screening and cross-polymer transfer

After refitting on all 634 sequences without threshold tuning, the SVM flagged **10/1,430 (0.70%)** screened Swiss-Prot enzymes and descriptor LR flagged **87/1,430 (6.08%)**. These rates estimate false positives only if the external enzymes are inactive on PET.

In a zero-shot screen of 91 PAZy enzymes with other reported substrates, the SVM flagged 4/11 aromatic or semi-aromatic polyester enzymes (36.4%), 8/43 aliphatic polyester enzymes (18.6%) and 0/37 polyurethane enzymes. Similarity to training positives also varies across groups. These predictions identify candidates for assays and cannot establish activity or substrate specificity.

![Predicted positive rates by polymer group](visualizations/08_cross_polymer_zeroshot_recall.png)

**Limitations.** Sequence clusters approximate homology and do not define biological families. One 30% cluster contains 157 of the 317 positives, making scores sensitive to fold composition. Database origin, putative labels and artificial class balance limit extrapolation to environmental screens.

## Explore the repository

Read the saved notebook outputs on GitHub without installing software. The notebooks call [Python modules](src/), read [raw and processed data](data/), and use [exported pipelines](models/). The [figures](visualizations/) are also available separately.

| Stage | Notebooks |
|---|---|
| Prepare sequences | [01 Curation](notebooks/01_data_curation.ipynb) · [02 Clustering](notebooks/02_homology_clustering.ipynb) |
| Benchmark | [03 Descriptors and ablation](notebooks/03_features_models.ipynb) · [04 Embeddings](notebooks/04_embeddings_models.ipynb) |
| Analyze | [05 Comparison and export](notebooks/05_model_comparison.ipynb) · [06 Error analysis](notebooks/06_biological_interpretation.ipynb) |
| Screen | [07 External cohorts](notebooks/07_external_generalization.ipynb) · [08 Cross-polymer transfer](notebooks/08_cross_polymer_zeroshot.ipynb) |
| Optional | [ESM-2 extraction](notebooks/helpers/esm2_embeddings.ipynb) |

## Run locally

Use Python 3.13 and a separate clone for reruns. Notebooks write to tracked paths, including metrics and models. Only load trusted joblib files because deserialization can execute code.

```bash
git clone https://github.com/zelario/enzymatic-polyester-degradation.git
cd enzymatic-polyester-degradation
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
jupyter lab
```

On Windows PowerShell, use `py -3.13 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for creation and activation.

**Use existing artifacts.** Run each notebook from top to bottom. Start with 07 and 08 to score the archived models directly. Run 03–06 in order for the benchmark and interpretation. Notebook 05 overwrites both pipelines, so running 07–08 afterwards evaluates the refits. No GPU, MMseqs2 or model download is needed for 03–08.

**Rebuild from source.** Install [MMseqs2](https://github.com/soedinglab/MMseqs2/releases), add its bin directory to PATH and check `mmseqs version` before starting Jupyter. Run 01 then 02, [rebuild both external CSVs](data/README.md#rebuild-the-external-sets), regenerate all three embedding matrices as below, then run 03–08. Keep the archived clone for comparison.

**Extract embeddings.** In the helper, run the optional installation cell, select one CSV at a time with `TARGET_DATASET` and run the remaining cells. Use the three filenames listed there, keeping the 650M checkpoint, layer -1 and batch size 8. The first run downloads weights. CUDA is recommended. The helper writes each matrix and its matching ID file under `data/processed/embeddings/` when reading the repository CSVs. Regenerate both files whenever sequences or order change.

**Google Colab.** Open a notebook from GitHub in [Colab](https://colab.research.google.com/). In a fresh runtime, insert this cell before the first import to make the repository available.

```python
!git clone https://github.com/zelario/enzymatic-polyester-degradation.git
%cd /content/enzymatic-polyester-degradation
%pip install -q -r requirements.txt
```

Use a compatible Python runtime. If prompted to restart, repeat the directory change before running the notebook. Select a GPU for extraction. Separate runtimes do not share files. Download modified artifacts and restore them at the same relative paths before continuing elsewhere.

### Reproducibility

Both model files record scikit-learn 1.9.1. The paper reports Python 3.12 and notebook metadata reports 3.15.2. The [pins](requirements.txt) describe a clean installation tested with Python 3.13.15 on macOS ARM64. Original versions of the other packages and MMseqs2 are unconfirmed.

With archived inputs, all 30% metrics and both external summaries reproduced. Three ESM-2 rows at 50% or 70% varied slightly in both the original and revised code (maximum absolute F1 change 0.0018). [Rebuilding inputs can also change the sample and folds](data/README.md#reproduction-limits). Use the archived artifacts for the paper's exact results.

## Authors and license

Afonso Carvalho, Francisca Freixo, José Amado, Manel Carvalho and Matilde Oliveira

Faculty of Sciences and Technology, [University of Coimbra](https://www.uc.pt/en/), Portugal

The [MIT license](LICENSE) covers the project code. See [data terms](data/README.md) for source attribution and restrictions. Confirm permission with the authors before redistributing the paper.
