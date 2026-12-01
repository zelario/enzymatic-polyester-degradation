# AGENTS.md — Development Guidelines & Rules

This document serves as the operational guide for AI assistants and team members working on this repository.

---

## 1. Project Overview

* **Course:** Introduction to Bioinformatics (2026/27) — 4th Year, 1st Semester.
* **Topic:** Enzymatic Degradation of Polyesters.
* **Core Research Question:**
  > *"How accurately can sequence-based models predict enzymatic PET degradation across remote homology enzyme clusters?"*

---

## 2. Current Development Scope

The pipeline covers end-to-end remote-homology PETase prediction and biological interpretation:
1. **Data Curation & Harmonization:** Verified PET positives (PAZy) + harmonized UniProt Swiss-Prot `EC 3.1.1.*` negative controls (176–770 aa, initial `M` stripped, `>= 70%` PAZy homolog exclusion, stratified by taxonomic domain, 50-aa length bin, and secretion).
2. **Homology-Aware Splitting:** MMseqs2 clustering at 70%, 50%, and 30% sequence identity (`StratifiedGroupKFold`).
3. **Representations & Modeling:** 142 interpretable biological features vs. frozen ESM-2 (650M) embeddings, evaluated across homology splits and compared at 30% identity.
4. **Biological Interpretation & External Generalization:** Error concordance, 30% mega-cluster analysis, false negative / false positive inspection, and external specificity / cross-polymer zero-shot stress tests.

---

## 3. Strict Code & Engineering Rules

1. **Simplicity First (Never Ultra-Complex):**
   - Keep all code simple, transparent, and direct.
   - Avoid overengineering, deep class hierarchies, abstract wrapper layers, or unnecessary design patterns. Standard functions and pandas/scikit-learn calls are preferred.

2. **Explicit, Readable Naming (No Cryptic Abbreviations):**
   - Variable, function, and parameter names must always be clear, descriptive, and human-readable.
   - Avoid obscure, compressed, or single-letter abbreviations (e.g., prefer `sequence` over `s` or `sq`, `amino_acid_composition` over `aac_vec`, `dataset` over `df_d`, `quality_control` over `qc_res`).

3. **No Academic Terminology in Code:**
   - Do **NOT** use words like "checkpoint", "checkpoint 1", or "milestone" inside code, docstrings, comments, variable names, or notebook filenames.
   - Name files and modules purely by their scientific and functional purpose (e.g., `00_scope_exploration.ipynb`, `data.py`, `features.py`, `models.py`).

4. **Step-by-Step, User-Directed Execution:**
   - **DO NOT build ahead of the user.** Never write features, models, machine learning pipelines, or complex workflows unless the user explicitly asks for them.
   - Address only the current specific request.

5. **Git Management:**
   - **NEVER execute `git commit` or `git push` automatically.** Leave staging and committing to the user.

6. **Environment Safety:**
   - Never create `.venv` directories inside Google Drive paths (`G:\My Drive`) to avoid sync locking and massive I/O.

7. **Code & Documentation Language:**
   - All code, docstrings, comments, console messages, and technical documentation must be strictly written in English.

8. **Notebook Granularity & `src/` Organization:**
   - Keep all reusable logic in `src/` modules, grouped under `# Used in: notebooks/<notebook_name>.ipynb` section headers in numerical notebook order.
   - Segment notebooks into focused, step-by-step cells (e.g., one section per model or stage) so intermediate tables and outputs appear immediately rather than bundling long runs into a single cell.
   - Keep standalone GPU/Colab helper utilities isolated in `notebooks/helpers/` without numbering.

9. **Data Directory Structure & Evaluation Standards:**
   - Organize datasets by stage under `data/raw/{pazy,uniprot}/` and `data/processed/{baseline,curated,clustering,embeddings,external}/`.
   - Evaluate homology-reduced splits using `StratifiedGroupKFold` inside `Pipeline` objects, reporting `accuracy`, `precision`, `recall`, `f1_score`, and `roc_auc`.

---

## 4. Local Environment Pattern

When creating Jupyter notebooks, use this standard local setup in the first cell:

```python
import sys
from pathlib import Path

project_root = Path.cwd()
if project_root.name == "notebooks":
    project_root = project_root.parent
sys.path.insert(0, str(project_root))
```
