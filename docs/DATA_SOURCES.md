# Data Sources

This project uses sequence data from **PAZy** and **UniProt Swiss-Prot** to build a balanced dataset of verified PET-degrading enzymes and microbial biological negative controls.

---

## 1. Positive Enzymes: PAZy (`data/raw/pazy/pazy_proteins.json`)

* **Source:** Plastics-Active Enzymes Database ([pazy.eu](https://pazy.eu/)) — manually curated catalog of biochemically verified plastic-active enzymes.
* **Records used:** Out of 505 raw records (485 distinct canonical amino acid sequences), we retain only the **317 enzymes with verified PET degradation activity** (`reported_on_pet == 1`).
* **Excluded entries:** The remaining 168 PAZy enzymes annotated only on other plastics (e.g., PA, PUR, PLA) are excluded rather than labeled as negatives, because the absence of a PET report does not prove experimental inactivity.

---

## 2. Negative Controls: UniProt Swiss-Prot (`data/raw/uniprot/uniprot_esterase_negatives.tsv`)

* **Source:** UniProtKB/Swiss-Prot REST API (`rest.uniprot.org`).
* **Query criteria:**
  * `reviewed:true` (manually curated Swiss-Prot entries)
  * `ec:3.1.1.*` (carboxylic ester hydrolases — the same general enzyme class as PETases/cutinases, acting on natural soluble esters)
  * `taxonomy_id:2 OR taxonomy_id:4751` (Bacteria and Fungi only, matching the microbial origin of PAZy PETases)
  * `length:[200 TO 450]` (matching the core sequence length distribution of PAZy PETases)
* **Filtering & Balance:** Any sequence or UniProt accession overlapping with PAZy is removed, and 317 non-canonical-free sequences are sampled (`pet_degradation_label = 0`) to form an exact 50/50 dataset (**634 sequences total** in `data/processed/curated/curated_pet_dataset.csv`).
* **Limitation:** These controls represent *putative biological hard negatives* (well-characterized microbial esterases absent from PAZy) rather than enzymes experimentally assayed as inactive on PET in wet-lab tests.

---

## 3. Computational Tools Used on the Dataset

| Tool | Purpose | Output |
| :--- | :--- | :--- |
| **MMseqs2** | Cluster the 634 curated sequences at **70%**, **50%**, and **30%** identity (`-c 0.8 --cov-mode 0`) for homology-reduced `StratifiedGroupKFold` splits | `data/processed/clustering/curated_pet_clusters.csv` |
| **ESM-2 (`esm2_t33_650M_UR50D`)** | Extract frozen mean-pooled 1280-dim embeddings from the final layer (`Layer -1`) | `data/processed/embeddings/esm2_t33_650M_UR50D_layerneg1.npy` |
