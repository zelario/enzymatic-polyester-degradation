# Data provenance and reuse

## Source snapshots

- [PAZy bulk JSON](https://api.pazy.eu/api/proteins/json/) in `raw/pazy/pazy_proteins.json` contains 505 entries. The loader retains 485 with sequences and identifies 317 PET positives from substrate annotations.
- [UniProtKB/Swiss-Prot](https://www.uniprot.org/) records in `raw/uniprot/uniprot_esterase_negatives.tsv` come from two reviewed bacterial and fungal EC 3.1.1.* queries (176–770 and 200–450 residues, up to 500 records each). The queries exclude EC 3.1.1.101 and PETase or polyethylene terephthalate names.

The last Git changes to these source files were 28 November and 1 December 2026 respectively. Collection dates and database release identifiers are unconfirmed. Notebook 01 uses local snapshots. To request current data, move the two cached files aside in a separate clone before running it. Live queries can return different records.

## Processed files

All paths below are relative to `processed/`.

| Path | Contents and derivation |
|---|---|
| `dataset/curated_pet_dataset.csv` | Notebook 01 strips initial methionines, removes duplicates and overlaps, and filters controls against PAZy at 70% identity and 80% coverage. Sampling uses domain and 50-residue bins, prioritizes secretion and fills shortfalls globally (seed 42). Labels 1 and 0 denote reported positives and putative controls. |
| `dataset/curated_pet_sequences.fasta` | Notebook 02 exports sequences for MMseqs2 and adds cluster IDs at 70%, 50% and 30% identity to the CSV (80% coverage, mode 0). |
| `external/uniprot_external_screening.csv` | 1,430 reviewed entries across microbial and eukaryotic esterases, other microbial hydrolases and non-hydrolases. Filters include overlap checks and an MMseqs2 search against training sequences at 30% identity and 80% coverage. Undetected matches remain possible. |
| `external/pazy_non_pet_zeroshot.csv` | 168 entries without reported PET activity. Notebook 08 retains 91 in three polymer groups. A zero maximum identity can indicate no qualifying search hit (20% identity, 50% coverage). |
| `embeddings/` | Three float matrices with 1,280 columns and ordered `protein_ids.csv` sidecars. External filenames use the source CSV stem as prefix. The [helper](../notebooks/helpers/esm2_embeddings.ipynb) averages final-layer ESM-2 residue states, excluding special tokens and padding, with a 1,024-token limit. |
| `results/*_cv_results.csv` | Mean five-fold metrics from notebooks 03 and 04 for each classifier and clustering threshold. |

Neither absence of a PET annotation nor membership in a filtered cohort proves inactivity. Predictions require experimental follow-up.

## Rebuild the external sets

After [setup and notebooks 01–02](../README.md#run-locally), run this from the repository root with MMseqs2 on PATH. The UniProt step needs internet access and queries current records. The original external query responses were not archived separately.

```python
import pandas as pd
from src.data import (
    load_pazy_dataset,
    build_external_uniprot_screening_dataset,
    build_pazy_non_pet_zeroshot_dataset,
)

curated = pd.read_csv("data/processed/dataset/curated_pet_dataset.csv")
pazy = load_pazy_dataset()
build_external_uniprot_screening_dataset(curated, pazy)
build_pazy_non_pet_zeroshot_dataset(pazy, curated)
```

## Reproduction limits

On macOS ARM64 with MMseqs2 20-ae60e, the final 125 controls came from a pool sorted by secretion status with ties. Seven selected controls differed from the archive and row order changed. The rebuilt cluster counts were 371/249/152 versus 373/253/152. Clustering the archived sequences recovered the same groups with different numeric IDs, which can affect seeded splits. Preserve the published CSVs for direct comparisons. ID checks cannot detect a sequence edited under an unchanged ID.

The optional helper uses PyTorch 2.15.0 and Transformers 5.27.1, smoke-tested on CPU with a tiny local ESM model. Historical extraction versions and checkpoint revision are unknown. GPU half precision and CPU full precision can differ.

## Attribution and redistribution

- Credit the UniProt Consortium, [UniProtKB/Swiss-Prot](https://www.uniprot.org/help/publications). [UniProt terms](https://www.uniprot.org/help/license) permit redistribution of copyrightable database content under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain attribution, link the license and identify changes, including the filtering, normalization and sampling described above. Other rights may apply.
- The [ESM-2 checkpoint](https://huggingface.co/facebook/esm2_t33_650M_UR50D) lists MIT terms. Its weights are downloaded separately. The repository code license does not establish reuse rights for source records, derived artifacts or the paper.

### PAZy

Please cite [Feuerriegel et al. (2026), *PAZy: an expanded and actively maintained database of experimentally validated plastic-active enzymes*](https://doi.org/10.1093/nar/gkag1026), as requested by [PAZy](https://www.pazy.eu/about). The paper is published under CC BY 4.0. Its license covers the publication.

The [re3data record for PAZy](https://www.re3data.org/repository/r3d100013766), last updated on 18 July 2025, links both the database and its data to [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). That record references the earlier PAZy site. The current [API documentation](https://www.pazy.eu/api-docs) and [legal notice](https://www.pazy.eu/legal-notice) do not explicitly confirm which license covers the 505-record JSON snapshot included here.

If CC BY-SA 4.0 applies, retain attribution and license notices, link the license, identify modifications and follow [ShareAlike for shared adaptations](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en#s4). The processing steps above describe our changes. For confirmation of the terms covering this snapshot, processed sequences and embeddings, contact the [PAZy team](https://www.pazy.eu/contact).
