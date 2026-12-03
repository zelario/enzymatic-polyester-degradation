from collections import Counter
import io
import json
import os
import subprocess
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from src.clustering import _find_mmseqs_executable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PAZY_PATH = str(PROJECT_ROOT / "data" / "raw" / "pazy" / "pazy_proteins.json")
RAW_UNIPROT_NEGATIVES_PATH = str(
    PROJECT_ROOT / "data" / "raw" / "uniprot" / "uniprot_esterase_negatives.tsv"
)
PAZY_API_URL = "https://api.pazy.eu/api/proteins/json/"
UNIPROT_API_URL = "https://rest.uniprot.org/uniprotkb/search"


def download_pazy_dataset(destination_path: str = RAW_PAZY_PATH) -> str:
    """Download the PAZy dataset from the official public API if not present locally.

    Used in: notebooks/01_data_curation.ipynb

    Parameters
    ----------
    destination_path : str, optional
        Local path where the raw PAZy JSON will be saved.

    Returns
    -------
    destination_path : str
        Path to the downloaded or existing PAZy JSON file.
    """
    if os.path.exists(destination_path):
        return destination_path

    os.makedirs(os.path.dirname(destination_path), exist_ok=True)
    request = urllib.request.Request(PAZY_API_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response:
        data_bytes = response.read()
    with open(destination_path, "wb") as output_file:
        output_file.write(data_bytes)
    return destination_path


def load_pazy_dataset(file_path: str = RAW_PAZY_PATH) -> pd.DataFrame:
    """Load and normalize the PAZy dataset into a clean enzyme-level DataFrame.

    Used in: notebooks/01_data_curation.ipynb

    Parameters
    ----------
    file_path : str, optional
        Path to the raw PAZy JSON file.

    Returns
    -------
    pazy_dataset : pandas.DataFrame
        Normalized PAZy DataFrame with sequence lengths and polymer activity flags.
    """
    if not os.path.exists(file_path):
        download_pazy_dataset(file_path)

    with open(file_path, "r", encoding="utf-8") as json_file:
        raw_content = json.load(json_file)

    records = []
    for entry in raw_content.get("results", []):
        sequence = entry.get("amino_acid_sequence")
        if not sequence:
            continue

        # Standardize amino acid sequence: remove whitespace and convert to uppercase
        clean_sequence = "".join(sequence.split()).upper()
        if not clean_sequence:
            continue

        substrates_list = [
            substrate.get("name", "") for substrate in entry.get("substrates", [])
        ]
        substrate_abbreviations = {
            (substrate.get("abbreviation") or "").strip().upper()
            for substrate in entry.get("substrates", [])
        }
        substrate_names = {name.strip().casefold() for name in substrates_list}

        organism_info = entry.get("organism") or {}

        records.append(
            {
                "protein_id": str(entry.get("id")),
                "protein_name": entry.get("name"),
                "sequence": clean_sequence,
                "sequence_length": len(clean_sequence),
                "uniprot_accession": entry.get("uniprot_accession"),
                "organism_name": organism_info.get("scientific_name"),
                "reported_substrates": ", ".join(substrates_list),
                "reported_on_pet": int(
                    "PET" in substrate_abbreviations
                    or "polyethylene terephthalate" in substrate_names
                ),
                "reported_on_pur": int(
                    "PUR" in substrate_abbreviations
                    or "polyurethane" in substrate_names
                ),
                "reported_on_pla": int(
                    "PLA" in substrate_abbreviations
                    or "polylactic acid" in substrate_names
                ),
            }
        )

    return pd.DataFrame(records)


def check_dataset_quality(dataset: pd.DataFrame) -> pd.Series:
    """Compute summary quality-control metrics for a sequence dataset.

    Used in: notebooks/01_data_curation.ipynb

    Parameters
    ----------
    dataset : pandas.DataFrame
        DataFrame containing protein_id, sequence, and sequence_length columns.

    Returns
    -------
    quality_report : pandas.Series
        Counts of total rows, missing IDs/sequences, duplicate sequences, and length range.
    """

    canonical_amino_acids = set("ACDEFGHIKLMNPQRSTVWY")
    non_canonical_count = sum(
        1 for sequence in dataset["sequence"] if set(sequence) - canonical_amino_acids
    )

    quality_summary = {
        "Total enzymes": len(dataset),
        "Unique sequences": dataset["sequence"].nunique(),
        "With UniProt ID": (
            dataset["uniprot_accession"].notna().sum()
            if "uniprot_accession" in dataset.columns
            else None
        ),
        "Sequences with non-canonical amino acids": non_canonical_count,
        "Mean sequence length": round(dataset["sequence_length"].mean(), 1),
        "Min / Max sequence length": f"{dataset['sequence_length'].min()} - {dataset['sequence_length'].max()}",
        "Reported on PET": (
            dataset["reported_on_pet"].sum()
            if "reported_on_pet" in dataset.columns
            else 0
        ),
        "Reported on PUR": (
            dataset["reported_on_pur"].sum()
            if "reported_on_pur" in dataset.columns
            else 0
        ),
        "Reported on PLA": (
            dataset["reported_on_pla"].sum()
            if "reported_on_pla" in dataset.columns
            else 0
        ),
    }
    return pd.Series(quality_summary)


def extract_pazy_pet_positives(pazy_dataset: pd.DataFrame) -> pd.DataFrame:
    """Extract verified PET-degrading enzymes from the PAZy dataset.

    Used in: notebooks/01_data_curation.ipynb

    Excludes enzymes not reported on PET rather than treating them as negatives.

    Parameters
    ----------
    pazy_dataset : pandas.DataFrame
        Normalized PAZy dataset from load_pazy_dataset.

    Returns
    -------
    positives_df : pandas.DataFrame
        Deduplicated PET-positive enzymes labeled with pet_degradation_label = 1.
    """
    pet_positives = pazy_dataset[pazy_dataset["reported_on_pet"] == 1].copy()
    pet_positives["protein_id"] = "PAZY_" + pet_positives["protein_id"].astype(str)
    pet_positives["pet_degradation_label"] = 1
    pet_positives["evidence_source"] = "PAZy (verified PET)"

    fungal_markers = (
        "fusarium",
        "aspergillus",
        "humicola",
        "thermoascus",
        "penicillium",
        "trichoderma",
        "candida",
        "saccharomyces",
        "schizosaccharomyces",
        "cryptococcus",
        "thermomucor",
        "malbranchea",
        "talaromyces",
        "pyrenochaeta",
        "fungi",
    )
    domains = []
    for org in pet_positives["organism_name"]:
        if not org or pd.isna(org):
            domains.append("Unknown")
        else:
            lower_name = str(org).lower()
            if any(marker in lower_name for marker in fungal_markers):
                domains.append("Fungi")
            elif any(
                tag in lower_name
                for tag in ("metagenome", "environmental", "uncultured")
            ):
                domains.append("Unknown")
            else:
                domains.append("Bacteria")
    pet_positives["taxonomic_domain"] = domains
    pet_positives["ec_number"] = None
    pet_positives["is_secreted"] = None

    selected_columns = [
        "protein_id",
        "protein_name",
        "uniprot_accession",
        "organism_name",
        "taxonomic_domain",
        "ec_number",
        "is_secreted",
        "sequence_length",
        "pet_degradation_label",
        "evidence_source",
        "sequence",
    ]
    return pet_positives[selected_columns].reset_index(drop=True)


def fetch_uniprot_negative_hydrolases(
    max_records: int = 500,
    min_length: int = 176,
    max_length: int = 770,
    cache_path: str | Path = RAW_UNIPROT_NEGATIVES_PATH,
) -> pd.DataFrame:
    """Fetch reviewed microbial EC 3.1.1.* esterases from UniProt Swiss-Prot.

    Used in: notebooks/01_data_curation.ipynb

    Excludes known PETases (EC 3.1.1.101) and caches the raw TSV locally.

    Parameters
    ----------
    max_records : int, optional
        Maximum number of records per taxonomic query (default is 500).
    min_length : int, optional
        Minimum sequence length filter (default is 200).
    max_length : int, optional
        Maximum sequence length filter (default is 450).
    cache_path : str, optional
        Path to cache the downloaded UniProt TSV file.

    Returns
    -------
    negatives_df : pandas.DataFrame
        Cleaned UniProt negative control candidates with parsed EC, domain, and secretion flags.
    """
    cache_file = Path(cache_path)
    required_columns = {"Entry", "Sequence", "Taxonomic lineage", "Signal peptide"}
    needs_download = not cache_file.exists()

    if not needs_download:
        existing_cols = set(pd.read_csv(cache_file, sep="\t", nrows=0).columns)
        if not required_columns.issubset(existing_cols):
            needs_download = True

    if needs_download:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        exclusion_filter = 'NOT ec:3.1.1.101 NOT protein_name:PETase NOT protein_name:"polyethylene terephthalate"'
        query_strings = [
            f"(ec:3.1.1.*) AND (reviewed:true) AND (taxonomy_id:2 OR taxonomy_id:4751) AND (length:[{min_length} TO {max_length}]) AND {exclusion_filter}",
            f"(ec:3.1.1.*) AND (reviewed:true) AND (taxonomy_id:2 OR taxonomy_id:4751) AND (length:[200 TO 450]) AND {exclusion_filter}",
        ]
        frames = []
        fields = "accession,protein_name,organism_name,ec,lineage,cc_subcellular_location,ft_signal,length,sequence"
        for query_string in query_strings:
            encoded_query = urllib.parse.quote(query_string)
            request_url = (
                f"{UNIPROT_API_URL}?query={encoded_query}"
                f"&format=tsv&fields={fields}&size={max_records}"
            )
            with urllib.request.urlopen(request_url, timeout=30) as response:
                tsv_text = response.read().decode("utf-8")
            frames.append(pd.read_csv(io.StringIO(tsv_text), sep="\t"))
        combined = pd.concat(frames, ignore_index=True).drop_duplicates(
            subset=["Entry"]
        )
        combined.to_csv(cache_file, sep="\t", index=False)

    raw_uniprot = pd.read_csv(cache_file, sep="\t")
    raw_uniprot = raw_uniprot.dropna(subset=["Sequence"]).copy()
    raw_uniprot["sequence"] = (
        raw_uniprot["Sequence"]
        .astype(str)
        .str.replace(r"\s+", "", regex=True)
        .str.upper()
    )

    negative_controls = pd.DataFrame(
        {
            "protein_id": "UNIPROT_" + raw_uniprot["Entry"].astype(str),
            "protein_name": raw_uniprot["Protein names"].astype(str),
            "uniprot_accession": raw_uniprot["Entry"].astype(str),
            "organism_name": raw_uniprot["Organism"].astype(str),
            "taxonomic_domain": [
                (
                    "Bacteria"
                    if pd.notna(lin) and "Bacteria" in str(lin)
                    else (
                        "Fungi" if pd.notna(lin) and "Fungi" in str(lin) else "Unknown"
                    )
                )
                for lin in raw_uniprot["Taxonomic lineage"]
            ],
            "ec_number": raw_uniprot["EC number"].astype(str).replace("nan", None),
            "is_secreted": [
                int(
                    (pd.notna(sig) and bool(str(sig).strip()))
                    or (
                        pd.notna(loc)
                        and (
                            "secreted" in str(loc).lower()
                            or "extracellular" in str(loc).lower()
                        )
                    )
                )
                for sig, loc in zip(
                    raw_uniprot["Signal peptide"],
                    raw_uniprot["Subcellular location [CC]"],
                )
            ],
            "sequence_length": raw_uniprot["sequence"].str.len(),
            "pet_degradation_label": 0,
            "evidence_source": "UniProt Swiss-Prot (EC 3.1.1.* control)",
            "sequence": raw_uniprot["sequence"],
        }
    )
    return negative_controls.reset_index(drop=True)


def harmonize_sequences_and_lengths(
    dataset: pd.DataFrame,
    min_length: int | None = None,
    max_length: int | None = None,
    strip_initial_methionine: bool = True,
) -> pd.DataFrame:
    """Harmonize sequence formatting and filter by amino acid length bounds.

    Used in: notebooks/01_data_curation.ipynb

    Parameters
    ----------
    dataset : pandas.DataFrame
        Input DataFrame with a sequence column.
    min_length : int, optional
        Minimum allowed sequence length after harmonization (default is 176).
    max_length : int, optional
        Maximum allowed sequence length after harmonization (default is 770).
    strip_initial_methionine : bool, optional
        Whether to strip a leading 'M' residue to remove N-terminal bias (default is True).

    Returns
    -------
    harmonized_df : pandas.DataFrame
        Filtered copy with updated sequence and sequence_length columns.
    """
    harmonized = dataset.copy()
    if strip_initial_methionine:
        harmonized["sequence"] = harmonized["sequence"].apply(
            lambda seq: seq[1:] if str(seq).startswith("M") else str(seq)
        )
    harmonized["sequence_length"] = harmonized["sequence"].str.len()
    if min_length is not None:
        harmonized = harmonized[harmonized["sequence_length"] >= min_length]
    if max_length is not None:
        harmonized = harmonized[harmonized["sequence_length"] <= max_length]
    return harmonized.reset_index(drop=True)


def filter_pazy_homologs(
    negative_candidates: pd.DataFrame,
    pazy_dataset: pd.DataFrame,
    min_sequence_identity: float = 0.70,
    coverage: float = 0.80,
) -> tuple[pd.DataFrame, int]:
    """Remove candidate sequences sharing >= min_sequence_identity with a reference set.

    Used in: notebooks/01_data_curation.ipynb

    Uses MMseqs2 when available, with a k-mer cosine similarity fallback.

    Parameters
    ----------
    negative_candidates : pandas.DataFrame
        Candidate negative sequences to filter.
    pazy_dataset : pandas.DataFrame
        Reference dataset (e.g., full PAZy snapshot or PET training set).
    min_sequence_identity : float, optional
        Identity threshold above which candidates are excluded (default is 0.70).
    coverage : float, optional
        Minimum alignment coverage for MMseqs2 (default is 0.80).

    Returns
    -------
    filtered_candidates : pandas.DataFrame
        Subset of candidates below the sequence identity threshold.
    removed_count : int
        Number of homologous candidates removed.
    """
    if len(negative_candidates) == 0:
        return negative_candidates, 0

    mmseqs_executable = _find_mmseqs_executable()
    matched_negative_ids: set[str] = set()

    if mmseqs_executable is not None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            neg_fasta = export_sequences_to_fasta(
                negative_candidates, tmp_path / "negatives.fasta"
            )
            pazy_fasta = export_sequences_to_fasta(
                pazy_dataset, tmp_path / "pazy_all.fasta"
            )
            neg_db = tmp_path / "negDB"
            pazy_db = tmp_path / "pazyDB"
            result_db = tmp_path / "searchDB"
            search_tmp = tmp_path / "search_tmp"
            search_tmp.mkdir(parents=True, exist_ok=True)
            alignment_tsv = tmp_path / "alignments.tsv"

            subprocess.run(
                [mmseqs_executable, "createdb", str(neg_fasta), str(neg_db)],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [mmseqs_executable, "createdb", str(pazy_fasta), str(pazy_db)],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    mmseqs_executable,
                    "search",
                    str(neg_db),
                    str(pazy_db),
                    str(result_db),
                    str(search_tmp),
                    "--min-seq-id",
                    str(min_sequence_identity),
                    "-c",
                    str(coverage),
                    "--cov-mode",
                    "0",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    mmseqs_executable,
                    "convertalis",
                    str(neg_db),
                    str(pazy_db),
                    str(result_db),
                    str(alignment_tsv),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            if alignment_tsv.exists() and alignment_tsv.stat().st_size > 0:
                hits = pd.read_csv(
                    alignment_tsv, sep="\t", header=None, usecols=[0], dtype=str
                )
                matched_negative_ids = set(hits[0].tolist())
    else:
        all_seqs = list(negative_candidates["sequence"]) + list(
            pazy_dataset["sequence"]
        )
        kmer_profiles = [
            Counter(seq[i : i + 3] for i in range(max(len(seq) - 2, 0)))
            for seq in all_seqs
        ]
        kmer_matrix = normalize(
            DictVectorizer(sparse=True).fit_transform(kmer_profiles), norm="l2"
        )
        n_neg = len(negative_candidates)
        sim_matrix = cosine_similarity(kmer_matrix[:n_neg], kmer_matrix[n_neg:])
        max_sim = sim_matrix.max(axis=1)
        matched_indices = max_sim >= min_sequence_identity
        matched_negative_ids = set(
            negative_candidates.loc[matched_indices, "protein_id"].astype(str)
        )

    filtered = negative_candidates[
        ~negative_candidates["protein_id"].astype(str).isin(matched_negative_ids)
    ].reset_index(drop=True)
    return filtered, len(matched_negative_ids)


def build_curated_pet_dataset(
    pazy_dataset: pd.DataFrame,
    negative_controls: pd.DataFrame,
    min_length: int | None = None,
    max_length: int | None = None,
    strip_initial_methionine: bool = True,
    balance_classes: bool = True,
    homolog_identity_threshold: float = 0.70,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a balanced, bias-harmonized PET positive/negative dataset.

    Used in: notebooks/01_data_curation.ipynb

    Excludes PAZy overlaps and >= 70% homologs, harmonizes lengths and N-termini,
    and stratifies negative sampling by taxonomic domain, 50-aa length bin, and secretion.

    Parameters
    ----------
    pazy_dataset : pandas.DataFrame
        Full normalized PAZy dataset.
    negative_controls : pandas.DataFrame
        UniProt EC 3.1.1.* negative control candidates.
    min_length : int, optional
        Minimum sequence length (default is 176).
    max_length : int, optional
        Maximum sequence length (default is 770).
    strip_initial_methionine : bool, optional
        Whether to strip leading 'M' residues (default is True).
    balance_classes : bool, optional
        Whether to downsample negatives to match positive class size (default is True).
    homolog_identity_threshold : float, optional
        Sequence identity threshold for excluding PAZy homologs (default is 0.70).
    random_seed : int, optional
        Random seed for reproducible sampling (default is 42).

    Returns
    -------
    curated_dataset : pandas.DataFrame
        Balanced curated dataset ready for homology clustering.
    summary : dict
        Summary counts of positives, negatives, and removed homologs.
    """
    canonical_amino_acids = set("ACDEFGHIKLMNPQRSTVWY")

    positives = extract_pazy_pet_positives(pazy_dataset)
    positives = harmonize_sequences_and_lengths(
        positives,
        min_length=min_length,
        max_length=max_length,
        strip_initial_methionine=strip_initial_methionine,
    ).drop_duplicates(subset=["sequence"])

    pazy_sequences = set(pazy_dataset["sequence"].astype(str))
    pazy_harmonized_sequences = set(positives["sequence"].astype(str))
    pazy_accessions = set(
        pazy_dataset["uniprot_accession"].dropna().astype(str).str.strip()
    )

    clean_negatives = harmonize_sequences_and_lengths(
        negative_controls,
        min_length=min_length,
        max_length=max_length,
        strip_initial_methionine=strip_initial_methionine,
    )
    clean_negatives = (
        clean_negatives[
            (~clean_negatives["sequence"].isin(pazy_sequences))
            & (~clean_negatives["sequence"].isin(pazy_harmonized_sequences))
            & (~clean_negatives["uniprot_accession"].isin(pazy_accessions))
            & (
                clean_negatives["sequence"].apply(
                    lambda seq: not (set(seq) - canonical_amino_acids)
                )
            )
        ]
        .drop_duplicates(subset=["sequence"])
        .reset_index(drop=True)
    )

    clean_negatives, homologs_removed = filter_pazy_homologs(
        clean_negatives,
        pazy_dataset,
        min_sequence_identity=homolog_identity_threshold,
        coverage=0.80,
    )

    if balance_classes:
        positives["length_bin"] = (positives["sequence_length"] // 50) * 50
        clean_negatives["length_bin"] = (clean_negatives["sequence_length"] // 50) * 50

        selected_indices: list[int] = []
        used_indices: set[int] = set()

        for (domain, length_bin), pos_group in positives.groupby(
            ["taxonomic_domain", "length_bin"]
        ):
            needed = len(pos_group)
            stratum_pool = clean_negatives[
                (clean_negatives["taxonomic_domain"] == domain)
                & (clean_negatives["length_bin"] == length_bin)
                & (~clean_negatives.index.isin(used_indices))
            ]
            # Prioritize secreted negatives first within the stratum
            secreted_pool = stratum_pool[stratum_pool["is_secreted"] == 1]
            non_secreted_pool = stratum_pool[stratum_pool["is_secreted"] == 0]

            chosen = []
            if len(secreted_pool) >= needed:
                chosen = secreted_pool.sample(
                    n=needed, random_state=random_seed
                ).index.tolist()
            else:
                chosen.extend(secreted_pool.index.tolist())
                remaining = needed - len(chosen)
                if len(non_secreted_pool) >= remaining:
                    chosen.extend(
                        non_secreted_pool.sample(
                            n=remaining, random_state=random_seed
                        ).index.tolist()
                    )
                else:
                    chosen.extend(non_secreted_pool.index.tolist())

            selected_indices.extend(chosen)
            used_indices.update(chosen)

        # Fill any shortfall from nearest length_bin within same domain, then global pool
        shortfall = len(positives) - len(selected_indices)
        if shortfall > 0:
            remaining_pool = clean_negatives[~clean_negatives.index.isin(used_indices)]
            # Prefer secreted negatives in the remaining pool
            remaining_sorted = remaining_pool.sort_values(
                "is_secreted", ascending=False
            )
            extra = remaining_sorted.head(shortfall).index.tolist()
            selected_indices.extend(extra)

        clean_negatives = (
            clean_negatives.loc[selected_indices].drop(columns=["length_bin"]).copy()
        )
        positives = positives.drop(columns=["length_bin"])

    curated_dataset = (
        pd.concat([positives, clean_negatives], ignore_index=True)
        .drop_duplicates(subset=["sequence"])
        .reset_index(drop=True)
    )

    neg_subset = curated_dataset[curated_dataset["pet_degradation_label"] == 0]
    summary_table = pd.DataFrame(
        [
            {"metric": "Total PAZy records loaded", "count": len(pazy_dataset)},
            {
                "metric": "Verified PET positives (PAZy, harmonized)",
                "count": int((curated_dataset["pet_degradation_label"] == 1).sum()),
            },
            {
                "metric": f"UniProt homologs removed (>= {int(homolog_identity_threshold*100)}% ID to PAZy)",
                "count": homologs_removed,
            },
            {
                "metric": "Curated negative controls (UniProt EC 3.1.1.*)",
                "count": len(neg_subset),
            },
            {
                "metric": "Secreted negative controls selected",
                "count": int((neg_subset["is_secreted"] == 1).sum()),
            },
            {"metric": "Final curated dataset size", "count": len(curated_dataset)},
        ]
    )
    return curated_dataset, summary_table


def export_sequences_to_fasta(
    dataset: pd.DataFrame,
    output_fasta_path: str | Path,
    id_column: str = "protein_id",
    sequence_column: str = "sequence",
) -> Path:
    """Export protein sequences from a DataFrame to a FASTA file.

    Used in: notebooks/02_homology_clustering.ipynb

    Parameters
    ----------
    dataset : pandas.DataFrame
        DataFrame containing sequence identifiers and amino acid sequences.
    output_fasta_path : str or Path
        Destination path for the output FASTA file.
    id_column : str, optional
        Column name for FASTA headers (default is "protein_id").
    sequence_column : str, optional
        Column name for sequences (default is "sequence").

    Returns
    -------
    output_path : Path
        Path to the written FASTA file.
    """
    output_path = Path(output_fasta_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as fasta_file:
        for _, row in dataset.iterrows():
            sequence_identifier = str(row[id_column])
            sequence = str(row[sequence_column]).strip()
            fasta_file.write(f">{sequence_identifier}\n{sequence}\n")

    return output_path


def build_external_uniprot_screening_dataset(
    curated_pet_dataset: pd.DataFrame,
    pazy_dataset: pd.DataFrame,
    per_cohort_limit: int = 500,
    min_length: int = 176,
    max_length: int = 770,
    output_csv_path: str | Path = PROJECT_ROOT
    / "data"
    / "processed"
    / "external"
    / "uniprot_external_screening.csv",
) -> pd.DataFrame:
    """Build a stratified external UniProt Swiss-Prot specificity screening dataset.

    Used in: notebooks/07_external_generalization.ipynb

    Fetches 4 biological cohorts, harmonizes sequences, enforces strict Python EC
    validation, and excludes overlaps or >= 30% identity homologs to PET training.

    Parameters
    ----------
    curated_pet_dataset : pandas.DataFrame
        Harmonized PET training dataset.
    pazy_dataset : pandas.DataFrame
        Full PAZy snapshot used to exclude any known plastic-active overlaps.
    per_cohort_limit : int, optional
        Maximum records fetched per UniProt cohort query (default is 500).
    min_length : int, optional
        Minimum harmonized sequence length (default is 176).
    max_length : int, optional
        Maximum harmonized sequence length (default is 770).
    output_csv_path : str or Path, optional
        Destination CSV path for the external screening dataset.

    Returns
    -------
    external_df : pandas.DataFrame
        Filtered external UniProt screening dataset across the 4 cohorts.
    """
    cohorts = {
        "Unseen Microbial Esterases (EC 3.1.1.*)": (
            f"(ec:3.1.1.*) AND (reviewed:true) AND (taxonomy_id:2 OR taxonomy_id:4751) "
            f"AND (length:[{min_length} TO {max_length}]) NOT ec:3.1.1.101"
        ),
        "Other Microbial Hydrolases (EC 3.* excl. 3.1.1.*)": (
            f"(ec:3.*) NOT (ec:3.1.1.*) AND (reviewed:true) AND (taxonomy_id:2 OR taxonomy_id:4751) "
            f"AND (length:[{min_length} TO {max_length}])"
        ),
        "Eukaryotic Esterases (EC 3.1.1.*)": (
            f"(ec:3.1.1.*) AND (reviewed:true) NOT (taxonomy_id:2) NOT (taxonomy_id:4751) "
            f"AND (length:[{min_length} TO {max_length}])"
        ),
        "Non-Hydrolase Enzymes (EC 1,2,4,5,6)": (
            f"(ec:1.* OR ec:2.* OR ec:4.* OR ec:5.* OR ec:6.*) AND (reviewed:true) "
            f"AND (length:[{min_length} TO {max_length}])"
        ),
    }

    canonical_amino_acids = set("ACDEFGHIKLMNPQRSTVWY")
    existing_sequences = set(curated_pet_dataset["sequence"].astype(str)) | set(
        pazy_dataset["sequence"].astype(str)
    )
    existing_accessions = set(
        curated_pet_dataset["uniprot_accession"].dropna().astype(str).str.strip()
    ) | set(pazy_dataset["uniprot_accession"].dropna().astype(str).str.strip())

    cohort_frames = []
    for cohort_name, query_string in cohorts.items():
        encoded_query = urllib.parse.quote(query_string)
        request_url = (
            f"{UNIPROT_API_URL}?query={encoded_query}"
            f"&format=tsv&fields=accession,protein_name,organism_name,ec,length,sequence"
            f"&size={per_cohort_limit}"
        )
        with urllib.request.urlopen(request_url, timeout=30) as response:
            tsv_text = response.read().decode("utf-8")

        raw_df = pd.read_csv(io.StringIO(tsv_text), sep="\t").dropna(
            subset=["Sequence"]
        )
        raw_df["sequence"] = (
            raw_df["Sequence"]
            .astype(str)
            .str.replace(r"\s+", "", regex=True)
            .str.upper()
        )
        frame = pd.DataFrame(
            {
                "protein_id": "EXT_" + raw_df["Entry"].astype(str),
                "protein_name": raw_df["Protein names"].astype(str),
                "uniprot_accession": raw_df["Entry"].astype(str),
                "organism_name": raw_df["Organism"].astype(str),
                "ec_number": raw_df["EC number"].astype(str).replace("nan", None),
                "cohort": cohort_name,
                "sequence": raw_df["sequence"],
            }
        )

        def _is_valid_cohort_ec(ec_value: object) -> bool:
            if pd.isna(ec_value) or not str(ec_value).strip():
                return cohort_name == "Non-Hydrolase Enzymes (EC 1,2,4,5,6)"
            ec_codes = [
                code.strip() for code in str(ec_value).split(";") if code.strip()
            ]
            if cohort_name in (
                "Unseen Microbial Esterases (EC 3.1.1.*)",
                "Eukaryotic Esterases (EC 3.1.1.*)",
            ):
                return any(c.startswith("3.1.1.") for c in ec_codes) and not any(
                    c == "3.1.1.101" for c in ec_codes
                )
            if cohort_name == "Other Microbial Hydrolases (EC 3.* excl. 3.1.1.*)":
                return any(c.startswith("3.") for c in ec_codes) and not any(
                    c.startswith("3.1.1.") for c in ec_codes
                )
            return not any(c.startswith("3.") for c in ec_codes)

        frame = frame[frame["ec_number"].apply(_is_valid_cohort_ec)]
        cohort_frames.append(frame)

    external_df = pd.concat(cohort_frames, ignore_index=True).drop_duplicates(
        subset=["sequence"]
    )
    external_df = harmonize_sequences_and_lengths(
        external_df, strip_initial_methionine=True
    )
    external_df = external_df[
        (~external_df["sequence"].isin(existing_sequences))
        & (~external_df["uniprot_accession"].isin(existing_accessions))
        & (
            external_df["sequence"].apply(
                lambda seq: not (set(seq) - canonical_amino_acids)
            )
        )
    ].reset_index(drop=True)

    # Exclude >= 30% sequence identity homologs to the PET training set
    external_df, homologs_removed = filter_pazy_homologs(
        external_df,
        curated_pet_dataset,
        min_sequence_identity=0.30,
        coverage=0.80,
    )
    print(
        f"External UniProt screening: removed {homologs_removed} sequences with >= 30% ID to training set."
    )

    output_path = Path(output_csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    external_df.to_csv(output_path, index=False)
    return external_df


def build_pazy_non_pet_zeroshot_dataset(
    pazy_dataset: pd.DataFrame,
    curated_pet_dataset: pd.DataFrame,
    output_csv_path: str | Path = PROJECT_ROOT
    / "data"
    / "processed"
    / "external"
    / "pazy_non_pet_zeroshot.csv",
) -> pd.DataFrame:
    """Build the held-out PAZy non-PET dataset for cross-polymer zero-shot testing.

    Used in: notebooks/07_external_generalization.ipynb

    Categorizes enzymes by polymer chemistry and computes max sequence identity
    to PET training positives via MMseqs2.

    Parameters
    ----------
    pazy_dataset : pandas.DataFrame
        Full normalized PAZy dataset.
    curated_pet_dataset : pandas.DataFrame
        Harmonized PET training dataset.
    output_csv_path : str or Path, optional
        Destination CSV path for the zero-shot dataset.

    Returns
    -------
    zeroshot_df : pandas.DataFrame
        Harmonized PAZy non-PET enzymes with polymer_category and max_pet_identity.
    """
    non_pet = pazy_dataset[pazy_dataset["reported_on_pet"] == 0].copy()
    non_pet["protein_id"] = "PAZY_" + non_pet["protein_id"].astype(str)
    non_pet = harmonize_sequences_and_lengths(non_pet, strip_initial_methionine=True)

    categories = []
    for substrates in non_pet["reported_substrates"].fillna(""):
        sub_lower = substrates.lower()
        if any(
            k in sub_lower for k in ("pbat", "pef", "pbt", "furanoate", "terephthalate")
        ):
            categories.append("Aromatic / Semi-Aromatic Polyesters")
        elif any(
            k in sub_lower
            for k in (
                "pla",
                "pbs",
                "pcl",
                "pha",
                "phb",
                "polylactic",
                "succinate",
                "hydroxyalkanoate",
            )
        ):
            categories.append("Aliphatic Polyesters")
        elif any(k in sub_lower for k in ("pur", "polyurethane")):
            categories.append("Polyurethanes (PUR)")
        else:
            categories.append("Other / Non-Polyester")
    non_pet["polymer_category"] = categories

    pet_positives = curated_pet_dataset[
        curated_pet_dataset["pet_degradation_label"] == 1
    ]
    max_identity_map: dict[str, float] = {}
    mmseqs_executable = _find_mmseqs_executable()

    if mmseqs_executable is not None and len(non_pet) > 0:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            query_fasta = export_sequences_to_fasta(non_pet, tmp_path / "query.fasta")
            target_fasta = export_sequences_to_fasta(
                pet_positives, tmp_path / "target.fasta"
            )
            query_db, target_db, result_db = (
                tmp_path / "qDB",
                tmp_path / "tDB",
                tmp_path / "resDB",
            )
            search_tmp_dir = tmp_path / "search_tmp_dir"
            search_tmp_dir.mkdir(parents=True, exist_ok=True)
            alignment_tsv = tmp_path / "aln.tsv"

            subprocess.run(
                [mmseqs_executable, "createdb", str(query_fasta), str(query_db)],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [mmseqs_executable, "createdb", str(target_fasta), str(target_db)],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [
                    mmseqs_executable,
                    "search",
                    str(query_db),
                    str(target_db),
                    str(result_db),
                    str(search_tmp_dir),
                    "--min-seq-id",
                    "0.20",
                    "-c",
                    "0.50",
                    "--cov-mode",
                    "0",
                ],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [
                    mmseqs_executable,
                    "convertalis",
                    str(query_db),
                    str(target_db),
                    str(result_db),
                    str(alignment_tsv),
                ],
                check=True,
                capture_output=True,
            )
            if alignment_tsv.exists() and alignment_tsv.stat().st_size > 0:
                hits = pd.read_csv(
                    alignment_tsv,
                    sep="\t",
                    header=None,
                    usecols=[0, 2],
                    names=["query_id", "pident"],
                )
                max_identity_map = hits.groupby("query_id")["pident"].max().to_dict()

    non_pet["max_pet_identity"] = (
        non_pet["protein_id"].astype(str).map(max_identity_map).fillna(0.0)
    )

    selected_cols = [
        "protein_id",
        "protein_name",
        "organism_name",
        "sequence_length",
        "reported_substrates",
        "polymer_category",
        "max_pet_identity",
        "sequence",
    ]
    result_df = non_pet[selected_cols].reset_index(drop=True)
    output_path = Path(output_csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)
    return result_df
