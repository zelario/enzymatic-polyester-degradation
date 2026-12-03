from collections import Counter
from pathlib import Path
import shutil
import subprocess
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize


def _find_mmseqs_executable() -> str | None:
    """Locate the MMseqs2 executable in PATH or local installation directories.

    Used in: notebooks/02_homology_clustering.ipynb

    Returns
    -------
    executable_path : str or None
        Full path to the MMseqs2 binary if found, otherwise None.
    """
    local_windows_exe = (
        Path.home() / ".local" / "mmseqs" / "mmseqs" / "bin" / "mmseqs.exe"
    )
    if local_windows_exe.exists():
        return str(local_windows_exe)

    executable = shutil.which("mmseqs")
    if executable is not None:
        return executable

    return None


def run_mmseqs2_clustering(
    input_fasta_path: str | Path,
    output_directory: str | Path,
    min_sequence_identity: float = 0.3,
    coverage: float = 0.8,
) -> pd.Series:
    """Run MMseqs2 sequence clustering at a given identity threshold.

    Used in: notebooks/02_homology_clustering.ipynb

    Parameters
    ----------
    input_fasta_path : str or Path
        Path to the input FASTA file containing protein sequences.
    output_directory : str or Path
        Directory where MMseqs2 databases and cluster TSV files are written.
    min_sequence_identity : float, optional
        Minimum sequence identity threshold in [0, 1] (default is 0.3).
    coverage : float, optional
        Minimum alignment coverage threshold in [0, 1] (default is 0.8).

    Returns
    -------
    cluster_series : pandas.Series
        Series indexed by member_id mapping to integer cluster_id.
    """
    mmseqs_executable = _find_mmseqs_executable()
    if mmseqs_executable is None:
        raise EnvironmentError("MMseqs2 binary ('mmseqs') not found in PATH.")

    identity_percent = int(min_sequence_identity * 100)
    run_directory = Path(output_directory) / f"mmseqs_id{identity_percent}"
    temporary_directory = run_directory / "tmp"
    if run_directory.exists():
        shutil.rmtree(run_directory, ignore_errors=True)
    run_directory.mkdir(parents=True, exist_ok=True)
    temporary_directory.mkdir(parents=True, exist_ok=True)

    sequence_db = run_directory / "sequenceDB"
    cluster_db = run_directory / "clusterDB"
    cluster_tsv_path = run_directory / f"clusters_{identity_percent}_cluster.tsv"

    subprocess.run(
        [mmseqs_executable, "createdb", str(input_fasta_path), str(sequence_db)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            mmseqs_executable,
            "cluster",
            str(sequence_db),
            str(cluster_db),
            str(temporary_directory),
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
            "createtsv",
            str(sequence_db),
            str(sequence_db),
            str(cluster_db),
            str(cluster_tsv_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    cluster_table = pd.read_csv(
        cluster_tsv_path,
        sep="\t",
        names=["representative_id", "member_id"],
        dtype=str,
    )
    representative_to_index = {
        representative: index
        for index, representative in enumerate(
            cluster_table["representative_id"].unique()
        )
    }
    cluster_table["cluster_id"] = cluster_table["representative_id"].map(
        representative_to_index
    )
    return cluster_table.set_index("member_id")["cluster_id"]


def cluster_sequences_by_kmers(
    dataset: pd.DataFrame,
    min_sequence_similarity: float = 0.3,
    kmer_size: int = 3,
    id_column: str = "protein_id",
    sequence_column: str = "sequence",
) -> pd.Series:
    """Cluster protein sequences using normalized k-mer cosine distance.

    Used in: notebooks/02_homology_clustering.ipynb

    Fallback clustering method used locally when MMseqs2 is unavailable.

    Parameters
    ----------
    dataset : pandas.DataFrame
        DataFrame containing protein IDs and amino acid sequences.
    min_sequence_similarity : float, optional
        Minimum cosine similarity threshold for merging clusters (default is 0.3).
    kmer_size : int, optional
        Length of amino acid k-mers (default is 3).
    id_column : str, optional
        Column name for protein identifiers (default is "protein_id").
    sequence_column : str, optional
        Column name for amino acid sequences (default is "sequence").

    Returns
    -------
    cluster_series : pandas.Series
        Series indexed by protein_id mapping to integer cluster_id.
    """
    kmer_profiles = [
        Counter(
            sequence[position : position + kmer_size]
            for position in range(max(len(sequence) - kmer_size + 1, 0))
        )
        for sequence in dataset[sequence_column]
    ]

    vectorizer = DictVectorizer(sparse=True)
    kmer_matrix = vectorizer.fit_transform(kmer_profiles)
    normalized_matrix = normalize(kmer_matrix, norm="l2").toarray()

    distance_threshold = 1.0 - min_sequence_similarity
    clustering_model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="cosine",
        linkage="average",
    )
    cluster_labels = clustering_model.fit_predict(normalized_matrix)
    return pd.Series(cluster_labels, index=dataset[id_column].astype(str))


def cluster_dataset_by_identity(
    dataset: pd.DataFrame,
    input_fasta_path: str | Path,
    output_directory: str | Path,
    identity_thresholds: list[float] | None = None,
    coverage: float = 0.8,
    id_column: str = "protein_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign homology cluster IDs across multiple sequence identity thresholds.

    Used in: notebooks/02_homology_clustering.ipynb

    Uses MMseqs2 if available, otherwise falls back to k-mer cosine clustering.

    Parameters
    ----------
    dataset : pandas.DataFrame
        Curated protein dataset containing protein_id and sequence columns.
    input_fasta_path : str or Path
        Path to the exported FASTA file for MMseqs2 clustering.
    output_directory : str or Path
        Directory for intermediate clustering outputs.
    identity_thresholds : tuple of float, optional
        Sequence identity thresholds to evaluate (default is (0.70, 0.50, 0.30)).
    coverage : float, optional
        Minimum alignment coverage for MMseqs2 (default is 0.80).
    id_column : str, optional
        Column name for protein identifiers (default is "protein_id").

    Returns
    -------
    clustered_dataset : pandas.DataFrame
        Copy of dataset with added cluster_id_<pct> columns.
    summary_df : pandas.DataFrame
        Summary statistics (cluster counts, sizes, singletons) per threshold.
    """
    if identity_thresholds is None:
        identity_thresholds = [0.70, 0.50, 0.30]

    clustered_dataset = dataset.copy()
    clustered_dataset[id_column] = clustered_dataset[id_column].astype(str)
    use_mmseqs2 = _find_mmseqs_executable() is not None
    clustering_method = "MMseqs2" if use_mmseqs2 else "k-mer cosine clustering"
    print(f"Clustering sequences using: {clustering_method}")

    summary_records = []
    for threshold in identity_thresholds:
        identity_percent = int(threshold * 100)
        column_name = f"cluster_id_{identity_percent}"

        if use_mmseqs2:
            cluster_mapping = run_mmseqs2_clustering(
                input_fasta_path=input_fasta_path,
                output_directory=output_directory,
                min_sequence_identity=threshold,
                coverage=coverage,
            )
        else:
            cluster_mapping = cluster_sequences_by_kmers(
                dataset=clustered_dataset,
                min_sequence_similarity=threshold,
                id_column=id_column,
            )

        clustered_dataset[column_name] = clustered_dataset[id_column].map(
            cluster_mapping
        )

        cluster_sizes = clustered_dataset[column_name].value_counts()
        summary_records.append(
            {
                "threshold": f"{identity_percent}%",
                "method": clustering_method,
                "total_clusters": len(cluster_sizes),
                "singleton_clusters": int((cluster_sizes == 1).sum()),
                "largest_cluster_size": int(cluster_sizes.max()),
                "median_cluster_size": float(cluster_sizes.median()),
            }
        )

    return clustered_dataset, pd.DataFrame(summary_records)
