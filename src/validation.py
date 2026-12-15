"""Integrity checks for the published PET benchmark and frozen ESM-2 matrices."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.features import STANDARD_AMINO_ACIDS


def validate_dataset(dataset: pd.DataFrame, *, external: bool = False) -> None:
    """Check sequence metadata and, for training, balanced labels and cluster IDs."""
    required = {"protein_id", "sequence", "sequence_length"}
    clusters = ["cluster_id_70", "cluster_id_50", "cluster_id_30"]
    label = "pet_degradation_label"
    if not external:
        required.update([label, *clusters])
    if missing := required.difference(dataset.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if dataset.empty or dataset[sorted(required)].isna().any().any():
        raise ValueError("Empty dataset or missing required values")
    ids = dataset["protein_id"].astype(str)
    seq = dataset["sequence"]
    if ids.str.strip().eq("").any() or ids.duplicated().any() or seq.duplicated().any():
        raise ValueError("Empty ID, duplicate ID or duplicate sequence")
    if not seq.str.fullmatch(f"[{''.join(STANDARD_AMINO_ACIDS)}]+", na=False).all():
        raise ValueError("Invalid amino acid sequence")
    if not seq.str.len().eq(dataset["sequence_length"]).all():
        raise ValueError("Sequence length mismatch")
    if external:
        return
    if dataset[label].value_counts().to_dict() != {0: 317, 1: 317}:
        raise ValueError("Expected 317 positives and 317 putative negatives")
    for column in clusters:
        groups = dataset[column]
        if (
            not pd.api.types.is_integer_dtype(groups)
            or groups.min() < 0
            or groups.nunique() < 5
        ):
            raise ValueError(f"Invalid cluster assignments in {column}")


def load_embeddings(
    dataset: pd.DataFrame, directory: Path, prefix: str = ""
) -> np.ndarray:
    """Verify the complete ID order before returning a numeric layer -1 matrix."""
    validate_dataset(dataset, external=bool(prefix))
    if prefix == "uniprot_external_screening_":
        if "cohort" not in dataset or dataset["cohort"].isna().any():
            raise ValueError("Missing external cohort")
    if prefix == "pazy_non_pet_zeroshot_":
        if (
            "polymer_category" not in dataset
            or dataset["polymer_category"].isna().any()
        ):
            raise ValueError("Missing polymer category")
        if (
            "max_pet_identity" not in dataset
            or not dataset["max_pet_identity"].between(0, 1).all()
        ):
            raise ValueError("Expected fractional max_pet_identity values")
    ids = pd.read_csv(directory / f"{prefix}protein_ids.csv", dtype=str)
    if (
        "protein_id" not in ids
        or ids["protein_id"].tolist() != dataset["protein_id"].astype(str).tolist()
    ):
        raise ValueError("Embedding IDs differ from dataset IDs or row order")
    matrix = np.load(
        directory / f"{prefix}esm2_t33_650M_UR50D_layerneg1.npy", allow_pickle=False
    )
    if matrix.shape != (len(dataset), 1280) or not np.issubdtype(
        matrix.dtype, np.floating
    ):
        raise ValueError(
            f"Unexpected embedding shape or dtype: {matrix.shape}, {matrix.dtype}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite embedding values")
    return matrix
