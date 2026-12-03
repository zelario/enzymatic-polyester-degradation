import pandas as pd

STANDARD_AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")


def calculate_amino_acid_composition(sequence: str) -> dict:
    """Calculate relative frequencies of the 20 standard amino acids for a sequence.

    Used in: notebooks/00_scope_exploration.ipynb

    Parameters
    ----------
    sequence : str
        Amino acid sequence string.

    Returns
    -------
    composition : dict of str to float
        Mapping from composition_<AA> to relative frequency in [0, 1].
    """
    clean_sequence = sequence.upper()
    total_length = len(clean_sequence)

    if total_length == 0:
        return {f"composition_{amino_acid}": 0.0 for amino_acid in STANDARD_AMINO_ACIDS}

    amino_acid_counts = {amino_acid: 0 for amino_acid in STANDARD_AMINO_ACIDS}
    for character in clean_sequence:
        if character in amino_acid_counts:
            amino_acid_counts[character] += 1

    return {
        f"composition_{amino_acid}": amino_acid_counts[amino_acid] / total_length
        for amino_acid in STANDARD_AMINO_ACIDS
    }


def extract_sequence_features(
    dataset: pd.DataFrame, sequence_column: str = "sequence"
) -> pd.DataFrame:
    """Build the baseline sequence-length and amino acid composition feature matrix.

    Used in: notebooks/00_scope_exploration.ipynb

    Parameters
    ----------
    dataset : pandas.DataFrame
        DataFrame containing protein sequences.
    sequence_column : str, optional
        Column name containing amino acid sequences (default is "sequence").

    Returns
    -------
    features_df : pandas.DataFrame
        Numeric feature matrix (sequence_length + 20 AAC columns).
    """
    composition_records = [
        calculate_amino_acid_composition(seq) for seq in dataset[sequence_column]
    ]
    features_dataframe = pd.DataFrame(composition_records, index=dataset.index)
    features_dataframe["sequence_length"] = dataset[sequence_column].str.len()

    return features_dataframe


import math

from Bio.SeqUtils.ProtParam import ProteinAnalysis

REDUCED_AMINO_ACID_GROUPS = {
    "hydrophobic": "AILMV",
    "aromatic": "FWY",
    "polar": "CNQST",
    "basic": "HKR",
    "acidic": "DE",
    "flexible": "GP",
}


def calculate_global_properties(sequence: str) -> dict:
    """Compute global physicochemical and secondary-structure propensity descriptors.

    Used in: notebooks/03_features_models.ipynb

    Parameters
    ----------
    sequence : str
        Amino acid sequence string.

    Returns
    -------
    properties : dict of str to float
        Dictionary of 12 global sequence descriptors (GRAVY, aromaticity, pI, etc.).
    """
    protein_analysis = ProteinAnalysis(sequence)
    helix_fraction, turn_fraction, sheet_fraction = (
        protein_analysis.secondary_structure_fraction()
    )
    basic_residue_count = sequence.count("R") + sequence.count("K")
    return {
        "global_gravy": protein_analysis.gravy(),
        "global_aromaticity": protein_analysis.aromaticity(),
        "global_isoelectric_point": protein_analysis.isoelectric_point(),
        "global_charge_at_ph_7": protein_analysis.charge_at_pH(7.0),
        "global_instability_index": protein_analysis.instability_index(),
        "global_helix_propensity_fraction": helix_fraction,
        "global_turn_propensity_fraction": turn_fraction,
        "global_sheet_propensity_fraction": sheet_fraction,
        "global_ivywrel_fraction": (
            sum(sequence.count(residue) for residue in "IVYWREL") / len(sequence)
        ),
        "global_arginine_basic_ratio": (
            sequence.count("R") / basic_residue_count if basic_residue_count else 0.0
        ),
        "global_proline_fraction": sequence.count("P") / len(sequence),
        "global_glycine_fraction": sequence.count("G") / len(sequence),
    }


def calculate_regional_composition(sequence: str) -> dict:
    """Compute amino acid composition separately for N-terminal, core, and C-terminal regions.

    Used in: notebooks/03_features_models.ipynb

    Parameters
    ----------
    sequence : str
        Amino acid sequence string.

    Returns
    -------
    regional_features : dict of str to float
        Dictionary of 60 regional amino acid composition features.
    """
    terminal_length = min(60, len(sequence) // 3)
    regions = {
        "n_terminal": sequence[:terminal_length],
        "core": sequence[terminal_length : len(sequence) - terminal_length],
        "c_terminal": sequence[len(sequence) - terminal_length :],
    }
    return {
        f"{region_name}_{feature_name}": feature_value
        for region_name, region_sequence in regions.items()
        for feature_name, feature_value in calculate_amino_acid_composition(
            region_sequence
        ).items()
    }


def calculate_cysteine_features(sequence: str) -> dict:
    """Compute cysteine count, parity, regional enrichment, and spacing descriptors.

    Used in: notebooks/03_features_models.ipynb

    Parameters
    ----------
    sequence : str
        Amino acid sequence string.

    Returns
    -------
    cysteine_features : dict of str to float
        Dictionary of 7 cysteine-pattern features.
    """
    cysteine_positions = [
        position for position, residue in enumerate(sequence) if residue == "C"
    ]
    cysteine_count = len(cysteine_positions)
    last_two_spacing = (
        cysteine_positions[-1] - cysteine_positions[-2] if cysteine_count >= 2 else 0
    )
    return {
        "cysteine_count": cysteine_count,
        "cysteine_count_is_odd": int(cysteine_count % 2 == 1),
        "cysteine_c_terminal_60_count": sequence[-60:].count("C"),
        "cysteine_has_pair": int(cysteine_count >= 2),
        "cysteine_last_two_spacing": last_two_spacing,
        "cysteine_last_two_relative_spacing": last_two_spacing / len(sequence),
        "cysteine_last_relative_position": (
            (cysteine_positions[-1] + 1) / len(sequence) if cysteine_count else 0.0
        ),
    }


def calculate_motif_window_features(sequence: str) -> dict:
    """Summarize candidate GxSxG lipase/esterase motif occurrences and local windows.

    Used in: notebooks/03_features_models.ipynb

    Parameters
    ----------
    sequence : str
        Amino acid sequence string.

    Returns
    -------
    motif_features : dict of str to float
        Dictionary of 6 motif-window descriptors.
    """
    serine_positions = [
        start + 2
        for start in range(len(sequence) - 4)
        if (
            sequence[start] == "G"
            and sequence[start + 2] == "S"
            and sequence[start + 4] == "G"
        )
    ]
    candidate_records = []
    for serine_position in serine_positions:
        window = sequence[max(0, serine_position - 10) : serine_position + 11]
        protein_analysis = ProteinAnalysis(window)
        candidate_records.append(
            {
                "motif_mean_serine_relative_position": (serine_position + 1)
                / len(sequence),
                "motif_mean_c_terminal_distance": len(sequence) - serine_position - 1,
                "motif_mean_window_aromaticity": protein_analysis.aromaticity(),
                "motif_mean_window_aromatic_with_histidine_fraction": (
                    sum(window.count(residue) for residue in "FWYH") / len(window)
                ),
                "motif_mean_window_gravy": protein_analysis.gravy(),
            }
        )

    feature_names = [
        "motif_mean_serine_relative_position",
        "motif_mean_c_terminal_distance",
        "motif_mean_window_aromaticity",
        "motif_mean_window_aromatic_with_histidine_fraction",
        "motif_mean_window_gravy",
    ]
    features = {"motif_candidate_count": len(candidate_records)}
    for feature_name in feature_names:
        features[feature_name] = (
            sum(record[feature_name] for record in candidate_records)
            / len(candidate_records)
            if candidate_records
            else 0.0
        )
    return features


def calculate_reduced_dipeptide_composition(sequence: str) -> dict:
    """Compute directed dipeptide frequencies over 6 biochemical residue groups.

    Used in: notebooks/03_features_models.ipynb

    Parameters
    ----------
    sequence : str
        Amino acid sequence string.

    Returns
    -------
    dipeptide_features : dict of str to float
        Dictionary of 36 reduced-alphabet dipeptide frequencies.
    """
    residue_groups = {
        residue: group_name
        for group_name, residues in REDUCED_AMINO_ACID_GROUPS.items()
        for residue in residues
    }
    pair_counts = {
        f"dipeptide_{first_group}_{second_group}": 0.0
        for first_group in REDUCED_AMINO_ACID_GROUPS
        for second_group in REDUCED_AMINO_ACID_GROUPS
    }
    for first_residue, second_residue in zip(sequence, sequence[1:]):
        pair_name = f"dipeptide_{residue_groups[first_residue]}_{residue_groups[second_residue]}"
        pair_counts[pair_name] += 1.0
    return {
        pair_name: count / max(1, len(sequence) - 1)
        for pair_name, count in pair_counts.items()
    }


def calculate_biological_features(sequence: str) -> dict:
    """Combine all 142 biological sequence descriptors for a single protein sequence.

    Used in: notebooks/03_features_models.ipynb

    Parameters
    ----------
    sequence : str
        Amino acid sequence string.

    Returns
    -------
    biological_features : dict of str to float
        Dictionary containing all 142 sequence-derived features.
    """
    if not isinstance(sequence, str) or not sequence:
        raise ValueError("Sequence must be a nonempty string of standard amino acids.")
    sequence = sequence.upper()
    invalid_residues = set(sequence) - set(STANDARD_AMINO_ACIDS)
    if invalid_residues:
        raise ValueError(
            f"Sequence contains nonstandard residues: {sorted(invalid_residues)}"
        )

    features = {"sequence_length": len(sequence)}
    features.update(calculate_amino_acid_composition(sequence))
    features.update(calculate_global_properties(sequence))
    features.update(calculate_regional_composition(sequence))
    features.update(calculate_cysteine_features(sequence))
    features.update(calculate_motif_window_features(sequence))
    features.update(calculate_reduced_dipeptide_composition(sequence))
    if not all(math.isfinite(value) for value in features.values()):
        raise ValueError("Biological features must contain only finite values.")
    return features


def extract_biological_features(
    dataset: pd.DataFrame, sequence_column: str = "sequence"
) -> pd.DataFrame:
    """Extract the 142-feature biological matrix for all sequences in a DataFrame.

    Used in: notebooks/03_features_models.ipynb

    Parameters
    ----------
    dataset : pandas.DataFrame
        DataFrame containing protein sequences.
    sequence_column : str, optional
        Column name containing amino acid sequences (default is "sequence").

    Returns
    -------
    features_df : pandas.DataFrame
        Numeric feature matrix with 142 biological feature columns.
    """
    feature_records = [
        calculate_biological_features(sequence) for sequence in dataset[sequence_column]
    ]
    feature_names = list(calculate_biological_features("A"))
    return pd.DataFrame(
        feature_records, index=dataset.index, columns=feature_names, dtype=float
    )
