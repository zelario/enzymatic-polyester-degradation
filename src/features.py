# ==============================================================================
# Used in: notebooks/00_scope_exploration.ipynb
# ==============================================================================

import pandas as pd

STANDARD_AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")


def calculate_amino_acid_composition(sequence: str) -> dict:
    """
    Calculates the relative frequency of each of the 20 standard amino acids in a sequence.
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
    """
    Extracts sequence length and 20-dimensional amino acid composition features from a dataset.
    """
    composition_records = [
        calculate_amino_acid_composition(seq) for seq in dataset[sequence_column]
    ]
    features_dataframe = pd.DataFrame(composition_records, index=dataset.index)
    features_dataframe["sequence_length"] = dataset[sequence_column].str.len()

    return features_dataframe


# ==============================================================================
# Used in: notebooks/03_features_models.ipynb
# ==============================================================================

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
    """Calculate composition-based proxies, not measured stability or structure."""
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
    """Use nonoverlapping terminal regions of up to 60 residues and the remaining core.

    For short sequences, each terminus uses floor(length / 3) residues.
    Empty regions have zero composition.
    """
    terminal_length = min(60, len(sequence) // 3)
    regions = {
        "n_terminal": sequence[:terminal_length],
        "core": sequence[terminal_length:len(sequence) - terminal_length],
        "c_terminal": sequence[len(sequence) - terminal_length:],
    }
    return {
        f"{region_name}_{feature_name}": feature_value
        for region_name, region_sequence in regions.items()
        for feature_name, feature_value in calculate_amino_acid_composition(
            region_sequence
        ).items()
    }


def calculate_cysteine_features(sequence: str) -> dict:
    """Describe cysteine patterns without inferring actual disulfide bonds.

    Positions are one-based fractions of sequence length. Spacing is the
    index difference between the final two cysteines, or zero if absent.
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
    """Average all GxSxG candidate windows, including overlapping matches.

    Windows extend 10 residues on each side of each candidate serine and
    are clipped at sequence boundaries. No candidate is asserted catalytic.
    Absent motifs produce zeros; motif_candidate_count identifies absence.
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
        window = sequence[max(0, serine_position - 10):serine_position + 11]
        protein_analysis = ProteinAnalysis(window)
        candidate_records.append(
            {
                "motif_mean_serine_relative_position": (serine_position + 1) / len(sequence),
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
            sum(record[feature_name] for record in candidate_records) / len(candidate_records)
            if candidate_records
            else 0.0
        )
    return features


def calculate_reduced_dipeptide_composition(sequence: str) -> dict:
    """Count 36 directed adjacent pairs over six explicit biochemical groups.

    Groups form a complete partition of the 20 standard residues. This is
    a compact grouping chosen for this analysis, not a canonical CTD scale.
    Sequences shorter than two residues have zero pair frequencies.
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
    """Return finite manual features for a nonempty standard protein sequence.

    Lowercase input is normalized. Empty, missing, ambiguous, or nonstandard
    input is rejected rather than silently deleting residues or imputing values.
    Component functions expect the validated uppercase sequence used here.
    """
    if not isinstance(sequence, str) or not sequence:
        raise ValueError("Sequence must be a nonempty string of standard amino acids.")
    sequence = sequence.upper()
    invalid_residues = set(sequence) - set(STANDARD_AMINO_ACIDS)
    if invalid_residues:
        raise ValueError(f"Sequence contains nonstandard residues: {sorted(invalid_residues)}")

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
    """Extract manual features without changing row order, index, or input data."""
    feature_records = [
        calculate_biological_features(sequence) for sequence in dataset[sequence_column]
    ]
    feature_names = list(calculate_biological_features("A"))
    return pd.DataFrame(
        feature_records, index=dataset.index, columns=feature_names, dtype=float
    )
