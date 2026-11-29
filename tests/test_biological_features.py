"""Check biological descriptor definitions and sequence edge cases."""

import unittest

import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from src.features import calculate_biological_features, extract_biological_features


class BiologicalFeatureTests(unittest.TestCase):
    def test_global_properties_match_protein_analysis(self):
        sequence = "ACDEFGHIKLMNPQRSTVWY"
        features = calculate_biological_features(sequence)
        protein_analysis = ProteinAnalysis(sequence)
        self.assertAlmostEqual(features["global_gravy"], protein_analysis.gravy())
        self.assertAlmostEqual(features["global_aromaticity"], 3 / 20)
        self.assertAlmostEqual(features["global_ivywrel_fraction"], 7 / 20)
        self.assertAlmostEqual(features["global_arginine_basic_ratio"], 0.5)
        self.assertAlmostEqual(features["global_helix_propensity_fraction"], 5 / 20)
        self.assertAlmostEqual(features["global_turn_propensity_fraction"], 5 / 20)
        self.assertAlmostEqual(features["global_sheet_propensity_fraction"], 7 / 20)

    def test_terminal_regions_are_not_diluted_by_core(self):
        features = calculate_biological_features("A" * 60 + "G" * 80 + "C" * 60)
        self.assertEqual(features["n_terminal_composition_A"], 1)
        self.assertEqual(features["core_composition_G"], 1)
        self.assertEqual(features["c_terminal_composition_C"], 1)
        short_features = calculate_biological_features("ACD")
        self.assertEqual(short_features["n_terminal_composition_A"], 1)
        self.assertEqual(short_features["core_composition_C"], 1)
        self.assertEqual(short_features["c_terminal_composition_D"], 1)

    def test_cysteine_spacing_and_terminal_boundary(self):
        features = calculate_biological_features("C" + "A" * 59 + "C" + "A" * 9 + "C")
        self.assertEqual(features["cysteine_count"], 3)
        self.assertEqual(features["cysteine_count_is_odd"], 1)
        self.assertEqual(features["cysteine_c_terminal_60_count"], 2)
        self.assertEqual(features["cysteine_has_pair"], 1)
        self.assertEqual(features["cysteine_last_two_spacing"], 10)
        self.assertEqual(features["cysteine_last_relative_position"], 1)
        single_features = calculate_biological_features("ACAAA")
        self.assertEqual(single_features["cysteine_last_two_spacing"], 0)
        self.assertEqual(single_features["cysteine_has_pair"], 0)

    def test_overlapping_motifs_are_averaged_and_windows_clipped(self):
        features = calculate_biological_features("GASAGASAG")
        self.assertEqual(features["motif_candidate_count"], 2)
        self.assertAlmostEqual(features["motif_mean_serine_relative_position"], 5 / 9)
        self.assertEqual(features["motif_mean_c_terminal_distance"], 4)
        self.assertAlmostEqual(
            features["motif_mean_window_gravy"], ProteinAnalysis("GASAGASAG").gravy()
        )
        self.assertEqual(features["motif_mean_window_aromaticity"], 0)
        aromatic_features = calculate_biological_features("FWYHGASAG")
        self.assertAlmostEqual(aromatic_features["motif_mean_window_aromaticity"], 3 / 9)
        self.assertAlmostEqual(aromatic_features["motif_mean_window_aromatic_with_histidine_fraction"], 4 / 9)

    def test_reduced_pairs_preserve_direction_and_normalization(self):
        features = calculate_biological_features("AKD")
        pair_features = {name: value for name, value in features.items() if name.startswith("dipeptide_")}
        self.assertEqual(len(pair_features), 36)
        self.assertEqual(features["dipeptide_hydrophobic_basic"], 0.5)
        self.assertEqual(features["dipeptide_basic_acidic"], 0.5)
        self.assertEqual(features["dipeptide_basic_hydrophobic"], 0)
        self.assertAlmostEqual(sum(pair_features.values()), 1)

    def test_absent_patterns_and_short_sequences_are_finite(self):
        for sequence in ("A", "CC", "RK", "GASAG", "ACDEFGHIKLMNPQRSTVWY"):
            with self.subTest(sequence=sequence):
                features = calculate_biological_features(sequence)
                self.assertEqual(len(features), 142)
                self.assertTrue(np.isfinite(list(features.values())).all())
        features = calculate_biological_features("A")
        self.assertEqual(features["motif_candidate_count"], 0)
        self.assertEqual(features["cysteine_last_relative_position"], 0)
        self.assertEqual(features["global_arginine_basic_ratio"], 0)
        self.assertEqual(features["dipeptide_hydrophobic_hydrophobic"], 0)

    def test_invalid_sequences_are_rejected_and_lowercase_is_normalized(self):
        for sequence in ("", None, float("nan"), "AXC", "A C", "AC*", "A-C"):
            with self.subTest(sequence=sequence), self.assertRaises(ValueError):
                calculate_biological_features(sequence)
        self.assertEqual(calculate_biological_features("acd"), calculate_biological_features("ACD"))

    def test_table_preserves_index_and_empty_schema_without_mutation(self):
        dataset = pd.DataFrame({"protein_sequence": ["ACD", "GASAG"]}, index=[8, 3])
        original_dataset = dataset.copy(deep=True)
        features = extract_biological_features(dataset, sequence_column="protein_sequence")
        self.assertEqual(features.shape, (2, 142))
        self.assertEqual(features.index.tolist(), [8, 3])
        pd.testing.assert_frame_equal(dataset, original_dataset)
        empty_features = extract_biological_features(dataset.iloc[:0], "protein_sequence")
        self.assertEqual(empty_features.shape, (0, 142))
        self.assertEqual(features.columns.tolist(), empty_features.columns.tolist())


if __name__ == "__main__":
    unittest.main()
