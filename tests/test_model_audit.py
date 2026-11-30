"""Check fold-local preprocessing and audit input alignment."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate

from src.models import describe_group_folds, evaluate_training_validation_gaps


class ModelAuditTests(unittest.TestCase):
    def setUp(self):
        self.features = pd.DataFrame(
            np.random.default_rng(4).normal(size=(50, 4)),
            columns=["charge", "aromaticity", "hydrophobicity", "cysteines"],
        )
        self.features.loc[40:, "charge"] += 20
        self.target = pd.Series([0, 1] * 25)
        self.groups = pd.Series(np.repeat(np.arange(10), 5))

    def test_scaler_and_pca_are_fitted_on_each_training_fold_only(self):
        def validate_fitted_preprocessing(classifier, features, target, **parameters):
            results = cross_validate(classifier, features, target, **parameters)
            for estimator, (training_positions, validation_positions) in zip(
                results["estimator"], parameters["cv"]
            ):
                training_features = features.iloc[training_positions]
                self.assertTrue(
                    set(self.groups.iloc[training_positions]).isdisjoint(
                        self.groups.iloc[validation_positions]
                    )
                )
                scaler = estimator.named_steps["standardscaler"]
                principal_components = estimator.named_steps["pca"]
                np.testing.assert_allclose(scaler.mean_, training_features.mean())
                self.assertEqual(scaler.n_samples_seen_, len(training_positions))
                self.assertEqual(principal_components.n_samples_, len(training_positions))
                np.testing.assert_allclose(
                    principal_components.mean_,
                    scaler.transform(training_features).mean(axis=0),
                    atol=1e-12,
                )
            return results

        with patch("src.models.cross_validate", side_effect=validate_fitted_preprocessing):
            results = evaluate_training_validation_gaps(
                self.features,
                self.target,
                self.groups,
                model_name="Logistic Regression",
                representation="Synthetic preprocessing validation",
                random_seeds=(42,),
                principal_component_count=2,
            )
        self.assertEqual(len(results), 5)
        self.assertTrue(np.isfinite(results.select_dtypes(include="number")).all().all())
        self.assertTrue((results["retained_feature_count"] == 2).all())

    def test_reordered_labels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "indices must match"):
            evaluate_training_validation_gaps(
                self.features,
                self.target.iloc[::-1],
                self.groups,
                model_name="Logistic Regression",
                representation="Misaligned input",
                random_seeds=(42,),
            )

    def test_fold_description_accounts_for_every_sample_once_per_seed(self):
        fold_description = describe_group_folds(self.target, self.groups)
        self.assertEqual(len(fold_description), 15)
        self.assertEqual(
            fold_description.groupby("seed")["validation_size"].sum().tolist(),
            [50, 50, 50],
        )


if __name__ == "__main__":
    unittest.main()
