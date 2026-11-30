# ==============================================================================
# Used in: notebooks/00_scope_exploration.ipynb
# ==============================================================================

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def evaluate_baseline_models(
    features: pd.DataFrame,
    target: pd.Series,
    cross_validation_folds: int = 5,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Evaluates baseline classifiers using Stratified K-Fold cross-validation.
    Returns a comparative summary table with mean performance metrics.
    """
    cross_validator = StratifiedKFold(
        n_splits=cross_validation_folds, shuffle=True, random_state=random_seed
    )
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    candidate_models = {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=random_seed),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=random_seed
        ),
    }

    benchmark_records = []
    for model_name, classifier in candidate_models.items():
        cross_validation_results = cross_validate(
            classifier,
            features,
            target,
            cv=cross_validator,
            scoring=metric_names,
        )

        benchmark_records.append(
            {
                "model": model_name,
                "accuracy": round(
                    float(np.mean(cross_validation_results["test_accuracy"])), 4
                ),
                "precision": round(
                    float(np.mean(cross_validation_results["test_precision"])), 4
                ),
                "recall": round(
                    float(np.mean(cross_validation_results["test_recall"])), 4
                ),
                "f1_score": round(
                    float(np.mean(cross_validation_results["test_f1"])), 4
                ),
                "roc_auc": round(
                    float(np.mean(cross_validation_results["test_roc_auc"])), 4
                ),
            }
        )

    return pd.DataFrame(benchmark_records)


# ==============================================================================
# Used in: notebooks/03_features_models.ipynb
# Used in: notebooks/04_embeddings_trained_models.ipynb
# Used in: notebooks/05_model_audit.ipynb
# ==============================================================================


def build_homology_classifiers(random_seed: int = 42) -> dict:
    """Build fresh pipelines with the shared fixed evaluation settings."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.svm import SVC

    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, C=1.0, random_state=random_seed),
        ),
        "Histogram Gradient Boosting": make_pipeline(
            HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.05, max_depth=5, random_state=random_seed
            )
        ),
        "SVM (RBF)": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_seed),
        ),
    }


def evaluate_homology_models(
    features: np.ndarray | pd.DataFrame,
    target: pd.Series,
    cluster_groups: pd.Series,
    cross_validation_folds: int = 5,
    random_seed: int = 42,
    model_names: list[str] | None = None,
) -> pd.DataFrame:
    """
    Evaluates classifiers using StratifiedGroupKFold to prevent homology leakage.
    All scaling is fitted strictly inside each training fold via Pipeline.
    SVM ROC-AUC uses decision scores without an internal calibration split.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    cross_validator = StratifiedGroupKFold(
        n_splits=cross_validation_folds, shuffle=True, random_state=random_seed
    )
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    candidate_models = build_homology_classifiers(random_seed=random_seed)

    if model_names is not None:
        candidate_models = {
            name: clf for name, clf in candidate_models.items() if name in model_names
        }

    evaluation_records = []
    for model_name, classifier in candidate_models.items():
        cv_results = cross_validate(
            classifier,
            features,
            target,
            groups=cluster_groups,
            cv=cross_validator,
            scoring=metric_names,
        )
        evaluation_records.append(
            {
                "model": model_name,
                "accuracy": round(float(np.mean(cv_results["test_accuracy"])), 4),
                "precision": round(float(np.mean(cv_results["test_precision"])), 4),
                "recall": round(float(np.mean(cv_results["test_recall"])), 4),
                "f1_score": round(float(np.mean(cv_results["test_f1"])), 4),
                "roc_auc": round(float(np.mean(cv_results["test_roc_auc"])), 4),
            }
        )

    return pd.DataFrame(evaluation_records)


def evaluate_across_identity_thresholds(
    features: np.ndarray | pd.DataFrame,
    target: pd.Series,
    dataset: pd.DataFrame,
    identity_thresholds: tuple[int, ...] = (70, 50, 30),
    cross_validation_folds: int = 5,
    random_seed: int = 42,
    model_names: list[str] | None = None,
) -> pd.DataFrame:
    """
    Runs StratifiedGroupKFold evaluation across multiple MMseqs2 identity thresholds.
    """
    all_results = []
    for threshold in identity_thresholds:
        cluster_column = f"cluster_id_{threshold}"
        threshold_results = evaluate_homology_models(
            features=features,
            target=target,
            cluster_groups=dataset[cluster_column],
            cross_validation_folds=cross_validation_folds,
            random_seed=random_seed,
            model_names=model_names,
        )
        threshold_results.insert(0, "identity_threshold", f"{threshold}%")
        all_results.append(threshold_results)

    return pd.concat(all_results, ignore_index=True)


# ==============================================================================
# Used in: notebooks/05_model_audit.ipynb
# ==============================================================================


def describe_group_folds(
    target: pd.Series,
    cluster_groups: pd.Series,
    random_seeds: tuple[int, ...] = (42, 123, 999),
) -> pd.DataFrame:
    """Describe label balance and group separation in each five-fold partition."""
    import hashlib

    from sklearn.model_selection import StratifiedGroupKFold

    records = []
    for random_seed in random_seeds:
        cross_validator = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=random_seed
        )
        for fold_number, (training_positions, validation_positions) in enumerate(
            cross_validator.split(np.zeros(len(target)), target, cluster_groups), start=1
        ):
            training_groups = set(cluster_groups.iloc[training_positions])
            validation_groups = set(cluster_groups.iloc[validation_positions])
            if training_groups & validation_groups:
                raise ValueError("Training and validation groups overlap.")
            validation_target = target.iloc[validation_positions]
            if validation_target.nunique() != 2:
                raise ValueError("Every validation fold must contain both labels.")
            records.append(
                {
                    "seed": random_seed,
                    "fold": fold_number,
                    "training_size": len(training_positions),
                    "validation_size": len(validation_positions),
                    "validation_positives": int(validation_target.sum()),
                    "validation_negatives": int((validation_target == 0).sum()),
                    "validation_positive_fraction": float(validation_target.mean()),
                    "validation_group_count": len(validation_groups),
                    "validation_positions_sha256": hashlib.sha256(
                        np.asarray(validation_positions, dtype="<i8").tobytes()
                    ).hexdigest(),
                }
            )
    return pd.DataFrame(records)


def evaluate_training_validation_gaps(
    features: np.ndarray | pd.DataFrame,
    target: pd.Series,
    cluster_groups: pd.Series,
    model_name: str,
    representation: str,
    configuration: str = "Baseline",
    random_seeds: tuple[int, ...] = (42, 123, 999),
    inverse_regularization_strength: float = 1.0,
    principal_component_count: int | None = None,
) -> pd.DataFrame:
    """Retain train and held-out scores for fixed, diagnostic configurations.

    All learned preprocessing stays inside each pipeline. Configurations
    are not selected using these scores; selecting a final configuration
    requires inner group-aware validation and a separate outer evaluation.
    """
    from sklearn.decomposition import PCA
    from sklearn.metrics import (
        f1_score,
        make_scorer,
        matthews_corrcoef,
        precision_score,
        recall_score,
    )
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import Pipeline

    if len(features) != len(target) or len(target) != len(cluster_groups):
        raise ValueError("Features, labels, and groups must have equal row counts.")
    for values in (features, cluster_groups):
        if isinstance(values, (pd.Series, pd.DataFrame)) and not values.index.equals(target.index):
            raise ValueError("Feature, label, and group indices must match in order.")
    if not np.isfinite(np.asarray(features)).all():
        raise ValueError("All feature values must be finite.")
    describe_group_folds(target, cluster_groups, random_seeds=random_seeds)

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1_score": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        "mcc": make_scorer(matthews_corrcoef),
        "average_precision": "average_precision",
    }
    fold_records = []
    for random_seed in random_seeds:
        classifier = build_homology_classifiers(random_seed=random_seed)[model_name]
        if model_name in ("Logistic Regression", "SVM (RBF)"):
            classifier.steps[-1][1].set_params(C=inverse_regularization_strength)
        if principal_component_count is not None:
            classifier = Pipeline(
                [
                    ("standardscaler", StandardScaler()),
                    ("pca", PCA(n_components=principal_component_count, svd_solver="full")),
                    classifier.steps[-1],
                ]
            )
        cross_validator = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=random_seed
        )
        fold_positions = list(cross_validator.split(features, target, cluster_groups))
        scores = cross_validate(
            classifier,
            features,
            target,
            cv=fold_positions,
            scoring=scoring,
            return_train_score=True,
            return_estimator=True,
            error_score="raise",
        )
        for fold_index, (training_positions, validation_positions) in enumerate(fold_positions):
            record = {
                "representation": representation,
                "model": model_name,
                "configuration": configuration,
                "seed": random_seed,
                "fold": fold_index + 1,
                "training_size": len(training_positions),
                "validation_size": len(validation_positions),
                "feature_count": features.shape[1],
                "retained_feature_count": principal_component_count or features.shape[1],
            }
            for metric_name in scoring:
                record[f"training_{metric_name}"] = scores[f"train_{metric_name}"][fold_index]
                record[f"validation_{metric_name}"] = scores[f"test_{metric_name}"][fold_index]
                record[f"gap_{metric_name}"] = (
                    record[f"training_{metric_name}"] - record[f"validation_{metric_name}"]
                )
            fitted_classifier = scores["estimator"][fold_index]
            validation_features = (
                features.iloc[validation_positions]
                if isinstance(features, pd.DataFrame)
                else features[validation_positions]
            )
            record["validation_predicted_positives"] = int(
                fitted_classifier.predict(validation_features).sum()
            )
            fold_records.append(record)
    return pd.DataFrame(fold_records)
