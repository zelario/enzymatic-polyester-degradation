# ==============================================================================
# Used in: notebooks/03_features_models.ipynb & 04_embeddings_trained_models.ipynb
# ==============================================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def evaluate_homology_models(
    features: np.ndarray | pd.DataFrame,
    target: pd.Series,
    cluster_groups: pd.Series,
    cross_validation_folds: int = 5,
    random_seed: int = 42,
    model_names: list[str] | None = None,
    pca_components: int | float | None = None,
) -> pd.DataFrame:
    """
    Evaluates classifiers using StratifiedGroupKFold to prevent homology leakage.
    All scaling and optional PCA are fitted strictly inside each training fold via Pipeline.
    SVM ROC-AUC uses decision scores without an internal calibration split.
    """
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.svm import SVC

    cross_validator = StratifiedGroupKFold(
        n_splits=cross_validation_folds, shuffle=True, random_state=random_seed
    )
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    def _build_pipeline(estimator, scale_always: bool = True):
        steps = []
        if scale_always or pca_components is not None:
            steps.append(StandardScaler())
        if pca_components is not None:
            steps.append(PCA(n_components=pca_components, random_state=random_seed))
        steps.append(estimator)
        return make_pipeline(*steps)

    candidate_models = {
        "Logistic Regression": _build_pipeline(
            LogisticRegression(max_iter=1000, C=1.0, random_state=random_seed),
            scale_always=True,
        ),
        "Histogram Gradient Boosting": _build_pipeline(
            HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.05, max_depth=5, random_state=random_seed
            ),
            scale_always=False,
        ),
        "SVM (RBF)": _build_pipeline(
            SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_seed),
            scale_always=True,
        ),
    }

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
    pca_components: int | float | None = None,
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
            pca_components=pca_components,
        )
        threshold_results.insert(0, "identity_threshold", f"{threshold}%")
        all_results.append(threshold_results)

    return pd.concat(all_results, ignore_index=True)
