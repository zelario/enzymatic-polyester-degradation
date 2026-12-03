from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC


def evaluate_homology_models(
    features: np.ndarray | pd.DataFrame,
    target: pd.Series,
    cluster_groups: pd.Series,
    cross_validation_folds: int = 5,
    random_seed: int = 42,
    model_names: list[str] | None = None,
    pca_components: int | float | None = None,
) -> pd.DataFrame:
    """Evaluate classifiers using StratifiedGroupKFold to prevent homology leakage.

    Used in: notebooks/03_features_models.ipynb & 04_embeddings_trained_models.ipynb

    All scaling and optional PCA are fitted strictly inside each training fold.

    Parameters
    ----------
    features : array-like or pandas.DataFrame
        Input feature or embedding matrix.
    target : pandas.Series
        Binary target labels (1 = PETase, 0 = negative control).
    cluster_groups : pandas.Series
        Sequence cluster IDs used for group-aware cross-validation.
    cross_validation_folds : int, optional
        Number of StratifiedGroupKFold splits (default is 5).
    random_seed : int, optional
        Random seed for fold shuffling and models (default is 42).
    model_names : list of str or None, optional
        Subset of models to evaluate; if None, evaluates all 3 models.
    pca_components : int, float, or None, optional
        Number of PCA components applied inside each fold (default is None).

    Returns
    -------
    results_df : pandas.DataFrame
        Mean evaluation metrics (accuracy, precision, recall, f1_score, roc_auc) per model.
    """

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
                max_iter=100,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=random_seed,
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
    """Evaluate models across 70%, 50%, and 30% sequence identity cluster splits.

    Used in: notebooks/03_features_models.ipynb & 04_embeddings_trained_models.ipynb

    Parameters
    ----------
    features : array-like or pandas.DataFrame
        Input feature or embedding matrix.
    target : pandas.Series
        Binary target labels.
    dataset : pandas.DataFrame
        Dataset containing cluster_id_<pct> columns.
    identity_thresholds : tuple of int, optional
        Sequence identity thresholds to evaluate (default is (70, 50, 30)).
    cross_validation_folds : int, optional
        Number of cross-validation folds (default is 5).
    random_seed : int, optional
        Random seed (default is 42).
    model_names : list of str or None, optional
        Subset of models to evaluate (default is None).
    pca_components : int, float, or None, optional
        Optional PCA components inside each fold (default is None).

    Returns
    -------
    all_results : pandas.DataFrame
        Combined evaluation metrics across all thresholds and models.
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


def compute_projected_feature_importance(
    features_df: pd.DataFrame,
    target: pd.Series,
    cluster_groups: pd.Series,
    pca_components: int | None = 30,
    cross_validation_folds: int = 5,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Compute Logistic Regression feature weights across folds at 30% identity.

    Used in: notebooks/03_features_models.ipynb

    When pca_components is set, projects weights from PCA space back to the
    original features (pca.components_.T @ lr.coef_[0]) inside each training fold.
    When pca_components is None, uses direct standardized LR coefficients.

    Parameters
    ----------
    features_df : pandas.DataFrame
        Input manual biological feature matrix.
    target : pandas.Series
        Binary target labels.
    cluster_groups : pandas.Series
        Cluster IDs (typically cluster_id_30).
    pca_components : int or None, optional
        Number of PCA components, or None for no PCA (default is 30).
    cross_validation_folds : int, optional
        Number of cross-validation folds (default is 5).
    random_seed : int, optional
        Random seed (default is 42).

    Returns
    -------
    importance_df : pandas.DataFrame
        Features ranked by absolute mean weight with mean_weight and std_weight.
    """

    cross_validator = StratifiedGroupKFold(
        n_splits=cross_validation_folds, shuffle=True, random_state=random_seed
    )
    feature_names = list(features_df.columns)
    fold_weights = []

    for train_idx, _ in cross_validator.split(
        features_df, target, groups=cluster_groups
    ):
        steps = [StandardScaler()]
        if pca_components is not None:
            steps.append(PCA(n_components=pca_components, random_state=random_seed))
        steps.append(LogisticRegression(max_iter=1000, C=1.0, random_state=random_seed))
        pipeline = make_pipeline(*steps)
        pipeline.fit(features_df.iloc[train_idx], target.iloc[train_idx])

        lr_step = pipeline.named_steps["logisticregression"]
        if pca_components is not None:
            pca_step = pipeline.named_steps["pca"]
            projected_weights = pca_step.components_.T @ lr_step.coef_[0]
        else:
            projected_weights = lr_step.coef_[0]
        fold_weights.append(projected_weights)

    weights_matrix = np.vstack(fold_weights)
    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_weight": weights_matrix.mean(axis=0),
                "std_weight": weights_matrix.std(axis=0),
                "abs_mean_weight": np.abs(weights_matrix.mean(axis=0)),
            }
        )
        .sort_values("abs_mean_weight", ascending=False)
        .reset_index(drop=True)
    )

    return importance_df


def evaluate_30_percent_stability(
    features: np.ndarray | pd.DataFrame,
    target: pd.Series,
    cluster_groups: pd.Series,
    pca_components: int,
    cross_validation_folds: int = 5,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Compute per-fold metrics at 30% identity to measure fold-to-fold stability.

    Used in: notebooks/05_model_comparison.ipynb

    Parameters
    ----------
    features : array-like or pandas.DataFrame
        Input feature or embedding matrix.
    target : pandas.Series
        Binary target labels.
    cluster_groups : pandas.Series
        Cluster IDs at 30% sequence identity.
    pca_components : int
        Number of PCA components applied inside each fold.
    cross_validation_folds : int, optional
        Number of cross-validation folds (default is 5).
    random_seed : int, optional
        Random seed (default is 42).

    Returns
    -------
    stability_df : pandas.DataFrame
        Summary table with f1_mean, f1_std, roc_auc_mean, roc_auc_std, and accuracy_mean.
    """

    cross_validator = StratifiedGroupKFold(
        n_splits=cross_validation_folds, shuffle=True, random_state=random_seed
    )
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            PCA(n_components=pca_components, random_state=random_seed),
            LogisticRegression(max_iter=1000, C=1.0, random_state=random_seed),
        ),
        "Histogram Gradient Boosting": make_pipeline(
            StandardScaler(),
            PCA(n_components=pca_components, random_state=random_seed),
            HistGradientBoostingClassifier(
                max_iter=100,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=random_seed,
            ),
        ),
        "SVM (RBF)": make_pipeline(
            StandardScaler(),
            PCA(n_components=pca_components, random_state=random_seed),
            SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_seed),
        ),
    }

    records = []
    for model_name, pipeline in models.items():
        cv_results = cross_validate(
            pipeline,
            features,
            target,
            groups=cluster_groups,
            cv=cross_validator,
            scoring=["f1", "roc_auc", "accuracy"],
        )
        records.append(
            {
                "model": model_name,
                "f1_mean": round(float(cv_results["test_f1"].mean()), 4),
                "f1_std": round(float(cv_results["test_f1"].std()), 4),
                "roc_auc_mean": round(float(cv_results["test_roc_auc"].mean()), 4),
                "roc_auc_std": round(float(cv_results["test_roc_auc"].std()), 4),
                "accuracy_mean": round(float(cv_results["test_accuracy"].mean()), 4),
            }
        )
    return pd.DataFrame(records)


def collect_out_of_fold_predictions(
    features: np.ndarray | pd.DataFrame,
    target: pd.Series,
    cluster_groups: pd.Series,
    model_type: str,
    pca_components: int,
    cross_validation_folds: int = 5,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect out-of-fold predictions and confidence scores for a selected model.

    Used in: notebooks/06_biological_interpretation.ipynb

    Parameters
    ----------
    features : array-like or pandas.DataFrame
        Input feature or embedding matrix.
    target : pandas.Series
        Binary target labels.
    cluster_groups : pandas.Series
        Cluster IDs for StratifiedGroupKFold.
    model_type : str
        Either "logistic_regression" or "svm_rbf".
    pca_components : int, optional
        Number of PCA components inside each fold (default is 30).
    cross_validation_folds : int, optional
        Number of cross-validation folds (default is 5).
    random_seed : int, optional
        Random seed (default is 42).

    Returns
    -------
    predictions_df : pandas.DataFrame
        Out-of-fold fold_id, prediction, and confidence_score aligned to row_index.
    fold_metrics_df : pandas.DataFrame
        Per-fold positive counts, F1-score, and ROC-AUC.
    """

    cross_validator = StratifiedGroupKFold(
        n_splits=cross_validation_folds, shuffle=True, random_state=random_seed
    )
    feature_values = np.asarray(features)
    target_values = np.asarray(target)

    oof_rows = []
    fold_rows = []

    for fold_index, (train_idx, test_idx) in enumerate(
        cross_validator.split(feature_values, target_values, groups=cluster_groups),
        start=1,
    ):
        if model_type == "logistic_regression":
            estimator = LogisticRegression(
                max_iter=1000, C=1.0, random_state=random_seed
            )
        elif model_type == "svm_rbf":
            estimator = SVC(
                kernel="rbf", C=1.0, gamma="scale", random_state=random_seed
            )
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

        pipeline = make_pipeline(
            StandardScaler(),
            PCA(n_components=pca_components, random_state=random_seed),
            estimator,
        )
        pipeline.fit(feature_values[train_idx], target_values[train_idx])

        predicted_labels = pipeline.predict(feature_values[test_idx])
        if model_type == "logistic_regression":
            confidence_scores = pipeline.predict_proba(feature_values[test_idx])[:, 1]
        else:
            confidence_scores = pipeline.decision_function(feature_values[test_idx])

        y_test = target_values[test_idx]
        fold_rows.append(
            {
                "fold": fold_index,
                "test_size": len(test_idx),
                "test_positives": int(y_test.sum()),
                "test_positive_rate": round(float(y_test.mean()), 4),
                "f1_score": round(float(f1_score(y_test, predicted_labels)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, confidence_scores)), 4),
                "accuracy": round(float(accuracy_score(y_test, predicted_labels)), 4),
            }
        )

        for row_idx, pred_label, score in zip(
            test_idx, predicted_labels, confidence_scores
        ):
            oof_rows.append(
                {
                    "row_index": int(row_idx),
                    "fold": fold_index,
                    "predicted_label": int(pred_label),
                    "confidence_score": float(score),
                }
            )

    predictions_df = (
        pd.DataFrame(oof_rows).sort_values("row_index").set_index("row_index")
    )
    fold_metrics_df = pd.DataFrame(fold_rows)
    return predictions_df, fold_metrics_df


def fit_final_pet_models(
    train_features: pd.DataFrame | np.ndarray,
    train_embeddings: np.ndarray,
    train_labels: pd.Series | np.ndarray,
    features_pca_components: int = 30,
    embeddings_pca_components: int = 50,
    random_seed: int = 42,
):
    """Fit the two final selected PET models on 100% of the harmonized dataset.

    Used in: notebooks/05_model_comparison.ipynb, 07_external_generalization.ipynb & 08_cross_polymer_zeroshot.ipynb

    Parameters
    ----------
    train_features : pandas.DataFrame or numpy.ndarray
        Manual biological features matrix.
    train_embeddings : numpy.ndarray
        Frozen ESM-2 embedding matrix.
    train_labels : pandas.Series or numpy.ndarray
        Binary PET degradation labels.
    features_pca_components : int, optional
        PCA components for Logistic Regression (default is 30).
    embeddings_pca_components : int, optional
        PCA components for RBF SVM (default is 50).
    random_seed : int, optional
        Random seed (default is 42).

    Returns
    -------
    features_pipeline : sklearn.pipeline.Pipeline
        Fitted StandardScaler + PCA + LogisticRegression pipeline.
    embeddings_pipeline : sklearn.pipeline.Pipeline
        Fitted StandardScaler + PCA + SVC pipeline.
    """

    features_pipeline = make_pipeline(
        StandardScaler(),
        PCA(n_components=features_pca_components, random_state=random_seed),
        LogisticRegression(max_iter=1000, C=1.0, random_state=random_seed),
    )
    embeddings_pipeline = make_pipeline(
        StandardScaler(),
        PCA(n_components=embeddings_pca_components, random_state=random_seed),
        SVC(kernel="rbf", C=1.0, random_state=random_seed),
    )

    features_pipeline.fit(train_features, train_labels)
    embeddings_pipeline.fit(train_embeddings, train_labels)
    return features_pipeline, embeddings_pipeline


def save_final_pet_models(
    features_pipeline,
    embeddings_pipeline,
    models_dir: str | Path = Path("models"),
) -> tuple[Path, Path]:
    """Save the two fitted final PET pipelines to disk using joblib.

    Used in: notebooks/05_model_comparison.ipynb, 07_external_generalization.ipynb & 08_cross_polymer_zeroshot.ipynb

    Parameters
    ----------
    features_pipeline : sklearn.pipeline.Pipeline
        Fitted manual-features Logistic Regression pipeline.
    embeddings_pipeline : sklearn.pipeline.Pipeline
        Fitted ESM-2 RBF SVM pipeline.
    models_dir : str or Path, optional
        Directory where .joblib files are saved (default is "models").

    Returns
    -------
    features_path : Path
        Path to the saved features pipeline.
    embeddings_path : Path
        Path to the saved embeddings pipeline.
    """
    output_dir = Path(models_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    features_path = output_dir / "pet_features_lr.joblib"
    embeddings_path = output_dir / "pet_embeddings_svm.joblib"
    joblib.dump(features_pipeline, features_path)
    joblib.dump(embeddings_pipeline, embeddings_path)
    return features_path, embeddings_path


def load_final_pet_models(
    models_dir: str | Path = Path("models"),
):
    """Load the two pre-trained final PET pipelines from disk.

    Used in: notebooks/05_model_comparison.ipynb, 07_external_generalization.ipynb & 08_cross_polymer_zeroshot.ipynb

    Parameters
    ----------
    models_dir : str or Path, optional
        Directory containing pet_features_lr.joblib and pet_embeddings_svm.joblib.

    Returns
    -------
    features_pipeline : sklearn.pipeline.Pipeline
        Pre-trained manual-features Logistic Regression pipeline.
    embeddings_pipeline : sklearn.pipeline.Pipeline
        Pre-trained ESM-2 RBF SVM pipeline.
    """
    input_dir = Path(models_dir)
    features_pipeline = joblib.load(input_dir / "pet_features_lr.joblib")
    embeddings_pipeline = joblib.load(input_dir / "pet_embeddings_svm.joblib")
    return features_pipeline, embeddings_pipeline


def score_external_dataset(
    external_dataset: pd.DataFrame,
    external_features: pd.DataFrame | np.ndarray,
    external_embeddings: np.ndarray,
    features_pipeline,
    embeddings_pipeline,
) -> pd.DataFrame:
    """Score an external dataset with both pre-trained PET pipelines.

    Used in: notebooks/05_model_comparison.ipynb, 07_external_generalization.ipynb & 08_cross_polymer_zeroshot.ipynb

    Parameters
    ----------
    external_dataset : pandas.DataFrame
        Metadata DataFrame for the external sequences.
    external_features : pandas.DataFrame or numpy.ndarray
        Manual biological features for the external sequences.
    external_embeddings : numpy.ndarray
        Frozen ESM-2 embeddings for the external sequences.
    features_pipeline : sklearn.pipeline.Pipeline
        Pre-trained manual-features pipeline.
    embeddings_pipeline : sklearn.pipeline.Pipeline
        Pre-trained ESM-2 embeddings pipeline.

    Returns
    -------
    scored : pandas.DataFrame
        Copy of external_dataset with predictions and confidence scores for both models.
    """
    scored = external_dataset.copy()
    scored["features_pred"] = features_pipeline.predict(external_features)
    scored["features_score"] = features_pipeline.predict_proba(external_features)[:, 1]
    scored["embeddings_pred"] = embeddings_pipeline.predict(external_embeddings)
    scored["embeddings_score"] = embeddings_pipeline.decision_function(
        external_embeddings
    )
    return scored
