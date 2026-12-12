import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.feature_extraction import DictVectorizer
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize


def plot_curated_dataset_balance(curated_dataset: pd.DataFrame):
    """Plot class balance and sequence length distributions of the curated dataset.

    Used in: notebooks/01_data_curation.ipynb

    Parameters
    ----------
    curated_dataset : pandas.DataFrame
        Curated dataset containing pet_degradation_label and sequence_length columns.
    """
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))

    label_names = curated_dataset["pet_degradation_label"].map(
        {1: "PET Positive (PAZy)", 0: "Negative Control (UniProt EC 3.1.1.*)"}
    )
    class_counts = label_names.value_counts()
    class_counts.plot(kind="bar", ax=axes[0], color=["#2b5c8f", "#8d99ae"])
    axes[0].set_title("Curated Dataset Class Balance", fontweight="bold")
    axes[0].set_ylabel("Enzyme Count")
    axes[0].tick_params(axis="x", rotation=0)

    plot_frame = curated_dataset.copy()
    plot_frame["Class"] = label_names
    sns.histplot(
        data=plot_frame,
        x="sequence_length",
        hue="Class",
        bins=30,
        kde=True,
        ax=axes[1],
        palette={
            "PET Positive (PAZy)": "#2b5c8f",
            "Negative Control (UniProt EC 3.1.1.*)": "#8d99ae",
        },
    )
    axes[1].set_title("Sequence Length Distribution by Class", fontweight="bold")
    axes[1].set_xlabel("Sequence Length (Amino Acids)")
    axes[1].set_ylabel("Enzyme Count")

    plt.tight_layout()
    plt.show()


def plot_cluster_size_distributions(
    dataset: pd.DataFrame,
    identity_thresholds: list[float] | None = None,
):
    """Plot cluster size distributions across homology identity thresholds.

    Used in: notebooks/02_homology_clustering.ipynb

    Parameters
    ----------
    dataset : pandas.DataFrame
        Clustered dataset with cluster_id_<pct> columns.
    identity_thresholds : tuple of int, optional
        Sequence identity thresholds to plot (default is (70, 50, 30)).
    """
    if identity_thresholds is None:
        identity_thresholds = [0.70, 0.50, 0.30]

    figure, axes = plt.subplots(
        1,
        len(identity_thresholds),
        figsize=(5 * len(identity_thresholds), 4),
        sharey=True,
    )
    if len(identity_thresholds) == 1:
        axes = [axes]

    for axis, threshold in zip(axes, identity_thresholds):
        identity_percent = int(threshold * 100)
        cluster_sizes = dataset[f"cluster_id_{identity_percent}"].value_counts()
        sns.histplot(cluster_sizes, bins=25, ax=axis, color="#2b5c8f")
        axis.set_title(
            f"Cluster Sizes ({identity_percent}% Identity)", fontweight="bold"
        )
        axis.set_xlabel("Sequences per Cluster")
        axis.set_ylabel("Number of Clusters")

    plt.tight_layout()
    plt.show()


def plot_top_clusters_composition(
    dataset: pd.DataFrame,
    identity_thresholds: list[float] | None = None,
    top_n: int = 10,
):
    """Plot stacked bar charts of positives vs. negatives in the largest clusters.

    Used in: notebooks/02_homology_clustering.ipynb

    Parameters
    ----------
    dataset : pandas.DataFrame
        Clustered dataset with pet_degradation_label and cluster_id_<pct> columns.
    identity_thresholds : tuple of int, optional
        Sequence identity thresholds to plot (default is (70, 50, 30)).
    top_n : int, optional
        Number of largest clusters to display per threshold (default is 10).
    """
    if identity_thresholds is None:
        identity_thresholds = [0.70, 0.50, 0.30]

    figure, axes = plt.subplots(
        1,
        len(identity_thresholds),
        figsize=(5.5 * len(identity_thresholds), 4.5),
        sharey=True,
    )
    if len(identity_thresholds) == 1:
        axes = [axes]

    for axis, threshold in zip(axes, identity_thresholds):
        identity_percent = int(threshold * 100)
        cluster_column = f"cluster_id_{identity_percent}"
        counts = (
            dataset.groupby([cluster_column, "pet_degradation_label"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=[1, 0], fill_value=0)
        )
        counts["total"] = counts[1] + counts[0]
        top_clusters = counts.sort_values("total", ascending=False).head(top_n)

        positions = range(len(top_clusters))
        axis.bar(positions, top_clusters[1], label="PET Positive", color="#2a9d8f")
        axis.bar(
            positions,
            top_clusters[0],
            bottom=top_clusters[1],
            label="Negative Control",
            color="#e07a5f",
        )
        axis.set_title(
            f"Top {top_n} Clusters ({identity_percent}% Identity)", fontweight="bold"
        )
        axis.set_xlabel("Cluster Rank")
        axis.set_xticks(list(positions))
        axis.set_xticklabels([str(i + 1) for i in positions])

    axes[0].set_ylabel("Number of Sequences")
    axes[-1].legend(loc="upper right")
    plt.tight_layout()
    plt.show()


def plot_clusters_2d(
    dataset: pd.DataFrame,
    cluster_column: str = "cluster_id_30",
    top_n_clusters: int = 5,
    random_seed: int = 42,
):
    """Project sequences into 2D using normalized 3-mer t-SNE colored by cluster.

    Used in: notebooks/02_homology_clustering.ipynb

    Parameters
    ----------
    dataset : pandas.DataFrame
        Clustered dataset containing sequence and cluster columns.
    cluster_column : str, optional
        Cluster column used for coloring (default is "cluster_id_30").
    top_n_clusters : int, optional
        Number of top clusters to highlight individually (default is 5).
    random_seed : int, optional
        Random seed for t-SNE (default is 42).
    """

    kmer_profiles = [
        Counter(seq[i : i + 3] for i in range(max(len(seq) - 2, 0)))
        for seq in dataset["sequence"]
    ]
    kmer_matrix = normalize(
        DictVectorizer(sparse=True).fit_transform(kmer_profiles), norm="l2"
    ).toarray()
    coords = TSNE(
        n_components=2, perplexity=30, random_state=random_seed, init="pca"
    ).fit_transform(kmer_matrix)

    top_ids = dataset[cluster_column].value_counts().head(top_n_clusters).index.tolist()
    cluster_labels = [
        f"Cluster {cid}" if cid in top_ids else "Other / Small"
        for cid in dataset[cluster_column]
    ]
    class_labels = dataset["pet_degradation_label"].map(
        {1: "PET Positive", 0: "Negative Control"}
    )

    plot_df = pd.DataFrame(
        {
            "t-SNE 1": coords[:, 0],
            "t-SNE 2": coords[:, 1],
            "Cluster": cluster_labels,
            "Class": class_labels,
        }
    )

    sns.set_theme(style="whitegrid", context="notebook")
    figure, axis = plt.subplots(figsize=(9, 6))
    sns.scatterplot(
        data=plot_df,
        x="t-SNE 1",
        y="t-SNE 2",
        hue="Cluster",
        style="Class",
        markers={"PET Positive": "o", "Negative Control": "X"},
        s=65,
        alpha=0.85,
        ax=axis,
    )
    axis.set_title(
        f"2D Sequence Space (t-SNE) Colored by Top {top_n_clusters} Clusters ({cluster_column})",
        fontweight="bold",
        pad=12,
    )
    axis.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    plt.tight_layout()
    plt.show()


def plot_top_feature_importances(
    importance_dataframe: pd.DataFrame,
    top_n: int = 15,
):
    """Plot the top N biological features ranked by absolute projected LR weight.

    Used in: notebooks/03_features_models.ipynb

    Parameters
    ----------
    importance_dataframe : pandas.DataFrame
        Output from compute_projected_feature_importance.
    top_n : int, optional
        Number of top features to display (default is 15).
    """
    sns.set_theme(style="whitegrid", context="notebook")
    top_features = importance_dataframe.head(top_n).iloc[::-1].copy()
    colors = [
        "#2a9d8f" if weight > 0 else "#e07a5f" for weight in top_features["mean_weight"]
    ]

    figure, axis = plt.subplots(figsize=(9, 6))
    axis.barh(top_features["feature"], top_features["mean_weight"], color=colors)
    axis.axvline(0, color="black", linewidth=0.9, linestyle="--")
    axis.set_title(
        f"Top {top_n} Biological Features (Projected Logistic Regression Weights, 30% CV)",
        fontweight="bold",
        pad=12,
    )
    axis.set_xlabel(
        "Mean Projected Weight (+ favors PET Positive, - favors Negative Control)"
    )
    axis.set_ylabel("Feature")
    plt.tight_layout()
    plt.show()


def plot_metric_decay(
    results_dataframe: pd.DataFrame,
    metric: str = "f1_score",
    title: str = "F1-Score Across Homology Splits",
):
    """Plot model performance curves across 70% -> 50% -> 30% sequence identity splits.

    Used in: notebooks/03_features_models.ipynb & 04_embeddings_models.ipynb

    Parameters
    ----------
    results_dataframe : pandas.DataFrame
        Combined evaluation table with identity_threshold, model, and metric columns.
    metric : str, optional
        Metric column to plot on the y-axis (default is "f1_score").
    title : str, optional
        Plot title.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    palette = {
        "Logistic Regression": "#2b5c8f",
        "Histogram Gradient Boosting": "#e07a5f",
        "SVM (RBF)": "#2a9d8f",
    }

    figure, axis = plt.subplots(figsize=(10, 6))
    sns.lineplot(
        data=results_dataframe,
        x="identity_threshold",
        y=metric,
        hue="model",
        style="model",
        markers=True,
        dashes=False,
        linewidth=2.8,
        markersize=9,
        palette=palette,
        ax=axis,
    )

    min_val = max(0.0, results_dataframe[metric].min() - 0.04)
    axis.set_ylim(min_val, 1.02)
    axis.set_title(title, fontweight="bold", pad=12)
    axis.set_xlabel("MMseqs2 Sequence Identity Threshold")
    axis.set_ylabel("Mean 5-Fold Score")
    axis.legend(title="Model", frameon=True, loc="lower left")
    plt.tight_layout()
    plt.show()


def plot_strict_threshold_heatmap(
    results_dataframe: pd.DataFrame,
    threshold: str = "30%",
):
    """Plot a heatmap of all evaluation metrics at a specific identity threshold.

    Used in: notebooks/03_features_models.ipynb & 04_embeddings_models.ipynb

    Parameters
    ----------
    results_dataframe : pandas.DataFrame
        Combined evaluation table across identity thresholds.
    threshold : str, optional
        Identity threshold label to filter (default is "30%").
    """
    sns.set_theme(style="white", context="notebook")
    subset = results_dataframe[
        results_dataframe["identity_threshold"] == threshold
    ].set_index("model")[["accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    subset.columns = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    figure, axis = plt.subplots(figsize=(10, 5))
    sns.heatmap(
        subset,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.8,
        cbar_kws={"label": "Score"},
        ax=axis,
    )
    axis.set_title(f"{threshold} Identity (Strictest Split)", fontweight="bold", pad=12)
    axis.set_xlabel("Metric")
    axis.set_ylabel("")
    axis.tick_params(axis="y", rotation=0)
    plt.tight_layout()
    plt.show()


def plot_representation_comparison(
    comparison_dataframe: pd.DataFrame,
    metric: str = "f1_score",
    threshold: str = "30%",
    title: str = "Features vs. Embeddings (30% Identity)",
):
    """Plot a grouped bar chart comparing manual features vs. embeddings.

    Used in: notebooks/05_model_comparison.ipynb

    Parameters
    ----------
    comparison_dataframe : pandas.DataFrame
        Combined table containing representation, model, and metric columns.
    metric : str, optional
        Metric column to plot (default is "f1_score").
    threshold : str, optional
        Identity threshold label to display (default is "30%").
    title : str, optional
        Plot title.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    subset = comparison_dataframe[
        comparison_dataframe["identity_threshold"] == threshold
    ]

    figure, axis = plt.subplots(figsize=(9, 5))
    bar_plot = sns.barplot(
        data=subset,
        x="model",
        y=metric,
        hue="representation",
        palette=["#2b5c8f", "#2a9d8f"],
        ax=axis,
    )
    for container in bar_plot.containers:
        axis.bar_label(container, fmt="%.3f", padding=4, fontsize=9, fontweight="bold")

    axis.set_ylim(0.0, 1.08)
    axis.set_title(title, fontweight="bold", pad=12)
    axis.set_xlabel("Classifier")
    axis.set_ylabel(metric.replace("_", " ").title())
    axis.legend(title="Representation", frameon=True, loc="lower right")
    plt.tight_layout()
    plt.show()


def plot_external_rates_by_group(
    summary_dataframe: pd.DataFrame,
    group_column: str,
    rate_label: str,
    title: str,
):
    """Plot positive prediction rates (FPR or zero-shot rate) across external groups.

    Used in: notebooks/07_external_generalization.ipynb & 08_cross_polymer_zeroshot.ipynb

    Parameters
    ----------
    summary_dataframe : pandas.DataFrame
        Aggregated table with group_column, features_rate, and embeddings_rate.
    group_column : str
        Column name for biological cohorts or polymer categories.
    rate_label : str
        Y-axis label (e.g., "False Positive Rate (%)").
    title : str
        Plot title.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    melted = summary_dataframe.melt(
        id_vars=[group_column],
        value_vars=["features_rate", "embeddings_rate"],
        var_name="model",
        value_name="rate",
    )
    melted["model"] = melted["model"].map(
        {
            "features_rate": "Manual Features (LR, PCA=30)",
            "embeddings_rate": "Embeddings (SVM, PCA=50)",
        }
    )

    figure, axis = plt.subplots(figsize=(10, 5))
    bar_plot = sns.barplot(
        data=melted,
        x=group_column,
        y="rate",
        hue="model",
        palette=["#2b5c8f", "#2a9d8f"],
        ax=axis,
    )
    for container in bar_plot.containers:
        axis.bar_label(
            container, fmt="%.1f%%", padding=3, fontsize=9, fontweight="bold"
        )

    axis.set_ylim(0, min(115, max(20, melted["rate"].max() * 1.25)))
    axis.set_title(title, fontweight="bold", pad=12)
    axis.set_xlabel("")
    axis.set_ylabel(rate_label)
    axis.tick_params(axis="x", rotation=0)
    wrapped_labels = [
        label.get_text().replace(" (", "\n(").replace(" / ", " /\n")
        for label in axis.get_xticklabels()
    ]
    axis.set_xticks(axis.get_xticks())
    axis.set_xticklabels(wrapped_labels)
    axis.legend(title="Model", frameon=True, loc="upper right")
    plt.tight_layout()
    plt.show()


def plot_feature_block_ablation(ablation_dataframe: pd.DataFrame):
    """Plot F1-score and ROC-AUC across progressive feature blocks at 30% identity.

    Used in: notebooks/03_features_models.ipynb

    Parameters
    ----------
    ablation_dataframe : pandas.DataFrame
        Evaluation table with feature_block, model, f1_score, and roc_auc columns.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    palette = ["#2b5c8f", "#2a9d8f", "#e07a5f"]

    for axis, metric, label in [
        (axes[0], "f1_score", "F1-Score"),
        (axes[1], "roc_auc", "ROC-AUC"),
    ]:
        bar_plot = sns.barplot(
            data=ablation_dataframe,
            x="feature_block",
            y=metric,
            hue="model",
            palette=palette,
            ax=axis,
        )
        for container in bar_plot.containers:
            axis.bar_label(container, fmt="%.3f", padding=3, fontsize=8, fontweight="bold")
        axis.set_ylim(0.0, 1.08)
        axis.set_title(f"{label} by Feature Block (30% Identity)", fontweight="bold", pad=10)
        axis.set_xlabel("")
        axis.set_ylabel(label)
        axis.tick_params(axis="x", rotation=0)
        wrapped = [lbl.get_text().replace(" (", "\n(") for lbl in axis.get_xticklabels()]
        axis.set_xticks(axis.get_xticks())
        axis.set_xticklabels(wrapped)
        axis.legend(title="Classifier", frameon=True, loc="lower right")

    plt.tight_layout()
    plt.show()


def plot_external_model_agreement(
    external_scored: pd.DataFrame,
    features_threshold: float = 0.5,
    embeddings_threshold: float = 0.0,
    save_path=None,
):
    """Plot 4-quadrant score comparison between Manual Features and Embeddings on external negatives.

    Used in: notebooks/07_external_generalization.ipynb

    Parameters
    ----------
    external_scored : pandas.DataFrame
        External dataset with features_score, embeddings_score, features_pred,
        embeddings_pred, and cohort columns.
    features_threshold : float, optional
        Decision threshold for Manual Features LR probability (default is 0.5).
    embeddings_threshold : float, optional
        Decision threshold for Embeddings SVM decision function (default is 0.0).
    save_path : str or Path or None, optional
        If provided, save the figure at 300 DPI to this path.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    figure, axis = plt.subplots(figsize=(10.5, 6.5))

    cohort_palette = {
        "Unseen Microbial Esterases (EC 3.1.1.*)": "#2b5c8f",
        "Eukaryotic Esterases (EC 3.1.1.*)": "#e07a5f",
        "Other Microbial Hydrolases (EC 3.* excl. 3.1.1.*)": "#2a9d8f",
        "Non-Hydrolase Enzymes (EC 1,2,4,5,6)": "#8d99ae",
    }

    sns.scatterplot(
        data=external_scored,
        x="features_score",
        y="embeddings_score",
        hue="cohort",
        hue_order=list(cohort_palette.keys()),
        palette=cohort_palette,
        alpha=0.72,
        s=38,
        edgecolor="white",
        linewidth=0.3,
        ax=axis,
    )

    axis.axvline(
        features_threshold, color="#333333", linestyle="--", linewidth=1.1, alpha=0.8
    )
    axis.axhline(
        embeddings_threshold, color="#333333", linestyle="--", linewidth=1.1, alpha=0.8
    )

    feat_fp = external_scored["features_pred"] == 1
    emb_fp = external_scored["embeddings_pred"] == 1
    n_both_correct = int((~feat_fp & ~emb_fp).sum())
    n_both_wrong = int((feat_fp & emb_fp).sum())
    n_only_feat_wrong = int((feat_fp & ~emb_fp).sum())
    n_only_emb_wrong = int((~feat_fp & emb_fp).sum())
    n_total = len(external_scored)

    y_min, y_max = axis.get_ylim()
    axis.set_xlim(-0.03, 1.03)
    axis.set_ylim(y_min, max(y_max, 1.05))
    y_min, y_max = axis.get_ylim()

    box_style = dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.9)
    axis.text(
        0.02,
        y_max - 0.04 * (y_max - y_min),
        f"Only Embeddings Wrong (TN / FP)\nn = {n_only_emb_wrong}",
        ha="left",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="#111111",
        bbox=box_style,
    )
    axis.text(
        0.98,
        y_max - 0.04 * (y_max - y_min),
        f"Both Wrong (FP / FP)\nn = {n_both_wrong}",
        ha="right",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="#111111",
        bbox=box_style,
    )
    axis.text(
        0.02,
        y_min + 0.04 * (y_max - y_min),
        f"Both Correct (TN / TN)\nn = {n_both_correct}",
        ha="left",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color="#111111",
        bbox=box_style,
    )
    axis.text(
        0.98,
        y_min + 0.04 * (y_max - y_min),
        f"Only Features Wrong (FP / TN)\nn = {n_only_feat_wrong}",
        ha="right",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color="#111111",
        bbox=box_style,
    )

    axis.set_title(
        f"Embeddings Reject {n_only_feat_wrong}/{n_only_feat_wrong + n_both_wrong} "
        f"Manual-Feature False Positives on Unseen Enzymes",
        fontweight="bold",
        fontsize=12,
        pad=22,
    )
    axis.text(
        0.5,
        1.02,
        f"External specificity stress test (n = {n_total:,} unseen Swiss-Prot negatives; "
        f"thresholds: LR >= {features_threshold:.2f}, SVM >= {embeddings_threshold:.2f})",
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.5,
        color="#555555",
    )
    axis.set_xlabel("Manual Features (LR) Predicted Probability")
    axis.set_ylabel("Embeddings (SVM RBF) Decision Score")
    axis.legend(
        title="External Cohort",
        frameon=True,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        fontsize=8.5,
    )
    sns.despine(ax=axis)
    plt.tight_layout()
    if save_path is not None:
        figure.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

