import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ==============================================================================
# Used in: notebooks/00_scope_exploration.ipynb
# ==============================================================================


def plot_dataset_exploration(dataset: pd.DataFrame):
    """
    Plots the distribution of enzyme sequence lengths and the distribution
    of reported substrate degradation targets (PET, PUR, PLA).
    """
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Sequence length distribution
    sns.histplot(dataset["sequence_length"], bins=30, kde=True, ax=axes[0], color="#2b5c8f")
    axes[0].set_title("Distribution of Enzyme Sequence Lengths", fontweight="bold")
    axes[0].set_xlabel("Sequence Length (Amino Acids)")
    axes[0].set_ylabel("Enzyme Count")

    # Plot 2: Substrate degradation activity counts
    activity_counts = pd.Series(
        {
            "PET reported": dataset["reported_on_pet"].sum(),
            "PUR reported": dataset["reported_on_pur"].sum(),
            "PLA reported": dataset["reported_on_pla"].sum(),
            "None of these reported": (
                dataset[["reported_on_pet", "reported_on_pur", "reported_on_pla"]]
                .eq(0).all(axis=1).sum()
            ),
        }
    )

    activity_counts.plot(kind="bar", ax=axes[1], color=["#e26d5c", "#38b000", "#ffb703", "#8d99ae"])
    axes[1].set_title("Reported Substrates (Counts Can Overlap)", fontweight="bold")
    axes[1].set_ylabel("Enzyme Count")
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.show()


# ==============================================================================
# Used in: notebooks/04_embeddings_trained_models.ipynb
# ==============================================================================


def plot_metric_decay(
    results_dataframe: pd.DataFrame,
    metric: str = "f1_score",
    title: str = "F1-Score Across Homology Splits",
):
    """
    Plots a single large generalization curve for a chosen metric across
    70% -> 50% -> 30% sequence identity thresholds.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    palette = {
        "Logistic Regression": "#2b5c8f",
        "Histogram Gradient Boosting": "#e07a5f",
        "SVM (RBF)": "#2a9d8f",
    }

    figure, axis = plt.subplots(figsize=(8, 5))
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
    """
    Plots a standalone heatmap of all 5 metrics at a given identity threshold.
    """
    sns.set_theme(style="white", context="notebook")
    subset = (
        results_dataframe[results_dataframe["identity_threshold"] == threshold]
        .set_index("model")[["accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    )
    subset.columns = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    figure, axis = plt.subplots(figsize=(8, 4.2))
    sns.heatmap(
        subset,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.75,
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


# ==============================================================================
# Used in: notebooks/01_data_curation.ipynb
# ==============================================================================


def plot_curated_dataset_balance(curated_dataset: pd.DataFrame):
    """
    Plots class balance and sequence length distributions by class for the curated PET dataset.
    """
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))

    label_names = curated_dataset["pet_degradation_label"].map(
        {1: "PET Positive (PAZy)", 0: "Negative Control (UniProt EC 3.1.1.*)"}
    )
    class_counts = label_names.value_counts()
    class_counts.plot(kind="bar", ax=axes[0], color=["#2b5c8f", "#8d99ae"])
    axes[0].set_title("Curated Dataset Class Balance", fontweight="bold")
    axes[0].set_ylabel("Enzyme Count")
    axes[0].tick_params(axis="x", rotation=10)

    plot_frame = curated_dataset.copy()
    plot_frame["Class"] = label_names
    sns.histplot(
        data=plot_frame,
        x="sequence_length",
        hue="Class",
        bins=30,
        kde=True,
        ax=axes[1],
        palette={"PET Positive (PAZy)": "#2b5c8f", "Negative Control (UniProt EC 3.1.1.*)": "#8d99ae"},
    )
    axes[1].set_title("Sequence Length Distribution by Class", fontweight="bold")
    axes[1].set_xlabel("Sequence Length (Amino Acids)")
    axes[1].set_ylabel("Enzyme Count")

    plt.tight_layout()
    plt.show()


# ==============================================================================
# Used in: notebooks/04_embeddings_trained_models.ipynb
# ==============================================================================


def plot_metric_decay(
    results_dataframe: pd.DataFrame,
    metric: str = "f1_score",
    title: str = "F1-Score Across Homology Splits",
):
    """
    Plots a single large generalization curve for a chosen metric across
    70% -> 50% -> 30% sequence identity thresholds.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    palette = {
        "Logistic Regression": "#2b5c8f",
        "Histogram Gradient Boosting": "#e07a5f",
        "SVM (RBF)": "#2a9d8f",
    }

    figure, axis = plt.subplots(figsize=(8, 5))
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
    """
    Plots a standalone heatmap of all 5 metrics at a given identity threshold.
    """
    sns.set_theme(style="white", context="notebook")
    subset = (
        results_dataframe[results_dataframe["identity_threshold"] == threshold]
        .set_index("model")[["accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    )
    subset.columns = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    figure, axis = plt.subplots(figsize=(8, 4.2))
    sns.heatmap(
        subset,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.75,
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


# ==============================================================================
# Used in: notebooks/02_homology_clustering.ipynb
# ==============================================================================


def plot_cluster_size_distributions(
    dataset: pd.DataFrame,
    identity_thresholds: list[float] | None = None,
):
    """
    Plots the distribution of sequence cluster sizes across multiple identity thresholds.
    """
    if identity_thresholds is None:
        identity_thresholds = [0.70, 0.50, 0.30]

    figure, axes = plt.subplots(1, len(identity_thresholds), figsize=(5 * len(identity_thresholds), 4), sharey=True)
    if len(identity_thresholds) == 1:
        axes = [axes]

    for axis, threshold in zip(axes, identity_thresholds):
        identity_percent = int(threshold * 100)
        cluster_sizes = dataset[f"cluster_id_{identity_percent}"].value_counts()
        sns.histplot(cluster_sizes, bins=25, ax=axis, color="#2b5c8f")
        axis.set_title(f"Cluster Sizes ({identity_percent}% Identity)", fontweight="bold")
        axis.set_xlabel("Sequences per Cluster")
        axis.set_ylabel("Number of Clusters")

    plt.tight_layout()
    plt.show()


# ==============================================================================
# Used in: notebooks/04_embeddings_trained_models.ipynb
# ==============================================================================


def plot_metric_decay(
    results_dataframe: pd.DataFrame,
    metric: str = "f1_score",
    title: str = "F1-Score Across Homology Splits",
):
    """
    Plots a single large generalization curve for a chosen metric across
    70% -> 50% -> 30% sequence identity thresholds.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    palette = {
        "Logistic Regression": "#2b5c8f",
        "Histogram Gradient Boosting": "#e07a5f",
        "SVM (RBF)": "#2a9d8f",
    }

    figure, axis = plt.subplots(figsize=(8, 5))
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
    """
    Plots a standalone heatmap of all 5 metrics at a given identity threshold.
    """
    sns.set_theme(style="white", context="notebook")
    subset = (
        results_dataframe[results_dataframe["identity_threshold"] == threshold]
        .set_index("model")[["accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    )
    subset.columns = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    figure, axis = plt.subplots(figsize=(8, 4.2))
    sns.heatmap(
        subset,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.75,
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
