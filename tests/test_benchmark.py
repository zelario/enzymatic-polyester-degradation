"""Offline regression checks against the archived study snapshot."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from Bio import SeqIO
from sklearn.model_selection import StratifiedGroupKFold

from src.features import calculate_biological_features, extract_biological_features
from src.models import _group_splits, evaluate_homology_models, load_final_pet_models
from src.validation import load_embeddings, validate_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"


@pytest.fixture
def curated():
    return pd.read_csv(DATA / "dataset/curated_pet_dataset.csv")


def test_curated_inputs(curated):
    load_embeddings(curated, DATA / "embeddings")
    records = SeqIO.parse(DATA / "dataset/curated_pet_sequences.fasta", "fasta")
    assert [(r.id, str(r.seq)) for r in records] == list(
        zip(curated.protein_id, curated.sequence)
    )
    x = extract_biological_features(curated)
    assert x.shape == (634, 86) and np.isfinite(x).all().all()
    np.testing.assert_array_equal(x.sequence_length, curated.sequence_length)


@pytest.mark.parametrize("sequence", ["", None, "ACDX", "A-A"])
def test_invalid_sequence(sequence):
    with pytest.raises(ValueError):
        calculate_biological_features(sequence)


def test_invalid_dataset(curated):
    with pytest.raises(ValueError, match="Missing columns"):
        validate_dataset(curated.drop(columns="cluster_id_30"))
    with pytest.raises(ValueError, match="317"):
        validate_dataset(curated.assign(pet_degradation_label=1))
    with pytest.raises(ValueError, match="duplicate"):
        validate_dataset(curated.assign(protein_id="same"))
    with pytest.raises(ValueError, match="cluster"):
        validate_dataset(curated.assign(cluster_id_30=-1))


def test_embedding_order(curated):
    with pytest.raises(ValueError, match="order"):
        load_embeddings(curated.iloc[::-1], DATA / "embeddings")


@pytest.mark.parametrize(
    "shape,value",
    [((2, 1280), np.nan), ((2, 1280), np.inf), ((2, 12), 0.0), ((1, 1280), 0.0)],
)
def test_corrupt_embeddings(curated, tmp_path, shape, value):
    sample = curated.head(2)
    sample[["protein_id"]].to_csv(tmp_path / "test_protein_ids.csv", index=False)
    np.save(tmp_path / "test_esm2_t33_650M_UR50D_layerneg1.npy", np.full(shape, value))
    with pytest.raises(ValueError, match="embedding"):
        load_embeddings(sample, tmp_path, "test_")


@pytest.mark.parametrize("level,count", [(70, 373), (50, 253), (30, 152)])
def test_group_separation(curated, level, count):
    groups = curated[f"cluster_id_{level}"].to_numpy()
    assert len(set(groups)) == count
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    splits = _group_splits(cv, curated, curated.pet_degradation_label, groups)
    for train, valid in splits:
        assert set(groups[train]).isdisjoint(groups[valid])
    assert sorted(np.concatenate([v for _, v in splits])) == list(range(len(curated)))


def test_feature_pipeline_and_tables(curated):
    results = evaluate_homology_models(
        extract_biological_features(curated),
        curated.pet_degradation_label,
        curated.cluster_id_30,
        model_names=["Logistic Regression"],
        pca_components=30,
    )
    for name, model, f1, auc in [
        ("features", "Logistic Regression", 0.7130, 0.8667),
        ("embeddings", "SVM (RBF)", 0.7713, 0.9418),
    ]:
        table = pd.read_csv(DATA / f"results/{name}_cv_results.csv")
        assert table.groupby("identity_threshold").model.nunique().to_dict() == {
            "30%": 3,
            "50%": 3,
            "70%": 3,
        }
        assert (
            len(table) == 9
            and table.iloc[:, 2:].apply(lambda s: s.between(0, 1)).all().all()
        )
        row = table.set_index(["identity_threshold", "model"]).loc[("30%", model)]
        assert (row.f1_score, row.roc_auc) == (f1, auc)
        if name == "features":
            np.testing.assert_allclose(
                results.iloc[0][row.index].astype(float), row, atol=0.0001
            )


@pytest.mark.parametrize(
    "name,size", [("uniprot_external_screening", 1430), ("pazy_non_pet_zeroshot", 168)]
)
def test_archived_models(curated, name, size):
    data = pd.read_csv(DATA / f"external/{name}.csv")
    assert len(data) == size and set(data.sequence).isdisjoint(curated.sequence)
    matrix = load_embeddings(data, DATA / "embeddings", name + "_")
    lr, svm = load_final_pet_models(ROOT / "models")
    calls = pd.DataFrame(
        {
            "lr": lr.predict(extract_biological_features(data)),
            "svm": svm.predict(matrix),
        }
    )
    if name.startswith("uniprot"):
        assert calls.sum().tolist() == [87, 10]
    else:
        grouped = calls.groupby(data.polymer_category).sum()
        assert grouped.loc["Aromatic / Semi-Aromatic Polyesters"].tolist() == [4, 4]
        assert grouped.loc["Aliphatic Polyesters"].tolist() == [6, 8]
        assert grouped.loc["Polyurethanes (PUR)"].tolist() == [4, 0]


@pytest.mark.filterwarnings("error:.*set_ticklabels.*:UserWarning")
def test_external_tick_labels(monkeypatch):
    from src import visualizations as plots

    monkeypatch.setattr(plots.plt, "show", lambda: None)
    rates = pd.DataFrame(
        {
            "group": ["A (first)", "B / C"],
            "features_rate": [1.0, 2.0],
            "embeddings_rate": [2.0, 3.0],
        }
    )
    plots.plot_external_rates_by_group(rates, "group", "Rate", "Screen")
    try:
        labels = plots.plt.gca().get_xticklabels()
        assert [label.get_text() for label in labels] == ["A\n(first)", "B /\nC"]
    finally:
        plots.plt.close()
