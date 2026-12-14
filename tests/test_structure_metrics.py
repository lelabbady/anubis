"""Tests for anubis.structure_metrics.

The properties worth pinning down are the ones that make numbers comparable
across runs: the subsample must depend only on (group_ids, n, seed), recall
must be 1.0 for an embedding that is a rigid copy of the features and ~0 for
noise, and every metric must stay inside its own dataset.
"""

from __future__ import annotations

import numpy as np
import pytest

from anubis.structure_metrics import (
    cluster_correspondence,
    cluster_mixing,
    cluster_silhouette_within,
    cophenetic_agreement,
    distance_rank_correlation,
    feature_recovery_r2,
    fixed_subsample,
    knn_indices,
    within_dataset_recall,
)


@pytest.fixture
def toy():
    """Two datasets of well-separated blobs, with a known cluster structure.

    The two datasets share cluster geometry but sit 50 units apart, so a metric
    that silently pools them shows up as a failure, and subtracting the offset
    registers them exactly — which is what the correspondence tests need.
    """
    rng = np.random.default_rng(0)
    n_per_cluster, n_clusters, d = 40, 5, 6
    names = [f"c{i}" for i in range(n_clusters)]
    shared_centers = rng.normal(0, 10, size=(n_clusters, d))

    Xs, groups, clusters = [], [], []
    for gi, g in enumerate(["microns", "v1dd"]):
        centers = shared_centers + gi * 50.0
        for ci in range(n_clusters):
            Xs.append(centers[ci] + rng.normal(0, 0.3, size=(n_per_cluster, d)))
            groups += [g] * n_per_cluster
            clusters += [names[ci]] * n_per_cluster
    X = np.vstack(Xs).astype(np.float32)
    return X, np.array(groups), np.array(clusters, dtype=object)


# ── subsampling ───────────────────────────────────────────────────────────────


def test_fixed_subsample_is_deterministic_and_scoped(toy):
    _, groups, _ = toy
    a = fixed_subsample(groups, n_per_group=50, seed=0)
    b = fixed_subsample(groups, n_per_group=50, seed=0)
    assert set(a) == {"microns", "v1dd"}
    for g in a:
        np.testing.assert_array_equal(a[g], b[g])
        assert len(a[g]) == 50
        assert np.all(groups[a[g]] == g)  # never leaks across datasets
        assert np.all(np.diff(a[g]) > 0)  # sorted, unique


def test_fixed_subsample_differs_by_seed(toy):
    _, groups, _ = toy
    a = fixed_subsample(groups, n_per_group=50, seed=0)
    b = fixed_subsample(groups, n_per_group=50, seed=1)
    assert not np.array_equal(a["microns"], b["microns"])


def test_fixed_subsample_takes_all_when_group_is_small(toy):
    _, groups, _ = toy
    out = fixed_subsample(groups, n_per_group=10_000, seed=0)
    assert len(out["microns"]) == int((groups == "microns").sum())


def test_fixed_subsample_honours_mask(toy):
    _, groups, clusters = toy
    mask = clusters != "c0"
    out = fixed_subsample(groups, n_per_group=1000, seed=0, mask=mask)
    assert np.all(clusters[out["microns"]] != "c0")


# ── knn ───────────────────────────────────────────────────────────────────────


def test_knn_excludes_self(toy):
    X, _, _ = toy
    nbrs = knn_indices(X[:50], k=5)
    assert nbrs.shape == (50, 5)
    assert not any(i in nbrs[i] for i in range(50))


def test_knn_clamps_k_to_available(toy):
    X, _, _ = toy
    assert knn_indices(X[:6], k=100).shape == (6, 5)


def test_knn_keeps_the_nearest_neighbour():
    """Regression: slicing off column 0 as 'self' would drop the true 1st neighbour."""
    X = np.array([[0.0], [1.0], [2.0], [3.0], [10.0]])
    nbrs = knn_indices(X, k=2)
    assert nbrs[0].tolist() == [1, 2]  # not [2, 3]
    assert nbrs[4].tolist() == [3, 2]


# ── Metric 1: recall ──────────────────────────────────────────────────────────


def test_recall_is_perfect_for_a_rigid_transform(toy):
    X, groups, _ = toy
    rot = np.linalg.qr(np.random.default_rng(1).normal(size=(X.shape[1],) * 2))[0]
    out = within_dataset_recall(
        X,
        {"same": X @ rot * 3.0 + 7.0},
        groups,
        ks=(15,),
        n_per_group=100,
        seed=0,
        pca_dims=None,
        n_trust=100,
    )
    for g in out:
        assert out[g]["same__recall_15"] == 1.0


def test_recall_is_near_zero_for_noise(toy):
    X, groups, _ = toy
    noise = np.random.default_rng(2).normal(size=(len(X), 4))
    out = within_dataset_recall(
        X,
        {"noise": noise},
        groups,
        ks=(15,),
        n_per_group=200,
        seed=0,
        pca_dims=None,
        n_trust=100,
    )
    for g in out:
        assert out[g]["noise__recall_15"] < 0.2


def test_recall_adds_pca_reference_and_reports_all_ks(toy):
    X, groups, _ = toy
    out = within_dataset_recall(
        X,
        {"z": X[:, :3]},
        groups,
        ks=(5, 15),
        n_per_group=150,
        seed=0,
        pca_dims=4,
        n_trust=100,
    )
    for g in out:
        for key in (
            "pca4__recall_5",
            "pca4__recall_15",
            "z__recall_5",
            "z__recall_15",
            "z__trustworthiness_5",
            "z__continuity_5",
        ):
            assert key in out[g]


def test_recall_is_computed_within_dataset(toy):
    """A shift that separates the datasets further must not change within-dataset recall."""
    X, groups, _ = toy
    Z = X.copy()
    Z[groups == "v1dd"] += 500.0
    a = within_dataset_recall(
        X,
        {"z": X},
        groups,
        ks=(15,),
        n_per_group=150,
        seed=0,
        pca_dims=None,
        n_trust=100,
    )
    b = within_dataset_recall(
        X,
        {"z": Z},
        groups,
        ks=(15,),
        n_per_group=150,
        seed=0,
        pca_dims=None,
        n_trust=100,
    )
    for g in a:
        assert a[g]["z__recall_15"] == b[g]["z__recall_15"] == 1.0


# ── Metric 2: cluster mixing ──────────────────────────────────────────────────


def test_cluster_mixing_perfect_on_separated_blobs(toy):
    X, groups, clusters = toy
    out = cluster_mixing(
        X, {"z": X}, groups, clusters, ks=(15,), n_per_group=200, seed=0
    )
    for g in out:
        assert out[g]["feature_space__cluster_purity_15"] == 1.0
        assert out[g]["z__cluster_purity_15"] == 1.0
        assert out[g]["z__n_distinct_clusters_15"] == 1.0
        assert out[g]["z__cluster_entropy_15"] == 0.0


def test_cluster_mixing_detects_scrambling(toy):
    X, groups, clusters = toy
    noise = np.random.default_rng(3).normal(size=(len(X), 4))
    out = cluster_mixing(
        X, {"noise": noise}, groups, clusters, ks=(15,), n_per_group=200, seed=0
    )
    for g in out:
        assert out[g]["noise__cluster_purity_15"] < 0.6
        assert out[g]["noise__n_distinct_clusters_15"] > 1.5


def test_cluster_mixing_skips_unknown_labels(toy):
    X, groups, clusters = toy
    clusters = clusters.copy()
    clusters[clusters == "c0"] = "unknown"
    out = cluster_mixing(
        X, {"z": X}, groups, clusters, ks=(15,), n_per_group=1000, seed=0
    )
    for g in out:
        assert out[g]["n_clusters_present"] == 4


# ── Metric 3: cluster correspondence ──────────────────────────────────────────


def test_correspondence_is_a_bijection_when_datasets_are_registered(toy):
    """Put matching clusters on top of each other: mapping must be 1-to-1 and reciprocal."""
    X, groups, clusters = toy
    Z = X.copy()
    Z[groups == "v1dd"] -= 50.0  # undo the per-dataset offset from the fixture
    out = cluster_correspondence(Z, groups, clusters, k=5, min_cluster_size=5)
    s = out["scalars"]
    assert s["reciprocity"] == 1.0
    assert s["microns_to_v1dd__one_to_one"] == 1.0
    assert s["microns_to_v1dd__vote_margin_median"] == 1.0


def test_correspondence_collapses_when_embedding_is_noise(toy):
    _, groups, clusters = toy
    noise = np.random.default_rng(4).normal(size=(len(groups), 4))
    out = cluster_correspondence(noise, groups, clusters, k=5, min_cluster_size=5)
    assert out["scalars"]["reciprocity"] < 1.0


def test_correspondence_does_not_assume_shared_namespace(toy):
    """Renaming one dataset's clusters must not change any score."""
    X, groups, clusters = toy
    Z = X.copy()
    Z[groups == "v1dd"] -= 50.0
    renamed = clusters.copy()
    v1 = groups == "v1dd"
    renamed[v1] = np.array([f"x{c[1:]}" for c in clusters[v1]], dtype=object)

    a = cluster_correspondence(Z, groups, clusters, k=5, min_cluster_size=5)["scalars"]
    b = cluster_correspondence(Z, groups, renamed, k=5, min_cluster_size=5)["scalars"]
    assert a == b


def test_correspondence_drops_small_clusters(toy):
    X, groups, clusters = toy
    out = cluster_correspondence(X, groups, clusters, k=5, min_cluster_size=10_000)
    assert out["scalars"] == {}


# ── Metric 5: multi-scale ─────────────────────────────────────────────────────


def test_distance_rank_correlation_is_one_for_a_scaling(toy):
    X, groups, _ = toy
    out = distance_rank_correlation(X, {"z": X * 4.0}, groups, n_per_group=100, seed=0)
    for g in out:
        assert out[g]["z__distance_spearman"] == pytest.approx(1.0, abs=1e-6)


def test_cophenetic_agreement_reports_self_fidelity(toy):
    X, groups, _ = toy
    out = cophenetic_agreement(X, {"z": X}, groups, n_per_group=100, seed=0)
    for g in out:
        assert out[g]["z__cophenetic_pearson"] == pytest.approx(1.0, abs=1e-6)
        assert 0.0 <= out[g]["tree_self_fidelity_feat"] <= 1.0


# ── Metric 6: diagnostics ─────────────────────────────────────────────────────


def test_feature_recovery_r2_high_for_identity_low_for_noise(toy):
    X, groups, _ = toy
    noise = np.random.default_rng(5).normal(size=(len(X), 4))
    out = feature_recovery_r2(
        X, {"z": X, "noise": noise}, groups, k=5, n_per_group=200, seed=0
    )
    for g in out:
        assert out[g]["z__feature_recovery_r2"] > 0.95
        assert out[g]["noise__feature_recovery_r2"] < out[g]["z__feature_recovery_r2"]


def test_cluster_silhouette_within(toy):
    X, groups, clusters = toy
    noise = np.random.default_rng(6).normal(size=(len(X), 4))
    out = cluster_silhouette_within(
        {"z": X, "noise": noise}, groups, clusters, n_per_group=200, seed=0
    )
    for g in out:
        assert out[g]["z__cluster_silhouette"] > 0.8
        assert out[g]["noise__cluster_silhouette"] < 0.2


# ── degenerate inputs ─────────────────────────────────────────────────────────


def test_single_dataset_is_handled(toy):
    X, _, clusters = toy
    one = np.array(["microns"] * len(X))
    rec = within_dataset_recall(
        X, {"z": X}, one, ks=(15,), n_per_group=100, seed=0, pca_dims=None, n_trust=100
    )
    assert set(rec) == {"microns"}
    corr = cluster_correspondence(X, one, clusters, k=5, min_cluster_size=5)
    assert corr["scalars"] == {}  # no second dataset: nothing to map


def test_groups_smaller_than_k_are_skipped(toy):
    X, _, _ = toy
    tiny = np.array(["a"] * 5 + ["b"] * (len(X) - 5))
    out = within_dataset_recall(
        X, {"z": X}, tiny, ks=(15,), n_per_group=100, seed=0, pca_dims=None, n_trust=50
    )
    assert "a" not in out and "b" in out
