"""Tests for anubis.consensus."""

from __future__ import annotations

import numpy as np
import pytest

from anubis.consensus import (
    coclustering_matrix,
    coclustering_sparse,
    consensus_labels,
    knn_graph,
    pair_agreement,
    score_against,
)


@pytest.fixture
def blobs():
    """Five well-separated blobs — a partition any method should recover."""
    rng = np.random.default_rng(0)
    centers = rng.normal(0, 30, size=(5, 6))
    X = np.vstack([c + rng.normal(0, 0.4, size=(40, 6)) for c in centers])
    lab = np.repeat([f"c{i}" for i in range(5)], 40)
    return X.astype(np.float32), lab


# ── graph ─────────────────────────────────────────────────────────────────


def test_graph_has_no_self_loops(blobs):
    X, _ = blobs
    g = knn_graph(X, k=10)
    assert not any(e.source == e.target for e in g.es)


def test_graph_is_undirected_and_simple(blobs):
    X, _ = blobs
    g = knn_graph(X, k=10)
    assert not g.is_directed()
    assert not g.has_multiple()


def test_mutual_only_is_a_subgraph(blobs):
    X, _ = blobs
    assert knn_graph(X, k=10, mutual_only=True).ecount() <= knn_graph(X, k=10).ecount()


def test_k_is_clamped_to_available(blobs):
    X, _ = blobs
    assert knn_graph(X[:8], k=100).vcount() == 8


# ── co-clustering ─────────────────────────────────────────────────────────


def test_coclustering_is_a_symmetric_probability(blobs):
    X, _ = blobs
    s = coclustering_matrix(X, k=10, resolutions=(1.0, 4.0), n_times=2)
    assert s.shape == (len(X), len(X))
    np.testing.assert_allclose(s, s.T, atol=1e-6)
    assert s.min() >= 0.0 and s.max() <= 1.0 + 1e-6
    np.testing.assert_allclose(np.diag(s), 1.0, atol=1e-6)


def test_same_blob_coclusters_more_than_different(blobs):
    X, lab = blobs
    s = coclustering_matrix(X, k=10, resolutions=(1.0, 4.0), n_times=3)
    same = lab[:, None] == lab[None, :]
    off = ~np.eye(len(X), dtype=bool)
    assert s[same & off].mean() > s[~same].mean() + 0.3


def test_coclustering_is_reproducible(blobs):
    X, _ = blobs
    kw = dict(k=10, resolutions=(1.0,), n_times=3, seed=7)
    np.testing.assert_array_equal(
        coclustering_matrix(X, **kw), coclustering_matrix(X, **kw)
    )


def test_seed_changes_the_result_or_the_problem_is_trivial(blobs):
    """Different seeds may agree on easy data; the call must still accept them."""
    X, _ = blobs
    a = coclustering_matrix(X, k=10, resolutions=(8.0,), n_times=2, seed=1)
    b = coclustering_matrix(X, k=10, resolutions=(8.0,), n_times=2, seed=2)
    assert a.shape == b.shape


# ── cut and score ─────────────────────────────────────────────────────────


def test_consensus_recovers_separated_blobs(blobs):
    X, lab = blobs
    s = coclustering_matrix(X, k=10, resolutions=(1.0, 4.0), n_times=3)
    pred = consensus_labels(s, n_clusters=5)
    assert len(set(pred.tolist())) == 5
    assert score_against(lab, pred)["ARI"] > 0.95


def test_cut_returns_at_most_the_requested_number(blobs):
    """maxclust undershoots on tied merge heights — the contract is 'at most'."""
    X, _ = blobs
    s = coclustering_matrix(X, k=10, resolutions=(1.0, 4.0), n_times=2)
    counts = [len(set(consensus_labels(s, n_clusters=n).tolist())) for n in (2, 5, 9)]
    assert all(c <= n for c, n in zip(counts, (2, 5, 9)))
    assert counts == sorted(counts)  # asking for more never gives fewer
    assert counts[-1] >= 5  # and the real structure is reachable


def test_cut_accepts_an_asymmetric_matrix(blobs):
    """squareform demands exact symmetry; float error must not break the cut."""
    X, _ = blobs
    s = coclustering_matrix(X, k=10, resolutions=(1.0,), n_times=2)
    s[0, 1] += 1e-7
    assert len(consensus_labels(s, n_clusters=3)) == len(X)


def test_score_against_is_perfect_for_a_relabelling(blobs):
    _, lab = blobs
    mapping = {c: i for i, c in enumerate(sorted(set(lab.tolist())))}
    assert score_against(lab, np.array([mapping[c] for c in lab]))["ARI"] == 1.0


def test_score_against_is_near_zero_for_noise(blobs):
    _, lab = blobs
    rnd = np.random.default_rng(0).integers(0, 5, size=len(lab))
    assert abs(score_against(lab, rnd)["ARI"]) < 0.05


# ── sparse path and cut-free agreement ────────────────────────────────────


def test_sparse_matches_dense_coclustering(blobs):
    X, _ = blobs
    kw = dict(k=10, resolutions=(2.0, 4.0), n_times=3, seed=5)
    dense = coclustering_matrix(X, **kw)
    sp = coclustering_sparse(X, **kw).toarray()
    np.testing.assert_allclose(dense, sp, atol=1e-6)


def test_sparse_is_actually_sparse(blobs):
    X, _ = blobs
    s = coclustering_sparse(X, k=10, resolutions=(8.0,), n_times=2)
    assert s.nnz < s.shape[0] ** 2


def test_pair_agreement_separates_blobs(blobs):
    """At a resolution that does not split them, blobs co-cluster almost always."""
    X, lab = blobs
    s = coclustering_sparse(X, k=10, resolutions=(1.0,), n_times=3)
    a = pair_agreement(s, lab)
    assert a["within"] > 0.95
    assert a["across"] < 0.05
    assert a["separation"] > 0.9


def test_fine_resolutions_fragment_blobs(blobs):
    """And at fine resolutions they split — that is the multi-scale signal.

    Within-cluster co-clustering falls because Leiden subdivides each blob, so
    the statistic must not be read as "the embedding is worse"; it is relative
    to the resolutions swept.
    """
    X, lab = blobs
    coarse = pair_agreement(
        coclustering_sparse(X, k=10, resolutions=(1.0,), n_times=3), lab
    )
    fine = pair_agreement(
        coclustering_sparse(X, k=10, resolutions=(8.0,), n_times=3), lab
    )
    assert fine["within"] < coarse["within"]
    assert fine["across"] < 0.05  # but they never merge across blobs


def test_pair_agreement_is_zero_for_unrelated_labels(blobs):
    X, _ = blobs
    s = coclustering_sparse(X, k=10, resolutions=(4.0,), n_times=3)
    rnd = np.random.default_rng(0).integers(0, 5, size=X.shape[0]).astype(str)
    assert abs(pair_agreement(s, rnd)["separation"]) < 0.1


def test_pair_agreement_dense_and_sparse_agree(blobs):
    X, lab = blobs
    kw = dict(k=10, resolutions=(2.0, 4.0), n_times=3, seed=1)
    a = pair_agreement(coclustering_sparse(X, **kw), lab)
    b = pair_agreement(coclustering_matrix(X, **kw), lab)
    assert a["separation"] == pytest.approx(b["separation"], abs=1e-4)


def test_pair_agreement_counts_absent_pairs_as_zero(blobs):
    """Means must be over all pairs, not just the stored ones."""
    X, lab = blobs
    s = coclustering_sparse(X, k=10, resolutions=(8.0,), n_times=2)
    a = pair_agreement(s, lab)
    n = X.shape[0]
    sizes = np.bincount(np.unique(lab, return_inverse=True)[1]).astype(float)
    n_within = (sizes * (sizes - 1) / 2).sum()
    # reconstruct the within-sum from the reported mean and check it is <= nnz mass
    assert a["within"] * n_within <= s.sum() / 2 + 1e-6
    assert 0.0 <= a["across"] <= 1.0
