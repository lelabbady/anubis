"""Tests for anubis.metrics.

integration_metrics is also covered end to end by polimorph's golden test
against the v4bw_base_v1only benchmark.
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from anubis.metrics import batch_mixing_panel, integration_metrics, per_label_silhouette


def two_batches(offset: float, n: int = 200, seed: int = 0):
    """Two cell types x two batches; ``offset`` shifts batch b away from batch a."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(["t1", "t2"], n)
    batches = np.tile(np.repeat(["a", "b"], n // 2), 2)
    Z = rng.standard_normal((2 * n, 5)).astype(np.float32)
    Z[labels == "t2", 0] += 8.0
    Z[batches == "b", 1] += offset
    return Z, batches, labels


def test_mixed_batches_score_as_mixed():
    Z, batches, labels = two_batches(offset=0.0)
    out = batch_mixing_panel(Z, batches, labels, k=20)
    assert out["mixing_ratio"] == pytest.approx(1.0, abs=0.15)
    assert out["batch_pred_excess"] < 0.3
    assert out["n_batches"] == 2
    assert set(out["per_type_mixing_ratio"]) == {"t1", "t2"}


def test_separated_batches_score_as_segregated():
    Z, batches, labels = two_batches(offset=30.0)
    out = batch_mixing_panel(Z, batches, labels, k=20)
    assert out["mixing_ratio"] < 0.1
    assert out["batch_pred_excess"] > 0.9
    assert out["kbet_acceptance"] < 0.1


def test_panel_without_labels_skips_per_type():
    Z, batches, _ = two_batches(offset=0.0)
    out = batch_mixing_panel(Z, batches, k=20)
    assert out["asw_batch"] is None
    assert "per_type_mixing_ratio" not in out


def test_per_label_silhouette_separates_types():
    Z, _, labels = two_batches(offset=0.0)
    sil = per_label_silhouette(Z, labels)
    assert set(sil) == {"t1", "t2"}
    assert all(v > 0.25 for v in sil.values())


def test_per_label_silhouette_subsamples():
    Z, _, labels = two_batches(offset=0.0)
    assert set(per_label_silhouette(Z, labels, max_cells=50, seed=1)) <= {"t1", "t2"}


def test_integration_metrics_requires_neighbors():
    Z, batches, labels = two_batches(offset=0.0)
    adata = ad.AnnData(Z, obs=pd.DataFrame({"b": batches, "y": labels}))
    with pytest.raises(ValueError, match="sc.pp.neighbors"):
        integration_metrics(adata, "b", "y")


def test_integration_metrics_on_knn_graph():
    from sklearn.neighbors import kneighbors_graph

    Z, batches, labels = two_batches(offset=0.0, n=100)
    adata = ad.AnnData(Z, obs=pd.DataFrame({"b": batches, "y": labels}))
    adata.obsm["X_latent"] = Z
    adata.obsp["distances"] = kneighbors_graph(Z, 15, mode="distance")
    out = integration_metrics(adata, "b", "y")
    for key in ("iLISI", "cLISI", "NMI", "ARI", "knn_purity", "graph_conn"):
        assert key in out, key
    assert out["knn_purity"] > 0.95
    assert set(out["per_type_knn_purity"]) == {"t1", "t2"}
