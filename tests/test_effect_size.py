"""Tests for anubis.effect_size."""

import numpy as np
import pytest

from anubis.effect_size import cohens_d_one_vs_rest, effect_size_table


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    labels = np.repeat(["big", "small", "tiny"], [300, 40, 2])
    X = rng.standard_normal((len(labels), 3))
    X[labels == "small", 0] += 2.0  # feature f0 separates "small" by ~2 SD
    return X, labels, ["f0", "f1", "f2"]


def test_d_recovers_planted_effect(data):
    X, labels, names = data
    d, se, n = cohens_d_one_vs_rest(X, labels, names)
    assert d.loc["f0", "small"] == pytest.approx(2.0, abs=0.4)
    assert abs(d.loc["f1", "small"]) < 0.5
    assert (se > 0).all().all()
    assert n == {"big": 300, "small": 40, "tiny": 2}


def test_types_below_min_cells_are_skipped(data):
    X, labels, names = data
    d, _, _ = cohens_d_one_vs_rest(X, labels, names)
    assert "tiny" not in d.columns


def test_shape_mismatch_raises(data):
    X, labels, names = data
    with pytest.raises(ValueError, match="rows"):
        cohens_d_one_vs_rest(X[:-1], labels, names)
    with pytest.raises(ValueError, match="feature names"):
        cohens_d_one_vs_rest(X, labels, names[:2])


def test_table_ranks_most_separable_first(data):
    X, labels, names = data
    d, _, n = cohens_d_one_vs_rest(X, labels, names)
    table = effect_size_table(d, n, fstats_ovr={"small": {"f0": 160.0}})
    assert table.iloc[0]["cell_type"] == "small"
    assert table.iloc[0]["top_feature"] == "f0"
    assert table.iloc[0]["sqrt_maxF_over_n"] == pytest.approx(2.0)


def test_panel_plot_writes_file(data, tmp_path):
    from anubis.effect_size import plot_effect_size_panel

    X, labels, names = data
    d, _, n = cohens_d_one_vs_rest(X, labels, names)
    out = plot_effect_size_panel(d, n, "test", str(tmp_path / "panel.png"))
    assert (tmp_path / "panel.png").is_file()
    assert out.endswith("panel.png")
