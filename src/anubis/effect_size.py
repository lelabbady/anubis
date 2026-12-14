"""Sample-size-independent per-feature discriminability.

Why this exists
---------------
``scripts/train.py`` writes a one-vs-rest F-statistic per (feature, cell type).
For a rare class that statistic is badly misleading.  With ``n_c`` cells in the
class and ``n_r`` in the rest, and ``n_c << n_r``, the grand mean collapses onto
the rest mean, the second between-group term vanishes, and

    F  =  SSB / (SSW / (N - 2))  ~=  n_c * (delta / s)^2  =  n_c * d^2

so F is *literally* sample size multiplied by squared effect size.  ChC (31
training cells) carries a ~64x handicap against BasketFam (1,992 cells) before
any biology enters, which is why ChC reads as a blank row in the fstats heatmap
despite having effect sizes comparable to every other interneuron family.

Cohen's d removes the ``n_c`` factor and answers the question the heatmap looks
like it is answering: *how separable is this cell type in this feature?*

Caveats worth keeping in mind when reading the output
-----------------------------------------------------
* d is an effect size, not evidence.  A d estimated from 31 cells is noisy --
  its own standard error is roughly ``sqrt(1/n_c + 1/n_r + d^2/(2*n_c))``, which
  this module reports so you can see which values are solid.
* Collinear feature families (e.g. the ``..._depth_p10..p99`` ladder) inflate
  "number of features above threshold" counts.  They are one signal, not ten.
* A feature can separate a type for uninteresting reasons (cortical depth
  rather than morphology).  d ranks separability, not biological meaning.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "cohens_d_one_vs_rest",
    "effect_size_table",
    "plot_effect_size_panel",
]

MIN_CELLS = 3


def _dense(X) -> np.ndarray:
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.asarray(X, dtype=np.float64)


def cohens_d_one_vs_rest(
    X: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    min_cells: int = MIN_CELLS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Signed Cohen's d for every (feature, cell type) pair, one-vs-rest.

    Parameters
    ----------
    X
        ``(n_cells, n_features)`` scaled feature matrix.
    labels
        ``(n_cells,)`` cell-type labels.
    feature_names
        Column names for ``X``.
    min_cells
        Cell types with fewer than this many cells are skipped (pooled variance
        is not estimable).

    Returns
    -------
    d_df, se_df, n_per_type
        ``d_df`` and ``se_df`` are ``features x cell_types`` frames holding the
        signed effect size and its approximate standard error; ``n_per_type``
        maps cell type to cell count.
    """
    X = _dense(X)
    labels = np.asarray(labels)
    if X.shape[0] != labels.shape[0]:
        raise ValueError(f"X has {X.shape[0]} rows but labels has {labels.shape[0]}")
    if X.shape[1] != len(feature_names):
        raise ValueError(
            f"X has {X.shape[1]} columns but {len(feature_names)} feature names given"
        )

    n_total = X.shape[0]
    types = sorted(set(labels.tolist()))
    d_cols: dict[str, np.ndarray] = {}
    se_cols: dict[str, np.ndarray] = {}
    n_per_type: dict[str, int] = {}

    for ct in types:
        mask = labels == ct
        n_c = int(mask.sum())
        n_per_type[ct] = n_c
        if n_c < min_cells or (n_total - n_c) < min_cells:
            continue
        a, b = X[mask], X[~mask]
        n_r = n_total - n_c
        # Pooled standard deviation
        s_pool = np.sqrt(
            ((n_c - 1) * a.var(axis=0, ddof=1) + (n_r - 1) * b.var(axis=0, ddof=1))
            / (n_total - 2)
        )
        d = (a.mean(axis=0) - b.mean(axis=0)) / np.where(s_pool > 0, s_pool, np.nan)
        # Hedges' g small-sample correction — matters at n_c ~ 30
        d *= 1.0 - 3.0 / (4.0 * (n_total - 2) - 1.0)
        se = np.sqrt(1.0 / n_c + 1.0 / n_r + np.nan_to_num(d) ** 2 / (2.0 * n_c))
        d_cols[ct] = d
        se_cols[ct] = se

    d_df = pd.DataFrame(d_cols, index=feature_names)
    se_df = pd.DataFrame(se_cols, index=feature_names)
    return d_df, se_df, n_per_type


def effect_size_table(
    d_df: pd.DataFrame, n_per_type: dict[str, int], fstats_ovr: dict | None = None
) -> pd.DataFrame:
    """Per-cell-type summary: max |d|, how many features clear |d|>1, and n."""
    rows = []
    for ct in d_df.columns:
        col = d_df[ct].abs()
        row = {
            "cell_type": ct,
            "n_cells": n_per_type.get(ct, 0),
            "max_abs_d": float(col.max()),
            "n_features_d_gt_0.8": int((col > 0.8).sum()),
            "n_features_d_gt_1.0": int((col > 1.0).sum()),
            "top_feature": str(col.idxmax()),
        }
        if fstats_ovr and ct in fstats_ovr:
            max_f = max(fstats_ovr[ct].values())
            row["max_f_stat"] = float(max_f)
            # F ~= n_c * d^2, so this should land near max_abs_d
            row["sqrt_maxF_over_n"] = float(np.sqrt(max_f / max(row["n_cells"], 1)))
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("max_abs_d", ascending=False)
    return out.reset_index(drop=True)


def plot_effect_size_panel(
    d_df: pd.DataFrame,
    n_per_type: dict[str, int],
    run_label: str,
    out_path: str,
    fstats_ovr: dict | None = None,
    top_n_features: int = 30,
    dpi: int = 130,
) -> str:
    """Render the three-panel effect-size figure and save it to *out_path*."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if d_df.empty:
        raise ValueError("d_df is empty — no cell type had enough cells")

    cell_types = list(d_df.columns)
    # Rank features by their strongest effect across any cell type
    ranked = d_df.abs().max(axis=1).sort_values(ascending=False)
    top_feats = list(ranked.index[:top_n_features])
    heat = d_df.loc[top_feats, cell_types].to_numpy(dtype=float)

    summary = effect_size_table(d_df, n_per_type, fstats_ovr)

    has_f = fstats_ovr is not None and "max_f_stat" in summary.columns
    n_panels = 3 if has_f else 2
    fig = plt.figure(
        figsize=(
            max(13, len(cell_types) * 1.0 + 8),
            max(8.5, len(top_feats) * 0.30 + 2.5),
        )
    )
    gs = fig.add_gridspec(
        1, n_panels, width_ratios=[1.45, 1.0, 1.0][:n_panels], wspace=0.42
    )

    # ---- Panel 1: signed Cohen's d heatmap --------------------------------
    ax = fig.add_subplot(gs[0, 0])
    vmax = float(np.nanpercentile(np.abs(heat), 99)) or 1.0
    im = ax.imshow(heat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(cell_types)))
    ax.set_xticklabels(
        [f"{ct}\n(n={n_per_type.get(ct, 0):,})" for ct in cell_types],
        rotation=45,
        ha="right",
        fontsize=7,
    )
    ax.set_yticks(range(len(top_feats)))
    ax.set_yticklabels(top_feats, fontsize=7)
    ax.set_title(
        f"{run_label} — signed Cohen's d (one-vs-rest)\n"
        f"top {len(top_feats)} features by max |d|",
        fontsize=9,
    )
    fig.colorbar(im, ax=ax, label="Cohen's d", fraction=0.035, pad=0.02)

    # ---- Panel 2: per-type max |d|, n-free ---------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    s = summary.sort_values("max_abs_d")
    ypos = np.arange(len(s))
    colors = ["tomato" if n < 100 else "steelblue" for n in s["n_cells"]]
    ax2.barh(ypos, s["max_abs_d"], color=colors, alpha=0.85)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels(
        [f"{ct}  (n={n:,})" for ct, n in zip(s["cell_type"], s["n_cells"])], fontsize=8
    )
    ax2.set_xlabel("max |Cohen's d| across features")
    ax2.set_title(
        "Separability, independent of sample size\n(red = fewer than 100 cells)",
        fontsize=9,
    )
    for thresh, lab in [(0.8, "large"), (1.2, "very large")]:
        ax2.axvline(thresh, color="grey", ls="--", lw=0.8)
        ax2.text(
            thresh,
            len(s) - 0.35,
            lab,
            fontsize=6,
            color="grey",
            ha="center",
            va="bottom",
        )
    ax2.set_ylim(-0.7, len(s) + 0.3)
    ax2.grid(axis="x", alpha=0.25)

    # ---- Panel 3: why the F heatmap misleads --------------------------------
    if has_f:
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.scatter(
            summary["n_cells"],
            summary["max_f_stat"],
            s=48,
            c=summary["max_abs_d"],
            cmap="viridis",
            edgecolor="k",
            linewidth=0.4,
            zorder=3,
        )
        for _, r in summary.iterrows():
            ax3.annotate(
                r["cell_type"],
                (r["n_cells"], r["max_f_stat"]),
                fontsize=6.5,
                xytext=(4, 3),
                textcoords="offset points",
            )
        # Reference line: F = n * d^2 at the median observed effect size
        d_med = float(summary["max_abs_d"].median())
        xs = np.logspace(
            np.log10(max(summary["n_cells"].min(), 1)),
            np.log10(summary["n_cells"].max()),
            50,
        )
        ax3.plot(
            xs,
            xs * d_med**2,
            color="tomato",
            ls="--",
            lw=1.1,
            label=f"F = n·d²  (d={d_med:.2f})",
            zorder=2,
        )
        ax3.set_xscale("log")
        ax3.set_yscale("log")
        ax3.set_xlabel("n cells in class (log)")
        ax3.set_ylabel("max one-vs-rest F (log)")
        ax3.set_title(
            "F tracks sample size, not separability\ncolour = max |d|", fontsize=9
        )
        ax3.legend(fontsize=7, loc="upper left")
        ax3.grid(alpha=0.25, which="both")

    fig.suptitle(
        f"{run_label} — effect-size view of per-feature cell-type discriminability",
        fontsize=11,
        y=1.005,
    )
    # No tight_layout here: the heatmap colorbar is not compatible with it and
    # bbox_inches="tight" already trims the figure correctly.
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path
