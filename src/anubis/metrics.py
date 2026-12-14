"""Integration quality metrics for morphological latent spaces.

All metrics follow the scib benchmark convention
(Luecken et al. 2022, Nature Methods):

Integration metrics (batch mixing — higher is better mixing):
  iLISI     : Integration LISI.  Range 1–n_batches.  Target: close to n_batches.
  ASW_batch : Absolute silhouette width on batch label (scib_metrics normalized).  Range 0–1.  Target: 1 (fully mixed).

Biology-conservation metrics (lower biological signal means worse):
  cLISI     : Cell-type LISI (scib_metrics normalized).  Range 0–1.  Target: 1 (pure neighbourhoods).
  ASW_label : Silhouette width on cell-type label.  Range -1–1.  Target: 1.
  NMI       : Normalised Mutual Information vs Leiden clusters.  Range 0–1.
  ARI       : Adjusted Rand Index vs Leiden clusters.  Range -1–1.
"""

from __future__ import annotations

import numpy as np
from anndata import AnnData

__all__ = ["integration_metrics", "batch_mixing_panel", "per_label_silhouette"]


def per_label_silhouette(
    Z: np.ndarray,
    labels: np.ndarray,
    *,
    max_cells: int = 12000,
    seed: int = 0,
) -> dict[str, float]:
    """Mean silhouette width per label — how cleanly each subclass separates.

    Answers "are L2 cells close to other L2 cells and far from everything
    else", independently of batch. Range -1 to 1; above ~0.25 is a well
    separated cluster, near 0 means it overlaps its neighbours, negative means
    its cells sit closer to another subclass than their own.

    Subsamples because silhouette is O(n^2) in memory.
    """
    from sklearn.metrics import silhouette_samples

    Z = np.asarray(Z, dtype=np.float32)
    labels = np.asarray(labels)
    if len(Z) > max_cells:
        idx = np.random.default_rng(seed).choice(len(Z), max_cells, replace=False)
        Z, labels = Z[idx], labels[idx]
    s = silhouette_samples(Z, labels)
    return {str(t): round(float(s[labels == t].mean()), 4) for t in np.unique(labels)}


def batch_mixing_panel(
    Z: np.ndarray,
    batches: np.ndarray,
    labels: np.ndarray | None = None,
    *,
    k: int = 50,
) -> dict:
    """Several complementary views of batch mixing, computed from one kNN graph.

    iLISI alone is a thin basis for judging integration: its maximum is the
    number of batches, so it is not comparable across runs with different batch
    counts, and it responds to local density.  These metrics are reported
    alongside it so no single number drives a conclusion.

    Returns
    -------
    dict with:
      ``knn_other_batch_frac``  mean fraction of a cell's k neighbours from a
          different batch.
      ``knn_other_batch_expected``  that fraction under perfect mixing, given
          the batch proportions (1 - sum p_b^2).
      ``mixing_ratio``  observed / expected.  1.0 = perfectly mixed,
          < 1 = segregated.  Comparable across different batch counts, which
          is what iLISI is not.
      ``batch_pred_acc`` / ``batch_pred_baseline`` / ``batch_pred_excess``
          how well a kNN vote predicts batch from position.  ``excess`` is
          rescaled so 0 = batch unpredictable (ideal) and 1 = fully separable.
      ``kbet_acceptance``  fraction of neighbourhoods whose batch composition
          is not rejected against the global composition (chi-square, a=0.05).
      ``batch_entropy``  mean Shannon entropy of neighbourhood batch labels,
          normalised to [0, 1].
      ``per_type_mixing_ratio``  the same ratio within each cell type, since an
          acceptable global value can hide a type that never mixes.
    """
    from scipy.stats import chisquare
    from sklearn.neighbors import NearestNeighbors

    Z = np.asarray(Z, dtype=np.float32)
    batches = np.asarray(batches)
    uniq, b_idx = np.unique(batches, return_inverse=True)
    n_b = len(uniq)
    props = np.bincount(b_idx, minlength=n_b) / len(b_idx)

    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1).fit(Z)
    nbrs = nn.kneighbors(return_distance=False)[:, 1:]
    nbr_b = b_idx[nbrs]

    other = (nbr_b != b_idx[:, None]).mean(axis=1)
    expected = float(1.0 - (props**2).sum())
    counts = np.vstack([(nbr_b == j).sum(axis=1) for j in range(n_b)]).T

    with np.errstate(divide="ignore", invalid="ignore"):
        p = counts / k
        ent = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
    ent_norm = ent / np.log(n_b) if n_b > 1 else np.zeros_like(ent)

    # kBET-style: is each neighbourhood's composition consistent with global?
    exp_counts = props * k
    keep = exp_counts > 0
    accept = 0
    for row in counts:
        obs = row[keep].astype(float)
        exp = exp_counts[keep] * (obs.sum() / exp_counts[keep].sum())
        accept += int(chisquare(obs, exp).pvalue >= 0.05)

    vote = counts.argmax(axis=1)
    acc = float((vote == b_idx).mean())
    baseline = float(props.max())

    # ASW_batch, scib convention: within each cell type, silhouette on the
    # batch label, folded as 1 - |s| so 1 means batches are indistinguishable.
    # Computed here rather than read from a run's metrics.json so every run is
    # scored on the same labels.
    asw = None
    if labels is not None:
        from sklearn.metrics import silhouette_samples

        lab = np.asarray(labels)
        rng = np.random.default_rng(0)
        vals = []
        for t in np.unique(lab):
            m = np.flatnonzero(lab == t)
            if len(np.unique(b_idx[m])) < 2 or len(m) < 20:
                continue
            if len(m) > 4000:
                m = rng.choice(m, 4000, replace=False)
            vals.append(np.mean(1.0 - np.abs(silhouette_samples(Z[m], b_idx[m]))))
        asw = round(float(np.mean(vals)), 4) if vals else None

    out = {
        "knn_other_batch_frac": round(float(other.mean()), 4),
        "knn_other_batch_expected": round(expected, 4),
        "mixing_ratio": round(float(other.mean()) / expected, 4) if expected else None,
        "batch_pred_acc": round(acc, 4),
        "batch_pred_baseline": round(baseline, 4),
        "batch_pred_excess": round(
            (acc - baseline) / (1 - baseline) if baseline < 1 else 0.0, 4
        ),
        "kbet_acceptance": round(accept / len(counts), 4),
        "batch_entropy": round(float(ent_norm.mean()), 4),
        "asw_batch": asw,
        "n_batches": int(n_b),
    }

    if labels is not None:
        labels = np.asarray(labels)
        per_type = {}
        per_type_batch: dict[str, dict[str, float]] = {}
        for t in np.unique(labels):
            m = labels == t
            if m.sum() < 10:
                continue
            per_type[str(t)] = round(float(other[m].mean()) / expected, 4)

            # Expected mixing within this type uses the type's own batch
            # proportions: a type that is 90% one dataset cannot mix as much
            # as a balanced one, and should not be scored as if it could.
            tp = np.bincount(b_idx[m], minlength=n_b) / m.sum()
            exp_t = float(1.0 - (tp**2).sum())
            if exp_t <= 0:
                continue
            row = {}
            for j, b in enumerate(uniq):
                mb = m & (b_idx == j)
                if mb.sum() < 5:
                    continue
                row[str(b)] = round(float(other[mb].mean()) / exp_t, 4)
            per_type_batch[str(t)] = row

        out["per_type_mixing_ratio"] = per_type
        out["per_type_per_batch_mixing"] = per_type_batch

    return out


def _knn_from_adata(adata: AnnData):
    """Build a NeighborsResults object from a scanpy-precomputed KNN graph.

    sc.pp.neighbors() stores the KNN graph in adata.obsp["distances"] as a
    sparse (n_cells × n_cells) CSR matrix.  This converts it to the dense
    (n_cells, k) arrays expected by scib_metrics LISI/clustering functions.
    """
    from scib_metrics.nearest_neighbors import NeighborsResults

    dist_csr = adata.obsp["distances"].tocsr()
    n = dist_csr.shape[0]
    nnz = np.diff(dist_csr.indptr)
    k = int(nnz.max())

    # Fast path: all rows have the same number of neighbours (the common case)
    if nnz.min() == k:
        raw_idx = dist_csr.indices.reshape(n, k).astype(np.int32)
        raw_dat = dist_csr.data.reshape(n, k).astype(np.float32)
        order = np.argsort(raw_dat, axis=1)
        indices = np.take_along_axis(raw_idx, order, axis=1)
        distances = np.take_along_axis(raw_dat, order, axis=1)
    else:
        # Fallback: variable neighbour counts (rare, e.g. at graph boundaries)
        indices = np.full((n, k), -1, dtype=np.int32)
        distances = np.full((n, k), np.inf, dtype=np.float32)
        for i in range(n):
            s, e = dist_csr.indptr[i], dist_csr.indptr[i + 1]
            idx = dist_csr.indices[s:e]
            dat = dist_csr.data[s:e].astype(np.float32)
            order = np.argsort(dat)
            cnt = len(order)
            indices[i, :cnt] = idx[order]
            distances[i, :cnt] = dat[order]

    return NeighborsResults(indices=indices, distances=distances)


def integration_metrics(
    adata_lat: AnnData,
    batch_key: str,
    label_key: str,
    *,
    perplexity: float | None = None,
) -> dict[str, float]:
    """Compute standard integration benchmark metrics on a latent embedding.

    Requires that ``sc.pp.neighbors()`` has already been called on *adata_lat*
    so that ``adata_lat.obsp["distances"]`` is populated.

    Parameters
    ----------
    adata_lat:
        Latent-space AnnData (e.g. a method's latent embedding, such as ``MorphoPoli.get_latent_adata()``).
    batch_key:
        ``obs`` column for batch / dataset identity (e.g. ``"dataset_id"``).
    label_key:
        ``obs`` column for cell-type labels (e.g. ``"cell_type"``).
    perplexity:
        LISI perplexity parameter.  ``None`` uses scib_metrics default
        (1/3 of k neighbours).

    Returns
    -------
    dict with keys: ``iLISI``, ``ASW_batch``, ``cLISI``, ``ASW_label``,
    ``NMI``, ``ARI``.
    """
    import scib_metrics as sm

    if "distances" not in adata_lat.obsp:
        raise ValueError(
            "adata_lat.obsp['distances'] not found. "
            "Run sc.pp.neighbors(adata_lat) before calling integration_metrics()."
        )

    X = adata_lat.X if isinstance(adata_lat.X, np.ndarray) else np.asarray(adata_lat.X)
    batches = adata_lat.obs[batch_key].to_numpy()
    labels = adata_lat.obs[label_key].to_numpy()

    knn = _knn_from_adata(adata_lat)

    results: dict[str, float] = {}

    # --- Batch-mixing metrics ---
    results["iLISI"] = float(sm.ilisi_knn(knn, batches, perplexity=perplexity))
    results["ASW_batch"] = float(
        sm.silhouette_batch(X, labels, batches, metric="cosine")
    )

    # --- Biology-conservation metrics ---
    results["cLISI"] = float(sm.clisi_knn(knn, labels, perplexity=perplexity))
    results["ASW_label"] = float(sm.silhouette_label(X, labels, metric="cosine"))

    # --- Clustering agreement (kept for backward compat but not primary metrics) ---
    cluster_res = sm.nmi_ari_cluster_labels_leiden(knn, labels, n_jobs=1)
    results["NMI"] = float(cluster_res["nmi"])
    results["ARI"] = float(cluster_res["ari"])

    # --- kNN purity: fraction of each cell's k neighbors sharing its label ---
    # Computed from the existing kNN graph; immune to Leiden cluster-splitting bias.
    dist_csr = adata_lat.obsp["distances"].tocsr()
    n = dist_csr.shape[0]
    purity_vals = np.zeros(n, dtype=np.float32)
    for _i in range(n):
        _s, _e = dist_csr.indptr[_i], dist_csr.indptr[_i + 1]
        _nbrs = dist_csr.indices[_s:_e]
        if len(_nbrs) > 0:
            purity_vals[_i] = float((labels[_nbrs] == labels[_i]).mean())
    results["knn_purity"] = round(float(purity_vals.mean()), 4)

    # Per-type knn purity
    per_type_knn: dict[str, float] = {}
    for _lbl in np.unique(labels):
        _mask = labels == _lbl
        per_type_knn[str(_lbl)] = round(float(purity_vals[_mask].mean()), 4)
    results["per_type_knn_purity"] = per_type_knn

    # Per-type ASW_batch: silhouette score (batch label) computed separately
    # within each cell type, normalised to [0, 1] (scib convention).
    # Low ≈ 0  → batches well-mixed within that type  (good, graded)
    # High → 1 → stark separate per-batch clusters      (bad, compacted)
    # Captures what global ASW_batch averages away.
    from sklearn.metrics import silhouette_samples as _sil_samp
    from sklearn.preprocessing import LabelEncoder as _LabelEnc

    per_type_asw_batch: dict[str, float] = {}
    for _lbl in np.unique(labels):
        _mask = labels == _lbl
        _X_ct = X[_mask]
        _b_ct = batches[_mask]
        if len(np.unique(_b_ct)) < 2 or _mask.sum() < 4:
            continue
        _b_enc = _LabelEnc().fit_transform(_b_ct)
        _sil = _sil_samp(_X_ct, _b_enc, metric="cosine")
        per_type_asw_batch[str(_lbl)] = round(
            float((1.0 + float(_sil.mean())) / 2.0), 4
        )
    results["per_type_asw_batch"] = per_type_asw_batch

    # --- graph_conn: within each cell type, fraction of cells in the largest
    #     connected component of the global kNN graph restricted to same-type edges.
    #     Mean across types. 1.0 = all types fully connected; < 1 = some have islands.
    from scipy.sparse.csgraph import connected_components as _cc

    gc_vals: list[float] = []
    for _lbl in np.unique(labels):
        _idx = np.where(labels == _lbl)[0]
        _n_ct = len(_idx)
        if _n_ct < 2:
            gc_vals.append(1.0)
            continue
        _sub = dist_csr[_idx][:, _idx]  # same-type edges only
        _sub = (_sub + _sub.T).astype(bool)
        _n_comp, _comp_lbl = _cc(_sub, directed=False, connection="weak")
        _comp_sizes = np.bincount(_comp_lbl)
        gc_vals.append(float(_comp_sizes.max()) / _n_ct)
    results["graph_conn"] = round(float(np.mean(gc_vals)), 4)

    return results
