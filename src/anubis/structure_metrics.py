"""Structure-preservation metrics.

Everything here answers one question: how much of each dataset's own local
feature-space geometry survives into z?

Three rules hold throughout, and they are the reason this module exists
separately from :mod:`anubis.metrics`:

1. **Within dataset.**  The preprocessor fits a separate ``RobustScaler`` per
   ``dataset_id``, so restricting to one dataset's rows *is* that dataset's own
   feature space.  Every metric is computed per group and reported per group;
   nothing here compares a cell in one dataset to a cell in another, except
   :func:`cluster_correspondence`, which exists to measure exactly that.

2. **Fixed N, fixed seed.**  Neighborhood recall shrinks as N grows — the same
   model scores 0.175 on 20 000 cells and 0.130 on 51 000 — so a number is only
   comparable against another number computed on the same number of cells.
   Every entry point takes ``n_per_group`` and ``seed`` and subsamples before
   measuring.

3. **Cluster labels are evaluation-only.**  Nothing in this module is ever
   imported by a loss.

The recall metrics are reported at several k deliberately.  A model trained
against a neighbor list of some horizon R can improve recall at k ≈ R without
its geometry being any better; agreement across k = 15, 50 and 100 is what
distinguishes the two.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "fixed_subsample",
    "knn_indices",
    "recall_overlap",
    "within_dataset_recall",
    "cluster_mixing",
    "distance_rank_correlation",
    "cophenetic_agreement",
    "cluster_correspondence",
    "feature_recovery_r2",
    "cluster_silhouette_within",
]

DEFAULT_KS = (15, 50, 100)


# ── subsampling ───────────────────────────────────────────────────────────────


def fixed_subsample(
    group_ids: np.ndarray,
    n_per_group: int,
    seed: int = 0,
    mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Return ``{group: sorted global indices}``, at most ``n_per_group`` each.

    Drawn from a ``default_rng(seed)`` consumed in sorted group order, so the
    selection depends only on (group_ids, mask, n_per_group, seed) — not on the
    order runs are evaluated in.
    """
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {}
    for g in sorted({str(g) for g in np.asarray(group_ids)}):
        sel = np.asarray(group_ids) == g
        if mask is not None:
            sel = sel & mask
        idx = np.flatnonzero(sel)
        if len(idx) > n_per_group:
            idx = np.sort(rng.choice(idx, size=n_per_group, replace=False))
        out[g] = idx
    return out


# ── nearest neighbours ────────────────────────────────────────────────────────


def knn_indices(A: np.ndarray, k: int) -> np.ndarray:
    """``(n, k)`` indices of each row's k nearest neighbours, excluding itself.

    ``kneighbors()`` called with no argument already excludes the query point
    from its own neighbour list, so the result is used as-is.  Slicing off
    column 0 here would silently discard each cell's *nearest* neighbour — the
    one most likely to be preserved — and depress every recall score.
    """
    from sklearn.neighbors import NearestNeighbors

    k_eff = min(k, len(A) - 1)
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean", n_jobs=-1)
    nn.fit(np.ascontiguousarray(A, dtype=np.float32))
    return nn.kneighbors(return_distance=False)


def recall_overlap(ref_nbrs: np.ndarray, emb_nbrs: np.ndarray, k: int) -> float:
    """Mean fraction of each row's k reference neighbours found in its k embedding neighbours."""
    ref, emb = ref_nbrs[:, :k], emb_nbrs[:, :k]
    # Sorting both lets us count the intersection without a Python set per row.
    ref_s = np.sort(ref, axis=1)
    emb_s = np.sort(emb, axis=1)
    hits = np.zeros(len(ref), dtype=np.int32)
    for i in range(len(ref)):
        hits[i] = len(np.intersect1d(ref_s[i], emb_s[i], assume_unique=True))
    return float(np.mean(hits / k))


# ── Metric 1: within-dataset neighbourhood recall ─────────────────────────────


def within_dataset_recall(
    X: np.ndarray,
    embeddings: dict[str, np.ndarray],
    group_ids: np.ndarray,
    ks: tuple[int, ...] = DEFAULT_KS,
    n_per_group: int = 7000,
    seed: int = 0,
    pca_dims: int | None = 16,
    n_trust: int = 3000,
) -> dict[str, dict[str, float]]:
    """Recall of each dataset's own feature-space neighbourhoods, per embedding.

    ``embeddings`` maps a name (``"pretrain_z"``, ``"final_z"``, …) to an
    ``(n_cells, d)`` array aligned with ``X`` and ``group_ids``.

    A PCA of the same features at ``pca_dims`` is added automatically under the
    key ``"pca{dims}"``.  It is the ceiling: linear compression to the same
    width, with no batch correction and no training.  A trained embedding that
    does not approach it is losing information the latent width can hold.

    Trustworthiness and continuity are O(n²) in memory, so they are computed on
    a ``n_trust``-sized head of the same subsample and only at ``min(ks)``.
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import trustworthiness

    X = np.asarray(X, dtype=np.float32)
    embs = dict(embeddings)
    if pca_dims:
        embs[f"pca{pca_dims}"] = PCA(
            n_components=pca_dims, random_state=seed
        ).fit_transform(X)

    k_max = max(ks)
    out: dict[str, dict[str, float]] = {}

    for g, idx in fixed_subsample(group_ids, n_per_group, seed).items():
        if len(idx) <= k_max:
            continue
        Xg = X[idx]
        ref = knn_indices(Xg, k_max)
        res: dict[str, float] = {"n_used": float(len(idx))}

        sub = slice(0, min(n_trust, len(idx)))
        k_trust = min(ks)

        for name, Z in embs.items():
            Zg = np.asarray(Z, dtype=np.float32)[idx]
            emb = knn_indices(Zg, k_max)
            for k in ks:
                res[f"{name}__recall_{k}"] = round(recall_overlap(ref, emb, k), 4)
            res[f"{name}__trustworthiness_{k_trust}"] = round(
                float(trustworthiness(Xg[sub], Zg[sub], n_neighbors=k_trust)), 4
            )
            res[f"{name}__continuity_{k_trust}"] = round(
                float(trustworthiness(Zg[sub], Xg[sub], n_neighbors=k_trust)), 4
            )
        out[g] = res
    return out


# ── Metric 2: within-dataset cluster mixing ───────────────────────────────────


def cluster_mixing(
    X: np.ndarray,
    embeddings: dict[str, np.ndarray],
    group_ids: np.ndarray,
    cluster_labels: np.ndarray,
    ks: tuple[int, ...] = (15, 50),
    n_per_group: int = 7000,
    seed: int = 0,
    unknown: str = "unknown",
) -> dict[str, dict[str, float]]:
    """How mixed the cluster labels are among each cell's nearest neighbours in z.

    Distinct from recall: recall asks whether the *same cells* came back,
    this asks whether the *same kind of cell* came back.  On the v4 baseline the
    two move in opposite directions across the prototype phase, so neither
    substitutes for the other.

    The feature space is included automatically as ``"feature_space"`` and is
    the ceiling, because ``cluster`` was defined there.  An embedding that
    *exceeds* it is reproducing cluster boundaries by some other route and
    needs explaining rather than celebrating.
    """
    X = np.asarray(X, dtype=np.float32)
    labels = np.asarray(cluster_labels, dtype=object)
    known = labels != unknown

    embs = {"feature_space": X, **embeddings}
    k_max = max(ks)
    out: dict[str, dict[str, float]] = {}

    for g, idx in fixed_subsample(group_ids, n_per_group, seed, mask=known).items():
        if len(idx) <= k_max:
            continue
        lab = labels[idx]
        # Integer codes let the per-neighbourhood tallies be done with one
        # bincount over the whole (n, k) block instead of n np.unique calls.
        uniq, codes = np.unique(lab.astype(str), return_inverse=True)
        n_lab = len(uniq)
        res: dict[str, float] = {
            "n_used": float(len(idx)),
            "n_clusters_present": float(n_lab),
        }
        for name, Z in embs.items():
            nbrs = knn_indices(np.asarray(Z, dtype=np.float32)[idx], k_max)
            for k in ks:
                nc = codes[nbrs[:, :k]]
                n_rows = len(nc)
                purity = (nc == codes[:, None]).mean(axis=1)
                flat = (np.arange(n_rows)[:, None] * n_lab + nc).ravel()
                counts = np.bincount(flat, minlength=n_rows * n_lab).reshape(
                    n_rows, n_lab
                )
                distinct = (counts > 0).sum(axis=1)
                p = counts / k
                safe = np.where(counts > 0, p, 1.0)  # log(1) = 0 for empty bins
                entropy = -(p * np.log(safe)).sum(axis=1) / np.log(k)
                res[f"{name}__cluster_purity_{k}"] = round(float(purity.mean()), 4)
                res[f"{name}__cluster_purity_median_{k}"] = round(
                    float(np.median(purity)), 4
                )
                res[f"{name}__n_distinct_clusters_{k}"] = round(
                    float(distinct.mean()), 3
                )
                res[f"{name}__cluster_entropy_{k}"] = round(float(entropy.mean()), 4)
        out[g] = res
    return out


# ── Metric 3: cross-dataset cluster correspondence ────────────────────────────


def cluster_correspondence(
    Z: np.ndarray,
    group_ids: np.ndarray,
    cluster_labels: np.ndarray,
    k: int = 15,
    min_cluster_size: int = 10,
    unknown: str = "unknown",
    groups: tuple[str, str] = ("microns", "v1dd"),
) -> dict:
    """Does fine cluster *a* in dataset A correspond to fine cluster *b* in dataset B?

    The deliverable metric.  Each source cell votes for a target cluster via its
    ``k`` nearest neighbours in the *other* dataset's z; a source cluster's
    assignment is the modal vote over its cells.

    Reported per direction and jointly:

    ``vote_margin``
        Median over source clusters of the fraction of cells voting for the
        cluster's modal target.  How decisive each mapping is.
    ``one_to_one``
        Distinct targets hit / source clusters mapped.  1.0 is a bijection;
        the v4 baseline is 48/78 = 0.62, i.e. collapsed ~1.6-to-1.
    ``reciprocity``
        Fraction of source clusters *a* with ``map_BA(map_AB(a)) == a``.  The
        strongest of the three, because it cannot be satisfied by everything
        collapsing onto a few popular targets.

    The cluster namespace is shared between datasets but the labels are *not*
    aligned — ``BasketFamily-a`` in one is not necessarily ``BasketFamily-a`` in
    the other.  Nothing here assumes they match; reciprocity is computed on the
    discovered mapping only.
    """
    from collections import Counter

    Z = np.asarray(Z, dtype=np.float32)
    labels = np.asarray(cluster_labels, dtype=object)
    group_ids = np.asarray(group_ids)
    a, b = groups

    def _direction(src: str, tgt: str) -> tuple[dict[str, str], dict[str, float], dict]:
        s = np.flatnonzero((group_ids == src) & (labels != unknown))
        t = np.flatnonzero((group_ids == tgt) & (labels != unknown))
        if len(s) == 0 or len(t) <= k:
            return {}, {}, {}
        nbrs = knn_indices_cross(Z[s], Z[t], k)
        votes = labels[t][nbrs]  # (n_src, k)
        per_cell = np.array(
            [Counter(row.tolist()).most_common(1)[0][0] for row in votes], dtype=object
        )
        mapping: dict[str, str] = {}
        margins: dict[str, float] = {}
        sizes: dict[str, int] = {}
        for c in sorted({str(x) for x in labels[s].tolist()}):
            m = labels[s] == c
            if m.sum() < min_cluster_size:
                continue
            cnt = Counter(per_cell[m].tolist())
            modal, n_modal = cnt.most_common(1)[0]
            mapping[c] = str(modal)
            margins[c] = n_modal / int(m.sum())
            sizes[c] = int(m.sum())
        return mapping, margins, sizes

    map_ab, marg_ab, size_ab = _direction(a, b)
    map_ba, marg_ba, size_ba = _direction(b, a)

    def _summary(mapping, margins, prefix):
        if not mapping:
            return {}
        return {
            f"{prefix}__n_source_clusters": float(len(mapping)),
            f"{prefix}__n_distinct_targets": float(len(set(mapping.values()))),
            f"{prefix}__one_to_one": round(
                len(set(mapping.values())) / len(mapping), 4
            ),
            f"{prefix}__vote_margin_median": round(
                float(np.median(list(margins.values()))), 4
            ),
            f"{prefix}__vote_margin_mean": round(
                float(np.mean(list(margins.values()))), 4
            ),
        }

    res: dict = {}
    res.update(_summary(map_ab, marg_ab, f"{a}_to_{b}"))
    res.update(_summary(map_ba, marg_ba, f"{b}_to_{a}"))

    if map_ab and map_ba:
        recip = [c for c, tgt in map_ab.items() if map_ba.get(tgt) == c]
        res["reciprocity"] = round(len(recip) / len(map_ab), 4)
        res["n_reciprocal_pairs"] = float(len(recip))

    return {
        "scalars": res,
        "mapping": {f"{a}_to_{b}": map_ab, f"{b}_to_{a}": map_ba},
        "vote_margin": {f"{a}_to_{b}": marg_ab, f"{b}_to_{a}": marg_ba},
        "cluster_size": {f"{a}_to_{b}": size_ab, f"{b}_to_{a}": size_ba},
    }


def knn_indices_cross(src: np.ndarray, tgt: np.ndarray, k: int) -> np.ndarray:
    """``(len(src), k)`` indices into ``tgt`` of each source row's nearest targets."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=min(k, len(tgt)), metric="euclidean", n_jobs=-1)
    nn.fit(np.ascontiguousarray(tgt, dtype=np.float32))
    return nn.kneighbors(
        np.ascontiguousarray(src, dtype=np.float32), return_distance=False
    )


# ── Metric 5: multi-scale structure agreement ─────────────────────────────────


def distance_rank_correlation(
    X: np.ndarray,
    embeddings: dict[str, np.ndarray],
    group_ids: np.ndarray,
    n_per_group: int = 3000,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Spearman correlation of all within-dataset pairwise distances, feature space vs z.

    The dataset-wide counterpart to recall: recall scores one radius, this
    scores the whole distance ordering at once.  Cheap and stable — prefer it
    over :func:`cophenetic_agreement` when the two disagree.
    """
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr

    X = np.asarray(X, dtype=np.float32)
    out: dict[str, dict[str, float]] = {}
    for g, idx in fixed_subsample(group_ids, n_per_group, seed).items():
        if len(idx) < 3:
            continue
        d_feat = pdist(X[idx].astype(np.float64))
        res = {"n_used": float(len(idx))}
        for name, Z in embeddings.items():
            d_emb = pdist(np.asarray(Z, dtype=np.float64)[idx])
            res[f"{name}__distance_spearman"] = round(
                float(spearmanr(d_feat, d_emb).statistic), 4
            )
        out[g] = res
    return out


def cophenetic_agreement(
    X: np.ndarray,
    embeddings: dict[str, np.ndarray],
    group_ids: np.ndarray,
    n_per_group: int = 3000,
    seed: int = 0,
    method: str = "ward",
) -> dict[str, dict[str, float]]:
    """Agreement between a hierarchy built on the feature space and one built on z.

    Secondary to :func:`distance_rank_correlation`, and read with care.  A Ward
    tree is itself a lossy summary — on the v4 baseline its cophenetic distances
    correlate only ≈ 0.42 with the feature distances it was built from — so
    ``tree_self_fidelity_feat`` is reported alongside as the tree's own ceiling
    and these numbers are compared against each other, never against 1.0.
    Merge order is also unstable under small perturbations, which is why
    ``n_per_group`` and ``seed`` must be held fixed across runs.
    """
    from scipy.cluster.hierarchy import cophenet, linkage
    from scipy.spatial.distance import pdist
    from scipy.stats import pearsonr, spearmanr

    X = np.asarray(X, dtype=np.float32)
    out: dict[str, dict[str, float]] = {}
    for g, idx in fixed_subsample(group_ids, n_per_group, seed).items():
        if len(idx) < 3:
            continue
        d_feat = pdist(X[idx].astype(np.float64))
        c_feat = cophenet(linkage(d_feat, method=method))
        res = {
            "n_used": float(len(idx)),
            "tree_self_fidelity_feat": round(float(pearsonr(c_feat, d_feat)[0]), 4),
        }
        for name, Z in embeddings.items():
            d_emb = pdist(np.asarray(Z, dtype=np.float64)[idx])
            c_emb = cophenet(linkage(d_emb, method=method))
            res[f"{name}__cophenetic_pearson"] = round(
                float(pearsonr(c_feat, c_emb)[0]), 4
            )
            res[f"{name}__cophenetic_spearman"] = round(
                float(spearmanr(c_feat, c_emb).statistic), 4
            )
            res[f"{name}__tree_self_fidelity"] = round(
                float(pearsonr(c_emb, d_emb)[0]), 4
            )
        out[g] = res
    return out


# ── Metric 6: diagnostics ─────────────────────────────────────────────────────


def feature_recovery_r2(
    X: np.ndarray,
    embeddings: dict[str, np.ndarray],
    group_ids: np.ndarray,
    k: int = 15,
    n_per_group: int = 7000,
    seed: int = 0,
    test_frac: float = 0.3,
) -> dict[str, dict[str, float]]:
    """Held-out R² of predicting X from z by kNN regression, within dataset.

    Separates the two failure modes behind a low recall score.  High R² with low
    recall means the information is present in z but its metric is distorted —
    a loss that reshapes local geometry can fix that.  Low R² means the
    information was discarded during encoding, which no neighbourhood loss can
    recover and which points at capacity or the reconstruction term instead.
    """
    from sklearn.neighbors import KNeighborsRegressor

    X = np.asarray(X, dtype=np.float32)
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, float]] = {}

    for g, idx in fixed_subsample(group_ids, n_per_group, seed).items():
        if len(idx) < 4 * k:
            continue
        perm = rng.permutation(len(idx))
        n_test = max(k + 1, int(len(idx) * test_frac))
        te, tr = perm[:n_test], perm[n_test:]
        res = {"n_used": float(len(idx)), "n_test": float(len(te))}
        for name, Z in embeddings.items():
            Zg = np.asarray(Z, dtype=np.float32)[idx]
            model = KNeighborsRegressor(n_neighbors=min(k, len(tr) - 1), n_jobs=-1)
            model.fit(Zg[tr], X[idx][tr])
            res[f"{name}__feature_recovery_r2"] = round(
                float(model.score(Zg[te], X[idx][te])), 4
            )
        out[g] = res
    return out


def cluster_silhouette_within(
    embeddings: dict[str, np.ndarray],
    group_ids: np.ndarray,
    cluster_labels: np.ndarray,
    n_per_group: int = 5000,
    seed: int = 0,
    min_cluster_size: int = 10,
    unknown: str = "unknown",
) -> dict[str, dict[str, float]]:
    """Silhouette of the fine clusters in z, computed inside each dataset."""
    from sklearn.metrics import silhouette_score

    labels = np.asarray(cluster_labels, dtype=object)
    known = labels != unknown
    out: dict[str, dict[str, float]] = {}

    for g, idx in fixed_subsample(group_ids, n_per_group, seed, mask=known).items():
        lab = labels[idx]
        counts = {c: int((lab == c).sum()) for c in set(lab.tolist())}
        keep = np.array([counts[c] >= min_cluster_size for c in lab])
        if (
            keep.sum() < 3
            or len({c for c, n in counts.items() if n >= min_cluster_size}) < 2
        ):
            continue
        sel = idx[keep]
        lab_k = lab[keep].astype(str)
        res = {"n_used": float(len(sel)), "n_clusters": float(len(set(lab_k.tolist())))}
        for name, Z in embeddings.items():
            res[f"{name}__cluster_silhouette"] = round(
                float(silhouette_score(np.asarray(Z, dtype=np.float32)[sel], lab_k)), 4
            )
        out[g] = res
    return out
