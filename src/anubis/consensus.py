"""Consensus community structure — the metric family the `cluster` labels live in.

The reference `cluster` labels were not produced by Euclidean nearest
neighbours.  They come from cellpax: a kNN graph at k≈30, many Leiden runs
across a span of resolutions, a co-clustering matrix recording how often each
pair lands together, and an average-linkage cut of that matrix.

That matters because the two metric families disagree about this model.
Measured on `v6_fb15_b10`, the latent sits at **66 %** of the feature space by
Euclidean recall@15 but at **85–95 %** by every community measure — purity,
single-run Leiden, and the consensus below.  Scoring a morphology embedding
only by exact-neighbour recall therefore answers a question the labels never
asked.

Everything here is label-free: the co-clustering matrix is computed from a
feature matrix alone.  Reference labels enter only in :func:`score_against`,
and only to score.

Caveat on the ceiling: this is a reimplementation of the recipe, not the
recipe.  Run it on the *feature space* alongside any embedding and read the
embedding relative to that, never against 1.0 — on the baseline the feature
space itself only reaches ARI ≈ 0.38 against the published labels.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "knn_graph",
    "coclustering_matrix",
    "coclustering_sparse",
    "consensus_labels",
    "pair_agreement",
    "score_against",
    "DEFAULT_RESOLUTIONS",
    "SPARSE_RESOLUTIONS",
]

DEFAULT_RESOLUTIONS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)

# The sparse path drops the two coarsest resolutions.  They produce 9-13
# communities of several thousand cells each, which is where essentially all
# the memory goes (a 3,500-cell community contributes 6M pairs on its own) and
# which cannot discriminate between embeddings at the 74-78 cluster scale this
# metric targets.
SPARSE_RESOLUTIONS = (2.0, 4.0, 8.0, 16.0, 32.0)
DEFAULT_K = 30


def knn_graph(X: np.ndarray, k: int = DEFAULT_K, mutual_only: bool = False):
    """Undirected, unweighted kNN graph — cellpax ``graph_type="knn"``.

    Self-matches are dropped.  ``kneighbors()`` called with no argument already
    excludes the query point, so the result is used as-is.
    """
    import igraph as ig
    from sklearn.neighbors import NearestNeighbors

    X = np.ascontiguousarray(X, dtype=np.float32)
    k_eff = min(k, len(X) - 1)
    nn = NearestNeighbors(n_neighbors=k_eff, metric="minkowski").fit(X)
    idx = nn.kneighbors(return_distance=False)

    src = np.repeat(np.arange(len(X)), k_eff)
    dst = idx.ravel()
    if mutual_only:
        member = np.zeros((len(X), len(X)), dtype=bool)
        member[np.arange(len(X))[:, None], idx] = True
        keep = member[dst, src]
        src, dst = src[keep], dst[keep]

    g = ig.Graph(n=len(X), edges=list(zip(src.tolist(), dst.tolist())), directed=False)
    g.simplify()
    return g


def coclustering_matrix(
    X: np.ndarray,
    k: int = DEFAULT_K,
    resolutions: tuple[float, ...] = DEFAULT_RESOLUTIONS,
    n_times: int = 8,
    seed: int = 0,
    mutual_only: bool = False,
) -> np.ndarray:
    """``(n, n)`` fraction of Leiden runs placing each pair in one community.

    One graph is built and reused across every resolution and repeat, as
    cellpax does; only the Leiden seed varies.  Spanning resolutions is what
    makes the result multi-scale: a pair that co-clusters at every resolution
    is far more strongly related than one that only merges at the coarsest.

    Dense by design — the matrix is ~fully populated once coarse resolutions
    are included, so sparsity would not pay.  At n = 6000 it is ~144 MB; keep
    subsamples at or below ~10 000 cells.
    """
    import leidenalg as la
    from scipy.sparse import coo_matrix

    g = knn_graph(X, k=k, mutual_only=mutual_only)
    n = len(X)
    rng = np.random.default_rng(seed)
    acc = np.zeros((n, n), dtype=np.float32)
    runs = 0
    for r in resolutions:
        for _ in range(n_times):
            part = la.find_partition(
                g,
                la.RBConfigurationVertexPartition,
                resolution_parameter=float(r),
                seed=int(rng.integers(1 << 30)),
                n_iterations=2,
            )
            lab = np.asarray(part.membership)
            ind = coo_matrix(
                (np.ones(n, np.float32), (np.arange(n), lab)),
                shape=(n, int(lab.max()) + 1),
            ).tocsr()
            acc += (ind @ ind.T).toarray()
            runs += 1
    return acc / max(runs, 1)


def coclustering_sparse(
    X: np.ndarray,
    k: int = DEFAULT_K,
    resolutions: tuple[float, ...] = SPARSE_RESOLUTIONS,
    n_times: int = 8,
    seed: int = 0,
    mutual_only: bool = False,
):
    """Co-clustering counts as a sparse CSR matrix — the all-cells path.

    Same quantity as :func:`coclustering_matrix` but never densified, so it
    runs on a full dataset instead of a subsample.  That matters because
    subsampling to 5 000 cells leaves 39 of 78 MICrONS clusters with fewer
    than ten expected members, and the metric then reports almost nothing
    about the fine clusters it exists to measure.

    Every run's indicator matrix is stacked horizontally and multiplied once:
    ``sum_r (I_r @ I_r.T) == B @ B.T`` for ``B = [I_1 | I_2 | ...]``.  One
    matmul instead of a repeated sparse accumulation, which would reallocate
    on each add.

    Returns counts divided by the number of runs, so entries are in [0, 1].
    """
    import leidenalg as la
    from scipy.sparse import coo_matrix, hstack

    g = knn_graph(X, k=k, mutual_only=mutual_only)
    n = len(X)
    rng = np.random.default_rng(seed)
    blocks, runs = [], 0
    for r in resolutions:
        for _ in range(n_times):
            part = la.find_partition(
                g,
                la.RBConfigurationVertexPartition,
                resolution_parameter=float(r),
                seed=int(rng.integers(1 << 30)),
                n_iterations=2,
            )
            lab = np.asarray(part.membership)
            blocks.append(
                coo_matrix(
                    (np.ones(n, np.float32), (np.arange(n), lab)),
                    shape=(n, int(lab.max()) + 1),
                )
            )
            runs += 1
    B = hstack(blocks, format="csr")
    return (B @ B.T).tocsr() / max(runs, 1)


def pair_agreement(sim, reference: np.ndarray) -> dict[str, float]:
    """Do pairs inside a reference cluster co-cluster more than pairs across?

    A cut-free alternative to :func:`consensus_labels` + :func:`score_against`.
    The Adjusted Rand Index is itself a pair-counting statistic, so comparing
    co-clustering frequency between within-cluster and across-cluster pairs
    measures the same kind of agreement — without the average-linkage cut that
    forces an O(n²) condensed distance matrix and therefore a subsample.

    Pairs absent from the sparse matrix contribute exactly zero, so the means
    are over *all* pairs, not just the stored ones.

    Returns ``within``, ``across`` and their difference ``separation``, which
    is bounded by [-1, 1] and is the single number to rank embeddings by.
    """
    from scipy.sparse import issparse, triu

    ref = np.asarray(reference).astype(str)
    _, codes = np.unique(ref, return_inverse=True)
    n = len(ref)

    sizes = np.bincount(codes).astype(np.float64)
    n_within = float((sizes * (sizes - 1) / 2).sum())
    n_pairs = n * (n - 1) / 2.0
    n_across = n_pairs - n_within

    S = triu(sim, k=1).tocoo() if issparse(sim) else None
    if S is None:
        dense = np.asarray(sim)
        iu = np.triu_indices(n, k=1)
        vals = dense[iu]
        same = codes[iu[0]] == codes[iu[1]]
        sum_within, sum_across = float(vals[same].sum()), float(vals[~same].sum())
    else:
        same = codes[S.row] == codes[S.col]
        sum_within = float(S.data[same].sum())
        sum_across = float(S.data[~same].sum())

    within = sum_within / max(n_within, 1.0)
    across = sum_across / max(n_across, 1.0)
    return {
        "within": round(within, 5),
        "across": round(across, 5),
        "separation": round(within - across, 5),
    }


def consensus_labels(
    sim: np.ndarray, n_clusters: int, method: str = "average"
) -> np.ndarray:
    """Average-linkage cut of the co-clustering matrix into ``n_clusters``.

    Returns **at most** ``n_clusters``: ``fcluster(criterion="maxclust")`` can
    undershoot when merge heights tie, which they do whenever a block of pairs
    co-clusters in exactly the same set of runs.  Callers comparing partitions
    should report the count actually produced rather than assume the requested
    one.

    Centroid and median linkage are rejected upstream by cellpax for being
    non-monotone; average/single/complete are the supported set.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    # Float accumulation can leave a similarity a hair above 1.0, which would
    # make a negative distance and be rejected by linkage().
    d = np.clip(1.0 - np.asarray(sim, dtype=np.float64), 0.0, None)
    np.fill_diagonal(d, 0.0)
    d = 0.5 * (d + d.T)  # enforce exact symmetry for squareform
    return fcluster(
        linkage(squareform(d, checks=False), method=method),
        t=n_clusters,
        criterion="maxclust",
    )


def score_against(reference: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """ARI and AMI of a partition against reference labels.

    AMI is the more stable of the two here: ARI is sensitive to the
    cluster-size distribution, and these partitions are highly unbalanced.
    """
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

    ref = np.asarray(reference).astype(str)
    pred = np.asarray(predicted).astype(str)
    return {
        "ARI": round(float(adjusted_rand_score(ref, pred)), 4),
        "AMI": round(float(adjusted_mutual_info_score(ref, pred)), 4),
    }
