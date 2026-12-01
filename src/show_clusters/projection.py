"""PCA and t-SNE maps, and checks of what they show against the original space."""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from .clustering import unit_rows
from .config import SEED


def project(X, seed=SEED):
    """Return (pca_xy, tsne_xy, pca_variance_ratio) for length-1 rows."""
    Xn = unit_rows(X)
    pca = PCA(n_components=2, random_state=seed)
    pca_xy = pca.fit_transform(Xn)
    tsne_xy = TSNE(n_components=2, perplexity=30, init="pca",
                   random_state=seed).fit_transform(Xn)
    return pca_xy, tsne_xy, pca.explained_variance_ratio_


def cosine_matrix(X):
    """Cosine similarity between shows (dot product of length-1 rows)."""
    Xn = unit_rows(X)
    return Xn @ Xn.T


def within_between_cosine(sim, labels):
    """Mean cosine similarity for pairs in the same cluster vs different clusters."""
    labels = np.asarray(labels)
    same = labels[:, None] == labels[None, :]
    off_diag = ~np.eye(len(labels), dtype=bool)
    return sim[same & off_diag].mean(), sim[~same].mean()


def neighbour_overlap(sim, xy, n=10):
    """Share of each show's n nearest neighbours (original) kept in the 2-D map."""
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d2, np.inf)
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    orig = np.argsort(-s, axis=1)[:, :n]
    proj = np.argsort(d2, axis=1)[:, :n]
    return float(np.mean([len(set(a) & set(b)) / n for a, b in zip(orig, proj)]))


def centre_distance_corr(X, xy, labels):
    """Spearman correlation of cluster-centre distances: original space vs map."""
    labels = np.asarray(labels)
    Xn = unit_rows(X)
    k = labels.max() + 1
    iu = np.triu_indices(k, 1)
    centres = unit_rows(np.array([Xn[labels == c].mean(axis=0) for c in range(k)]))
    orig = (1 - centres @ centres.T)[iu]
    c2 = np.array([xy[labels == c].mean(axis=0) for c in range(k)])
    d = np.sqrt(((c2[:, None] - c2[None]) ** 2).sum(axis=2))[iu]
    return float(pd.Series(orig).rank().corr(pd.Series(d).rank()))


def blob_table(sim, tsne_xy, labels):
    """For each cluster: how many t-SNE blobs it breaks into (DBSCAN), and the
    cosine similarity within vs across those blobs in the original space.

    DBSCAN eps = 2 x the median distance to the 5th nearest neighbour in the map.
    """
    labels = np.asarray(labels)
    d = np.sqrt(((tsne_xy[:, None, :] - tsne_xy[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(d, np.inf)
    eps = 2 * np.median(np.sort(d, axis=1)[:, 4])
    rows = []
    for c in range(labels.max() + 1):
        members = np.where(labels == c)[0]
        blob = DBSCAN(eps=eps, min_samples=3).fit_predict(tsne_xy[members])
        s_m = sim[np.ix_(members, members)]
        a, b = blob[:, None], blob[None, :]
        within = s_m[(a == b) & (a != -1) & ~np.eye(len(members), dtype=bool)]
        across = s_m[(a != b) & (a != -1) & (b != -1)]
        rows.append({"cluster": c, "size": len(members),
                     "blobs": len([x for x in np.unique(blob) if x != -1]),
                     "cos_within_blob": within.mean() if len(within) else np.nan,
                     "cos_across_blobs": across.mean() if len(across) else np.nan})
    return pd.DataFrame(rows).set_index("cluster")
