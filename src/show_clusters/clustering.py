"""Choose k with two criteria (silhouette, stability) and fit the final clusters.

Rows are scaled to length 1 so shows group by *who* watches them, not by
how many people watch them.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

from .config import K_RANGE, KEEP, N_RESAMPLES, SEED


def unit_rows(X):
    """Scale every row to length 1."""
    return normalize(np.asarray(X, dtype=float))


def kmeans_labels(Xn, k, seed=SEED):
    """KMeans labels (n_init=10) on already-normalised rows."""
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Xn)


def scan_k(X, k_range=K_RANGE, seed=SEED):
    """Inertia and silhouette (Euclidean on length-1 rows) for every k."""
    Xn = unit_rows(X)
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Xn)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(Xn, km.labels_)})
    return pd.DataFrame(rows).set_index("k")


def stability_by_k(X, k_range=K_RANGE, n_resamples=N_RESAMPLES, keep=KEEP,
                   seed=SEED):
    """Mean and std (n-1) ARI between full-data clusters and clusters on user subsets.

    The random subsets of users are drawn once and reused for every k, so the
    result for one k does not depend on which other k values are tested.
    """
    X = np.asarray(X)
    rng = np.random.default_rng(seed)
    n_users = X.shape[1]
    subsets = [rng.choice(n_users, int(keep * n_users), replace=False)
               for _ in range(n_resamples)]
    Xn_full = unit_rows(X)
    rows = []
    for k in k_range:
        full = kmeans_labels(Xn_full, k, seed)
        aris = [adjusted_rand_score(full, kmeans_labels(unit_rows(X[:, u]), k, seed))
                for u in subsets]
        rows.append({"k": k, "stability_mean": np.mean(aris),
                     "stability_std": np.std(aris, ddof=1)})
    return pd.DataFrame(rows).set_index("k")


def fit_clusters(X, k, seed=SEED):
    """Final cluster label for every show."""
    return kmeans_labels(unit_rows(X), k, seed)
