"""Choose k by inertia and silhouette, and fit the final clusters.

Rows are scaled to length 1 so shows group by *who* watches them, not by
how many people watch them.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from .config import K_RANGE, SEED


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


def fit_clusters(X, k, seed=SEED):
    """Final cluster label for every show."""
    return kmeans_labels(unit_rows(X), k, seed)
