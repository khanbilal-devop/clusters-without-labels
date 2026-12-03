"""Do the clusters match anything in the titles?

Every measure is compared with a baseline from shuffled cluster labels.
Each test has its own seeded random generator, so its result does not
depend on which other tests ran before it.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import normalized_mutual_info_score

from .config import N_SHUFFLES, SEED


def top_titles(X, titles, labels, n=10):
    """The n most-watched titles in each cluster."""
    labels = np.asarray(labels)
    viewers = np.asarray(X).sum(axis=1)
    out = {}
    for c in range(labels.max() + 1):
        members = np.where(labels == c)[0]
        out[c] = list(titles.iloc[members[np.argsort(-viewers[members])][:n]])
    return out


def title_similarity_matrix(titles):
    """TF-IDF cosine similarity between titles (English stop words removed)."""
    tfidf = TfidfVectorizer(stop_words="english").fit_transform(titles)
    return (tfidf @ tfidf.T).toarray()


def p_value(observed, null):
    """One-sided permutation p-value with the +1 correction."""
    return (1 + (null >= observed).sum()) / (1 + len(null))


def title_similarity_test(title_sim, labels, n_shuffles=N_SHUFFLES, seed=SEED):
    """Mean title similarity within clusters vs between, and vs shuffled labels."""
    labels = np.asarray(labels)
    off_diag = ~np.eye(len(labels), dtype=bool)

    def within_mean(lab):
        return title_sim[(lab[:, None] == lab[None, :]) & off_diag].mean()

    rng = np.random.default_rng(seed)
    observed = within_mean(labels)
    null = np.array([within_mean(rng.permutation(labels)) for _ in range(n_shuffles)])
    return {"within": observed,
            "between": title_sim[labels[:, None] != labels[None, :]].mean(),
            "null_mean": null.mean(), "null_95th": np.percentile(null, 95),
            "p_value": p_value(observed, null),
            "share_pairs_with_common_word": (title_sim[off_diag] > 0).mean()}


def per_cluster_title_similarity(title_sim, labels, n_shuffles=N_SHUFFLES, seed=SEED):
    """Each cluster's mean title similarity vs random show sets of the same size."""
    labels = np.asarray(labels)
    n = len(labels)
    rng = np.random.default_rng(seed)

    def mean_pair(idx):
        return title_sim[np.ix_(idx, idx)][~np.eye(len(idx), dtype=bool)].mean()

    rows = []
    for c in range(labels.max() + 1):
        members = np.where(labels == c)[0]
        null = np.array([mean_pair(rng.choice(n, len(members), replace=False))
                         for _ in range(n_shuffles)])
        rows.append({"cluster": c, "size": len(members),
                     "title_sim": mean_pair(members),
                     "null_95th": np.percentile(null, 95)})
    return pd.DataFrame(rows).set_index("cluster")


def tag_nmi_test(tags, labels, n_shuffles=N_SHUFFLES, seed=SEED):
    """NMI between keyword tags and clusters (tagged shows only) vs shuffled clusters."""
    tags = pd.Series(tags)
    labels = np.asarray(labels)
    tagged = tags.notna().to_numpy()
    t, lab = tags[tagged].to_numpy(), labels[tagged]
    rng = np.random.default_rng(seed)
    nmi = normalized_mutual_info_score(t, lab)
    null = np.array([normalized_mutual_info_score(t, rng.permutation(lab))
                     for _ in range(n_shuffles)])
    return {"n_tagged": int(tagged.sum()), "share_tagged": tagged.mean(),
            "nmi": nmi, "null_mean": null.mean(),
            "null_95th": np.percentile(null, 95), "p_value": p_value(nmi, null),
            "contingency": pd.crosstab(pd.Series(t, name="tag"),
                                       pd.Series(lab, name="cluster"))}
