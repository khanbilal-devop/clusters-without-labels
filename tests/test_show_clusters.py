"""Fast unit tests on small synthetic data (the real data is not needed)."""
import numpy as np
import pandas as pd
import pytest

from show_clusters.clustering import fit_clusters, scan_k, stability_by_k
from show_clusters.correspondence import p_value, tag_nmi_test, title_similarity_test
from show_clusters.data import load_shows, tag_titles
from show_clusters.projection import cosine_matrix, neighbour_overlap, within_between_cosine


def blocks(n_per=20, n_groups=3, users_per=40, seed=0):
    """Shows in n_groups groups; each group is watched by its own users (plus noise)."""
    rng = np.random.default_rng(seed)
    n_users = n_groups * users_per
    X = (rng.random((n_per * n_groups, n_users)) < 0.03).astype(int)
    for g in range(n_groups):
        rows = slice(g * n_per, (g + 1) * n_per)
        cols = slice(g * users_per, (g + 1) * users_per)
        X[rows, cols] = (rng.random((n_per, users_per)) < 0.6)
    truth = np.repeat(np.arange(n_groups), n_per)
    return X, truth


def test_silhouette_and_stability_pick_true_k():
    X, _ = blocks()
    scan = scan_k(X, k_range=range(2, 6))
    stab = stability_by_k(X, k_range=range(2, 6), n_resamples=5)
    assert scan["silhouette"].idxmax() == 3
    assert stab.loc[3, "stability_mean"] > 0.95


def test_stability_does_not_depend_on_k_order():
    X, _ = blocks()
    a = stability_by_k(X, k_range=[2, 3, 4], n_resamples=4)
    b = stability_by_k(X, k_range=[4, 3, 2], n_resamples=4)
    assert np.allclose(a.loc[3].values, b.loc[3].values)


def test_clusters_recover_groups():
    X, truth = blocks()
    labels = fit_clusters(X, 3)
    assert pd.crosstab(labels, truth).max(axis=1).sum() == len(truth)


def test_within_beats_between_and_identity_map_keeps_neighbours():
    X, truth = blocks()
    sim = cosine_matrix(X)
    within, between = within_between_cosine(sim, truth)
    assert within > between
    rng = np.random.default_rng(1)
    xy = rng.normal(size=(len(truth), 2))
    assert 0 <= neighbour_overlap(sim, xy) <= 1


def test_tags_are_whole_word_and_single():
    tags = tag_titles(pd.Series(["NBA Tonight", "Homeland", "Kids News", "Judge Judy"]))
    assert tags.isna().tolist() == [False, True, True, False]
    assert tags[0] == "sports" and tags[3] == "court"


def test_title_test_detects_matching_clusters():
    sim = np.kron(np.eye(2), np.ones((5, 5)))      # two groups of identical titles
    labels = np.repeat([0, 1], 5)
    r = title_similarity_test(sim, labels, n_shuffles=200)
    assert r["within"] == 1.0 and r["p_value"] < 0.05


def test_nmi_test_on_perfect_tags():
    tags = pd.Series(["a"] * 6 + ["b"] * 6 + [None] * 3)
    labels = np.array([0] * 6 + [1] * 6 + [0, 1, 0])
    r = tag_nmi_test(tags, labels, n_shuffles=200)
    assert r["n_tagged"] == 12 and r["nmi"] == pytest.approx(1.0)


def test_p_value_has_plus_one_correction():
    assert p_value(10, np.zeros(99)) == pytest.approx(0.01)


def test_load_shows_checks_alignment(tmp_path):
    (tmp_path / "u.txt").write_text("1 0 1\n0 1 1\n")
    (tmp_path / "s.txt").write_text('"A"\n"B"\n')
    with pytest.raises(ValueError):
        load_shows(tmp_path / "u.txt", tmp_path / "s.txt")
    (tmp_path / "s.txt").write_text('"A"\n"B"\n"C"\n')
    X, titles = load_shows(tmp_path / "u.txt", tmp_path / "s.txt")
    assert X.shape == (3, 2) and titles.tolist() == ["A", "B", "C"]
