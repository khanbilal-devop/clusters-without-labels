"""Run the whole study: load -> choose k -> project -> correspondence.

Usage (after `pip install -e .`):  python scripts/run_pipeline.py
Writes outputs/k_selection.png and outputs/maps.png.
"""
import numpy as np
import pandas as pd

from show_clusters.clustering import fit_clusters, scan_k, stability_by_k
from show_clusters.config import CHOSEN_K, OUTPUT_DIR, SECOND_BEST_K
from show_clusters.correspondence import (per_cluster_title_similarity,
                                          tag_nmi_test, title_similarity_matrix,
                                          title_similarity_test, top_titles)
from show_clusters.data import load_shows, tag_titles
from show_clusters.plots import plot_k_selection, plot_maps
from show_clusters.projection import (blob_table, centre_distance_corr,
                                      cosine_matrix, neighbour_overlap, project,
                                      within_between_cosine)

pd.set_option("display.width", 120)


def section(title):
    """Print a section header."""
    print(f"\n{'=' * 8} {title} {'=' * 8}")


def main():
    """Run every stage and print the evidence."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    X, titles = load_shows()
    print(f"{X.shape[0]} shows x {X.shape[1]} users, {X.mean():.3%} of cells are 1")

    section("1. Choosing k")
    table = scan_k(X).join(stability_by_k(X))
    print(table.round(4))
    for k in (CHOSEN_K - 1, CHOSEN_K, SECOND_BEST_K):
        r = table.loc[k]
        print(f"k={k}: silhouette {r.silhouette:.4f}, stability "
              f"{r.stability_mean:.3f} ± {r.stability_std:.3f}")
    plot_k_selection(table, CHOSEN_K, OUTPUT_DIR / "k_selection.png")
    labels = fit_clusters(X, CHOSEN_K)
    print(f"Chosen k = {CHOSEN_K}; cluster sizes:", np.bincount(labels).tolist())

    section("2. Projections")
    pca_xy, tsne_xy, var = project(X)
    print("PCA variance kept by 2 axes:", var.round(3), "total", round(var.sum(), 3))
    sim = cosine_matrix(X)
    within, between = within_between_cosine(sim, labels)
    print(f"Mean cosine similarity: within clusters {within:.3f}, between {between:.3f}")
    for name, xy in [("PCA", pca_xy), ("t-SNE", tsne_xy)]:
        print(f"{name}: 10-NN overlap {neighbour_overlap(sim, xy):.3f}, "
              f"centre-distance rank corr {centre_distance_corr(X, xy, labels):.3f}")
    print("\nt-SNE blobs per cluster (cosine in the original space):")
    print(blob_table(sim, tsne_xy, labels).round(3))
    tags = tag_titles(titles)
    plot_maps(pca_xy, tsne_xy, labels, tags, titles, X.sum(axis=1),
              OUTPUT_DIR / "maps.png")

    section("3. Do clusters match the titles?")
    for c, names in top_titles(X, titles, labels).items():
        print(f"Cluster {c} ({(labels == c).sum()} shows): " + "; ".join(names))
    ts = title_similarity_matrix(titles)
    t = title_similarity_test(ts, labels)
    print(f"\nTitle similarity: same cluster {t['within']:.4f}, different "
          f"{t['between']:.4f}; shuffled mean {t['null_mean']:.4f}, 95th "
          f"{t['null_95th']:.4f}, p = {t['p_value']:.4f}")
    print(f"Share of title pairs with any common word: "
          f"{t['share_pairs_with_common_word']:.3f}")
    print(per_cluster_title_similarity(ts, labels).round(4))
    n = tag_nmi_test(tags, labels)
    print(f"\nTagged shows: {n['n_tagged']} ({n['share_tagged']:.1%})")
    print(n["contingency"])
    print(f"NMI {n['nmi']:.3f}; shuffled mean {n['null_mean']:.3f}, 95th "
          f"{n['null_95th']:.3f}, p = {n['p_value']:.4f}")


if __name__ == "__main__":
    main()
