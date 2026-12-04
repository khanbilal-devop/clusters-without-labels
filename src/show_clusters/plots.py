"""Charts, saved to files (matplotlib is only needed here)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import TAGS


def plot_k_selection(table, chosen_k, out_path):
    """Inertia, silhouette and stability against k, with the chosen k marked."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    panels = [("inertia", "Inertia (elbow)", None),
              ("silhouette", "Silhouette (higher is better)", None),
              ("stability_mean", "Stability: ARI on 80% of users", "stability_std")]
    for ax, (col, title, err) in zip(axes, panels):
        ax.errorbar(table.index, table[col], yerr=table[err] if err else None,
                    marker="o", capsize=3)
        ax.axvline(chosen_k, color="#c0392b", linestyle="--", linewidth=1.2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("k")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_maps(pca_xy, tsne_xy, labels, tags, titles, viewers, out_path):
    """PCA and t-SNE maps: top row by cluster, bottom row by keyword tag."""
    colours = dict(zip(TAGS, ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]))
    top = np.argsort(-np.asarray(viewers))[:10]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))
    for col, (xy, name) in enumerate([(pca_xy, "PCA"), (tsne_xy, "t-SNE")]):
        ax = axes[0, col]
        ax.scatter(xy[:, 0], xy[:, 1], c=labels, cmap="tab10", s=14)
        for i in top:
            ax.annotate(titles.iloc[i], xy[i], fontsize=7)
        ax.set_title(f"{name}, coloured by cluster (k = {int(np.max(labels)) + 1})")
        ax = axes[1, col]
        ax.scatter(xy[:, 0], xy[:, 1], c="lightgrey", s=10)
        for tag, colour in colours.items():
            m = (tags == tag).to_numpy()
            ax.scatter(xy[m, 0], xy[m, 1], s=24, color=colour, label=tag)
        ax.legend(fontsize=7)
        ax.set_title(f"{name}, coloured by keyword tag (grey = untagged)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
