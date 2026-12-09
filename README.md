# clusters-without-labels

[![tests](https://github.com/khanbilal-devop/clusters-without-labels/actions/workflows/tests.yml/badge.svg)](https://github.com/khanbilal-devop/clusters-without-labels/actions/workflows/tests.yml)

**How do you know clusters are real when there are no labels?** This project clusters 563 TV shows by which of 9,985 viewers watch them, then tests the clusters four ways: silhouette, stability under resampling, checks of the 2-D maps against the original space, and agreement with the show titles against shuffled-label baselines.

## The problem

The data is a 0/1 table: one row per viewer, one column per show, 1 if the viewer watched the show (13.5% of cells are 1). The only other information is each show's title. There is no genre label, so nothing tells you the "right" answer.

Each show is described by the set of viewers who watch it, scaled to length 1 so that shows are grouped by *who* watches them, not by how popular they are. Then KMeans groups the shows.

The hard part is not running KMeans but deciding whether its output means anything. Every check below is compared with a baseline, so a number is only called good if it beats chance.

## Results

**k = 9 clusters**, chosen on two criteria:

| k | Silhouette | Stability (ARI on 80% of viewers, mean ± std) |
|---|---|---|
| 8 | 0.0515 | 0.725 ± 0.100 |
| **9** | **0.0549** | **0.848 ± 0.170** |
| 10 | 0.0561 | 0.601 ± 0.134 |

k = 10 has a slightly higher silhouette (+0.0012) but its clusters change much more when viewers are dropped. Every silhouette is below 0.06, so the structure is real but weak.

![k selection](reports/k_selection.png)

**What the clusters are** (from each cluster's most-watched titles): adult sitcoms, kids' sitcoms, home and food, sports, local news with network shows, CNN/MSNBC, Fox News, a loose reality/court/documentary group, and preschool.

**Do they match the titles?**

| Measure | Clusters | Shuffled baseline (1,000 shuffles) |
|---|---|---|
| Title-word similarity within clusters (TF-IDF) | 0.0038 | 0.0017 (95th pct 0.0020), p = 0.001 |
| Keyword tags vs clusters (NMI, 92 tagged shows) | 0.552 | 0.114 (95th pct 0.151), p = 0.001 |

20 of 22 sports titles land in one cluster. CNN/MSNBC and Fox News form *separate* clusters, so viewers follow the network, not only the genre.

![PCA and t-SNE maps](reports/maps.png)

Full numbers, per-cluster tables and the cluster contents are in [reports/findings.md](reports/findings.md).

## How the clusters were tested

| Check | What it asks | What it showed |
|---|---|---|
| Silhouette | Are shows closer to their own cluster than to others? | Best 0.0561 (k = 10); k = 9 is 0.0549 |
| Stability | Do the same clusters come back on a random 80% of viewers? | k = 9: ARI 0.848, the highest from k = 4 up |
| Within vs between similarity | Are shows in one cluster watched by the same people? | Cosine 0.247 within, 0.145 between |
| Neighbour overlap | Does the 2-D map keep each show's 10 nearest neighbours? | t-SNE 0.585, PCA 0.169 |
| t-SNE blobs | Are separate-looking islands really different? | Cluster 7 splits into 11 blobs that are less alike (0.119) than different clusters (0.145) |
| Title similarity | Do titles in one cluster share words more than chance? | 0.0038 vs 0.0017 shuffled, p = 0.001 |
| Keyword tags | Do sports/news/kids/etc. titles land together? | NMI 0.552 vs 0.114 shuffled, p = 0.001 |

## What I learned

- **Two criteria are better than one.** Silhouette alone picks k = 10; stability shows those clusters fall apart (0.601) when viewers are dropped.
- **Resampling code must not depend on loop order.** An early version drew new random subsets inside the loop over k, so each k was tested on different subsets and the result depended on the order of k values. Drawing the subsets once fixed it; a unit test now checks it.
- **A pretty t-SNE map is not evidence.** t-SNE kept 58.5% of local neighbours but split one cluster into 11 islands that are no more alike than different clusters.
- **Every score needs a baseline.** Title similarity of 0.0038 sounds tiny until it is compared with 0.0017 for shuffled labels.
- **Measures have blind spots.** Kids' clusters fail the title-word test because "SpongeBob" and "iCarly" share no words, though they are clearly kids' shows.

## Measured limits

- Silhouettes are all below 0.06, and k = 9 beats k = 5 and 6 on stability by only about 0.04.
- The keyword lists were written after reading the clusters, so they may favour them. Only 92 of 563 shows (16.3%) are tagged.
- Cluster 7 (137 shows) is a loose catch-all, and cluster 4 mixes local news with network sitcoms.
- t-SNE blob counts depend on the DBSCAN setting.

## Data

The data files are not included in this repository. Put `user-shows.txt` (9,985 x 563, space-separated 0/1) and `shows.txt` (563 titles, one per line) in `data/`, or set `SHOW_CLUSTERS_DATA` to the folder that holds them. See [data/README.md](data/README.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # exact tested versions
pip install -e .                  # makes `show_clusters` importable
pytest                            # unit tests on synthetic data, no data files needed
python scripts/run_pipeline.py    # needs the data; about 3 minutes; writes outputs/
jupyter notebook notebooks/walkthrough.ipynb   # same study, step by step
```

Tested with Python 3.14.3 and the versions in `requirements.txt`. GitHub Actions runs the unit tests on every push (the full pipeline needs the data, so it is not run there).

## Layout

```
data/                     put user-shows.txt and shows.txt here (see data/README.md)
src/show_clusters/
  config.py               paths, seed, k range, resample settings
  data.py                 load the matrix and titles; keyword tags
  clustering.py           silhouette, inertia, stability (ARI) per k; final clusters
  projection.py           PCA / t-SNE and their checks in the original space
  correspondence.py       title similarity and tag NMI vs shuffled baselines
  plots.py                k-selection chart, PCA / t-SNE maps
scripts/run_pipeline.py   whole study, start to finish
notebooks/walkthrough.ipynb  step-by-step version with outputs
reports/                  findings.md, k_selection.png, maps.png
tests/
pyproject.toml, requirements.txt, LICENSE, .github/workflows/tests.yml
```

## License

MIT, see [LICENSE](LICENSE).
