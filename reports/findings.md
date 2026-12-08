# Findings

All numbers come from `python scripts/run_pipeline.py` (seed 0). Data: 563 shows x 9,985 users, 13.5% of cells are 1.

## 1. Choosing k

Each show is a row of 0/1 values (which users watched it), scaled to length 1 so shows group by *who* watches them rather than by how many. KMeans (n_init=10) for k = 2 to 15.

| k | Silhouette | Stability (ARI, mean ± std) |
|---|---|---|
| 5 | 0.0514 | 0.800 ± 0.086 |
| 6 | 0.0439 | 0.805 ± 0.088 |
| 8 | 0.0515 | 0.725 ± 0.100 |
| **9** | **0.0549** | **0.848 ± 0.170** |
| 10 | 0.0561 | 0.601 ± 0.134 |

Stability: cluster all users, then re-cluster on 20 random 80% subsets of users (the same 20 subsets for every k) and compare with the Adjusted Rand Index. k = 2 and 3 score higher (1.000 and 0.971) but only split shows into very broad groups.

**Chosen k = 9.** Its silhouette is 0.0012 below the best (k = 10), and its stability is the highest from k = 4 upward. k = 10 is rejected because its stability falls to 0.601. The margin over k = 5 and 6 is only about 0.04, and every silhouette is below 0.06, so the structure is weak.

Cluster sizes: 82, 80, 35, 28, 136, 15, 16, 137, 34.

![k selection](k_selection.png)

## 2. What the 2-D maps support

| Check (original space) | PCA | t-SNE |
|---|---|---|
| Share of each show's 10 nearest neighbours kept in the map | 0.169 | 0.585 |
| Rank correlation of cluster-centre distances, original vs map | 0.218 | 0.691 |

PCA's two axes keep 8.1% of the variance. Shows in the same cluster have mean cosine similarity 0.247, against 0.145 across clusters.

**Supported:** clusters group similar shows, and t-SNE keeps most local neighbourhoods.

**Not supported, though it looks true:** "nine separate islands". In the t-SNE map cluster 0 splits into 8 blobs and cluster 7 into 11 (DBSCAN, eps = 2 x the median 5th-neighbour distance). Cluster 7's blobs have cosine similarity 0.119 with each other, below the 0.145 between different clusters, so cluster 7 is a loose catch-all group. t-SNE keeps neighbours, not distances between groups, so gaps between blobs carry no meaning. Blob counts depend on the DBSCAN setting.

![maps](maps.png)

## 3. Do the clusters match the titles?

Titles are the only metadata. Reading each cluster's 10 most-watched titles:

| Cluster | Shows | Most-watched examples |
|---|---|---|
| 0 | 82 | Family Guy, Friends, The Simpsons |
| 1 | 80 | SpongeBob SquarePants, iCarly, Phineas and Ferb |
| 2 | 35 | House Hunters, Good Eats, Food Network Challenge |
| 3 | 28 | NCAA Basketball, SportsCenter, NBA Playoffs |
| 4 | 136 | local news (FOX 28, 10TV), Seinfeld, Today |
| 5 | 15 | CNN Newsroom, Larry King Live, MSNBC Live |
| 6 | 16 | The O'Reilly Factor, Hannity, FOX & Friends |
| 7 | 137 | Cops, How It's Made, Judge Joe Brown, Maury |
| 8 | 34 | Dora the Explorer, The Backyardigans, Wonder Pets! |

**Measure 1: title-word similarity (TF-IDF cosine).** Same cluster 0.0038, different clusters 0.0012, shuffled labels 0.0017 (95th percentile 0.0020, p = 0.001 over 1,000 shuffles). Values are small because only 0.5% of title pairs share any word. Per cluster against random show sets of the same size: clusters 2, 3, 4 and 6 are well above the 95th percentile, cluster 5 only just (0.0077 vs 0.0074), and clusters 0, 1, 7 and 8 are not. Sports is strongest (0.0394 vs 0.0047). Kids' clusters 1 and 8 fail because titles like "SpongeBob" share no words.

**Measure 2: keyword tags.** 92 of 563 shows (16.3%) get exactly one tag (news, sports, home_food, court, kids) by whole-word keywords. NMI between tags and clusters is 0.552, against 0.114 for shuffled clusters (95th percentile 0.151, p = 0.001). 20 of 22 sports titles are in cluster 3 and 13 of 23 home/food titles in cluster 2. News splits: 16 of 26 in cluster 4, 5 in cluster 6, 2 in cluster 5.

**Beyond genre:** CNN/MSNBC (cluster 5) and Fox News (cluster 6) are separate clusters, so viewers follow the network, not only the genre.

## Limits

- The keyword lists were written after reading the clusters, so they may favour them.
- Only 16.3% of shows are tagged, and some tags are crude ("Report" also matches The Colbert Report).
- Cluster 7 is a loose group and cluster 4 mixes local news with network sitcoms.
- Title-based checks cannot test clusters that titles do not describe.
