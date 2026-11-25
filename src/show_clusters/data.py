"""Load the user x show matrix and the titles; keyword tags for titles."""
import re

import numpy as np
import pandas as pd

from .config import SHOWS_TXT, USER_SHOWS_TXT


def load_shows(user_shows_path=USER_SHOWS_TXT, shows_path=SHOWS_TXT):
    """Return (X, titles): one row per show described by which users watch it.

    X has shape (n_shows, n_users) with 0/1 entries; titles is a Series
    aligned row for row. Raises ValueError if titles and columns disagree.
    """
    watched = np.loadtxt(user_shows_path, dtype=int)      # users x shows
    with open(shows_path) as f:
        titles = [line.strip().strip('"') for line in f if line.strip()]
    if len(titles) != watched.shape[1]:
        raise ValueError(f"{len(titles)} titles but {watched.shape[1]} columns")
    return watched.T, pd.Series(titles, name="title")


# Keyword tags. These lists were written after reading the clusters, so they
# may favour them (see the findings report).
TAGS = {
    "news": ["news", "newsroom", "nightly", "eyewitness", "report", "cnn",
             "msnbc", "headlines"],
    "sports": ["nba", "nfl", "nhl", "mlb", "ncaa", "basketball", "football",
               "baseball", "hockey", "soccer", "golf", "nascar", "tennis",
               "playoffs", "sports", "sportscenter"],
    "home_food": ["house", "home", "homes", "food", "kitchen", "cooking",
                  "chef", "design", "garden"],
    "court": ["judge", "court", "law"],
    "kids": ["kids", "kid", "junior", "jr", "baby", "little"],
}


def tag_titles(titles, tags=TAGS):
    """One tag per title (whole-word match), or None if zero or several tags match."""
    def tag_one(title):
        words = set(re.findall(r"[a-z0-9]+", title.lower()))
        hits = [t for t, keys in tags.items() if words & set(keys)]
        return hits[0] if len(hits) == 1 else None
    return pd.Series(titles).map(tag_one)
