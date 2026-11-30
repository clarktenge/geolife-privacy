"""Significant places: cluster each user's stay points with DBSCAN (Ester et al. 1996).

A person stops at the same places again and again (home, work, a favourite canteen).
Each visit gives a stay point at a slightly different position, so repeated visits form a
dense cloud of stay points. DBSCAN finds these clouds:

- `eps_m`: two stay points within this distance (metres) are neighbours.
- `min_samples`: a place needs at least this many stay points (visits) close together.
- Stay points that belong to no dense cloud are labelled -1 ("noise" = one-off stops).
"""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


def cluster_stays(stays, eps_m=150.0, min_samples=3):
    """Run DBSCAN separately for each user on stay-point x/y (metres).

    Returns a copy of `stays` with a `place_id` column: -1 for noise, otherwise 0, 1, 2, ...
    numbered within each user (0 = the place with the most visits).
    """
    stays = stays.copy()
    stays["place_id"] = -1
    for uid, idx in stays.groupby("user_id").groups.items():
        xy = stays.loc[idx, ["x", "y"]].to_numpy()
        if len(xy) < min_samples:
            continue
        labels = DBSCAN(eps=eps_m, min_samples=min_samples).fit_predict(xy)
        # renumber so 0 = most visited place, 1 = second, ...
        real = labels[labels >= 0]
        if len(real):
            order = pd.Series(real).value_counts().index
            remap = {old: new for new, old in enumerate(order)}
            labels = np.array([remap.get(l, -1) for l in labels])
        stays.loc[idx, "place_id"] = labels
    return stays


def summarize_places(stays):
    """One row per (user, place): centre, number of visits, total hours, distinct days.

    `stays` must have a `place_id` column from `cluster_stays`; noise (-1) is excluded.
    """
    s = stays[stays["place_id"] >= 0].copy()
    s["day"] = s["arrival"].dt.normalize()
    places = s.groupby(["user_id", "place_id"]).agg(
        x=("x", "mean"), y=("y", "mean"), lat=("lat", "mean"), lon=("lon", "mean"),
        n_visits=("x", "size"),
        total_hours=("duration_min", lambda d: d.sum() / 60),
        n_days=("day", "nunique"),
        first_visit=("arrival", "min"), last_visit=("leave", "max"),
    ).reset_index()
    return places


def dbscan_sensitivity(stays, eps_values=(100, 150, 200), min_samples_values=(3, 5)):
    """How do the results change with the DBSCAN parameters?

    Returns a table with, for each (eps, min_samples): median places per user, share of
    stays assigned to a place (not noise), and the median radius of places (metres).
    """
    rows = []
    for eps in eps_values:
        for ms in min_samples_values:
            c = cluster_stays(stays, eps_m=eps, min_samples=ms)
            inplace = c[c.place_id >= 0]
            per_user = inplace.groupby("user_id")["place_id"].nunique()
            per_user = per_user.reindex(c.user_id.unique(), fill_value=0)
            # radius = median distance of a place's stays from its centre
            ctr = inplace.groupby(["user_id", "place_id"])[["x", "y"]].transform("mean")
            dist = np.hypot(inplace.x - ctr.x, inplace.y - ctr.y)
            rad = dist.groupby([inplace.user_id, inplace.place_id]).median()
            rows.append(dict(eps_m=eps, min_samples=ms,
                             median_places_per_user=per_user.median(),
                             share_stays_in_places=len(inplace) / len(c),
                             median_place_radius_m=rad.median()))
    return pd.DataFrame(rows)
