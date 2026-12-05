"""Uniqueness of mobility traces (de Montjoye et al. 2013, "Unique in the Crowd").

Idea: an outsider learns a few places and times where a person was (from a receipt, a
social-media post, seeing them on the street). How many such points are needed before only
ONE trace in an "anonymous" dataset matches them all?

Steps:
1. Discretize every trace into *spatio-temporal points* ("visits"): a grid cell of size
   `cell_m` and a time bin of `bin_h` hours. A user's trace becomes the set of distinct
   (cell, time bin) pairs they were seen in.
2. For each user, draw p of their visits at random (the outsider's knowledge).
3. The user is *unique* if no other user's set contains all p visits.
4. Repeat many draws per user; the fraction of unique users vs p is the uniqueness curve.

Three versions of what the outsider knows about time (`time_mode`):
- "absolute": the exact date and time ("Tue 14 Oct 2008, 09:00-10:00"), as in de Montjoye.
- "week": only the day of the week and time ("on Tuesdays, 09:00-10:00"), i.e. knowledge
  of someone's usual routine, with no specific date.
- "day": only the time of day ("09:00-10:00"), the weakest knowledge.
"""

import numpy as np
import pandas as pd


def make_visits(points, cell_m=500, bin_h=1, time_mode="absolute"):
    """Turn GPS points into each user's set of distinct (grid cell, time bin) visits.

    Parameters
    ----------
    points : DataFrame with user_id, t_local, x, y (metres, UTM 50N).
    cell_m : grid cell size in metres.
    bin_h : time bin length in hours.
    time_mode : "absolute", "week" or "day" (see module docstring).

    Returns DataFrame with one row per distinct (user_id, visit_id).
    """
    cx = (points["x"].to_numpy() // cell_m).astype(np.int64)
    cy = (points["y"].to_numpy() // cell_m).astype(np.int64)
    t = points["t_local"]
    if time_mode == "absolute":
        hours = t.to_numpy().astype("datetime64[h]").astype(np.int64)
        tb = hours // bin_h
    elif time_mode == "week":
        tb = (t.dt.dayofweek.to_numpy() * 24 + t.dt.hour.to_numpy()) // bin_h
    elif time_mode == "day":
        tb = t.dt.hour.to_numpy() // bin_h
    else:
        raise ValueError(time_mode)
    v = pd.DataFrame({"user_id": points["user_id"].to_numpy(), "cx": cx, "cy": cy, "tb": tb})
    v = v.drop_duplicates()
    v["visit_id"] = v.groupby(["cx", "cy", "tb"]).ngroup()
    return v[["user_id", "visit_id"]].reset_index(drop=True)


def uniqueness_curve(visits, ps=(1, 2, 3, 4, 5, 6), n_draws=100, seed=42):
    """Fraction of users singled out by p random points of their own trace.

    For each user and each p, draws `n_draws` random sets of p distinct visits and checks
    whether any other user also has all of them. Returns one row per (user_id, p) with
    share_unique = fraction of draws in which the user was the only match.
    Users with fewer than p visits are skipped for that p.
    """
    rng = np.random.default_rng(seed)
    # inverted index: for each visit, the set of users seen there
    users_at = visits.groupby("visit_id")["user_id"].agg(frozenset).to_dict()
    per_user = {u: g.to_numpy() for u, g in visits.groupby("user_id")["visit_id"]}
    rows = []
    for p in ps:
        for uid, vs in per_user.items():
            if len(vs) < p:
                continue
            hits = 0
            for _ in range(n_draws):
                chosen = rng.choice(vs, size=p, replace=False)
                match = users_at[chosen[0]]
                for v in chosen[1:]:
                    match = match & users_at[v]
                    if len(match) == 1:
                        break
                hits += len(match) == 1
            rows.append((uid, p, hits / n_draws))
    return pd.DataFrame(rows, columns=["user_id", "p", "share_unique"])


def resolution_grid(points, cells_m, bins_h, time_mode="absolute", ps=(1, 2, 3, 4, 5, 6),
                    n_draws=100, seed=42):
    """Run `uniqueness_curve` for every combination of cell size and time bin.

    Returns one row per (cell_m, bin_h, p): mean share of unique users and number of users.
    """
    out = []
    for c in cells_m:
        for b in bins_h:
            v = make_visits(points, cell_m=c, bin_h=b, time_mode=time_mode)
            cur = uniqueness_curve(v, ps=ps, n_draws=n_draws, seed=seed)
            agg = cur.groupby("p").share_unique.agg(["mean", "size"]).reset_index()
            agg.columns = ["p", "unique", "n_users"]
            agg.insert(0, "bin_h", b)
            agg.insert(0, "cell_m", c)
            agg["time_mode"] = time_mode
            out.append(agg)
    return pd.concat(out, ignore_index=True)


def crowd_size_effect(visits, sizes=(10, 20, 40, 80), p=2, n_subsets=10, n_draws=50,
                      seed=42):
    """How does uniqueness depend on how many people are in the dataset?

    Repeatedly keeps a random subset of `size` users and measures the share unique at p
    points within that subset only. With more people, matches by chance become more likely,
    so uniqueness should fall as the crowd grows. This shows how GeoLife's small crowd
    (92 users) affects the results.
    """
    rng = np.random.default_rng(seed)
    users = visits.user_id.unique()
    rows = []
    for n in sizes:
        if n > len(users):
            continue
        for i in range(n_subsets):
            sub = rng.choice(users, size=n, replace=False)
            cur = uniqueness_curve(visits[visits.user_id.isin(sub)], ps=(p,),
                                   n_draws=n_draws, seed=int(rng.integers(1e9)))
            rows.append((n, i, cur.share_unique.mean()))
    rows.append((len(users), 0, uniqueness_curve(visits, ps=(p,), n_draws=n_draws,
                                                 seed=seed).share_unique.mean()))
    return pd.DataFrame(rows, columns=["n_users", "subset", "unique"])
