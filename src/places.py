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


# ---------------------------------------------------------------------------
# Home / work labelling
# ---------------------------------------------------------------------------

NIGHT_HOURS = [22, 23, 0, 1, 2, 3, 4, 5]   # 22:00-06:00
WORK_HOURS = range(9, 17)                  # 09:00-17:00, Monday-Friday


def expand_to_hours(stays):
    """Split every stay into the clock hours it covers.

    A stay from 21:40 to 00:15 becomes four rows: 21:00 (20 min), 22:00 (60),
    23:00 (60), 00:00 (15). This lets us ask "how many minutes did the person spend at
    each place between 22:00 and 06:00?" without any Python loop.

    Returns a DataFrame with one row per (stay, hour): stay_idx, user_id, place_id,
    hour_start, minutes, hour, dow (0 = Monday), night_of (the date a night belongs to:
    the night of Monday 22:00 to Tuesday 06:00 counts as Monday).
    """
    a = stays["arrival"].to_numpy("datetime64[s]")
    l = stays["leave"].to_numpy("datetime64[s]")
    h0 = a.astype("datetime64[h]")
    h1 = l.astype("datetime64[h]")
    n_hours = (h1 - h0).astype(np.int64) + 1

    idx = np.repeat(np.arange(len(stays)), n_hours)
    k = np.arange(len(idx)) - np.repeat(np.cumsum(n_hours) - n_hours, n_hours)
    hs = (h0[idx] + k.astype("timedelta64[h]")).astype("datetime64[s]")
    he = hs + np.timedelta64(3600, "s")
    minutes = (np.minimum(l[idx], he) - np.maximum(a[idx], hs)).astype(np.int64) / 60

    out = pd.DataFrame({
        "stay_idx": stays.index.to_numpy()[idx],
        "user_id": stays["user_id"].to_numpy()[idx],
        "place_id": stays["place_id"].to_numpy()[idx] if "place_id" in stays else -1,
        "hour_start": pd.to_datetime(hs),
        "minutes": minutes,
    })
    out = out[out.minutes > 0]
    out["hour"] = out.hour_start.dt.hour
    out["dow"] = out.hour_start.dt.dayofweek
    out["night_of"] = (out.hour_start - pd.Timedelta(hours=6)).dt.normalize()
    return out.reset_index(drop=True)


def _window_presence(hours):
    """Per (user, place): minutes and distinct nights/workdays inside the two windows."""
    night = hours[hours.hour.isin(NIGHT_HOURS)]
    work = hours[(hours.dow < 5) & hours.hour.isin(WORK_HOURS)]
    g_n = night.groupby(["user_id", "place_id"]).agg(
        night_min=("minutes", "sum"), n_nights=("night_of", "nunique"))
    g_w = work.groupby(["user_id", "place_id"]).agg(
        work_min=("minutes", "sum"),
        n_workdays=("hour_start", lambda t: t.dt.normalize().nunique()))
    return g_n.join(g_w, how="outer").fillna(0)


def label_home_work(stays, places, min_days=3):
    """Label each user's places as home, work or other.

    - **home** = the place where the user spends the most time between 22:00 and 06:00,
      seen on at least `min_days` different nights.
    - **work** = among the remaining places, the one with the most time on weekdays
      09:00-17:00, seen on at least `min_days` different weekdays.
    - everything else = **other**. A user may have no home and/or no work label if the
      data are too thin (e.g. the logger was always switched off at night).

    We use *time spent* in the window rather than the number of visits, so one long night
    counts more than several short evening stops.

    Returns `places` with columns night_min, n_nights, work_min, n_workdays, label.
    """
    hours = expand_to_hours(stays[stays.place_id >= 0])
    pres = _window_presence(hours)
    pl = places.merge(pres.reset_index(), on=["user_id", "place_id"], how="left").fillna(
        {"night_min": 0, "n_nights": 0, "work_min": 0, "n_workdays": 0})
    pl["label"] = "other"

    cand = pl[pl.n_nights >= min_days]
    home_idx = cand.groupby("user_id")["night_min"].idxmax()
    pl.loc[home_idx, "label"] = "home"

    cand = pl[(pl.label != "home") & (pl.n_workdays >= min_days)]
    work_idx = cand.groupby("user_id")["work_min"].idxmax()
    pl.loc[work_idx, "label"] = "work"
    return pl


def monthly_stability(stays, places_labeled, label="home", min_days=2):
    """Does the same place win the home (or work) rule month after month?

    For every user-month with enough data (the winning place seen on >= `min_days`
    nights/weekdays that month), find that month's winner and compare it with the
    label from the full data. There is no ground truth in GeoLife, so stability is our
    best check: a real home should win most months.

    Returns one row per user: n_months, n_match, share_match.
    """
    ref = places_labeled[places_labeled.label == label][["user_id", "place_id"]]
    ref = ref.rename(columns={"place_id": "ref_place"})
    hours = expand_to_hours(stays[stays.place_id >= 0])
    hours = hours[hours.user_id.isin(ref.user_id)]
    if label == "home":
        w = hours[hours.hour.isin(NIGHT_HOURS)].copy()
        w["day"] = w["night_of"]
    else:
        w = hours[(hours.dow < 5) & hours.hour.isin(WORK_HOURS)].copy()
        w["day"] = w.hour_start.dt.normalize()
        # work is chosen among non-home places, so exclude home here too
        home = places_labeled[places_labeled.label == "home"][["user_id", "place_id"]]
        w = w.merge(home.assign(is_home=True), on=["user_id", "place_id"], how="left")
        w = w[w.is_home.isna()].drop(columns="is_home")
    w["month"] = w["day"].dt.to_period("M")
    g = w.groupby(["user_id", "month", "place_id"]).agg(
        minutes=("minutes", "sum"), days=("day", "nunique")).reset_index()
    g = g[g.days >= min_days]
    winners = g.loc[g.groupby(["user_id", "month"])["minutes"].idxmax()]
    winners = winners.merge(ref, on="user_id")
    winners["match"] = winners.place_id == winners.ref_place
    out = winners.groupby("user_id").agg(n_months=("match", "size"), n_match=("match", "sum"))
    out["share_match"] = out.n_match / out.n_months
    return out.reset_index()
