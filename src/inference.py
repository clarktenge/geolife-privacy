"""How much does an "anonymous" trace reveal? Experiments for the privacy part of the project.

Everything here uses only the GeoLife data itself (no outside information), and results are
reported as aggregates. We never look up what is at a person's home or work location.

- `routine_profile`: what we can say about each user's daily life (home, work, commute times).
- `days_needed_for_home`: how many days of data does it take to find someone's home?
- `sparse_ping_home`: does it still work if the phone reports its location only every few hours?
- `home_work_anonymity`: how many users share the same (home area, work area) pair?
"""

import numpy as np
import pandas as pd

from src.places import NIGHT_HOURS, WORK_HOURS, expand_to_hours


def _time_of_day_h(ts):
    """Clock time as decimal hours (e.g. 08:30 -> 8.5)."""
    return ts.dt.hour + ts.dt.minute / 60


def routine_profile(stays, places_labeled):
    """One row per user summarising what the trace reveals about their routine.

    Columns: has_home, has_work, home_work_km, leave_home_h (median weekday time of leaving
    home in the morning), arrive_home_h (median weekday time of getting home in the evening),
    work_days_share (share of observed weekdays with a stay at work), n_regular_places
    (places with >= 5 visits), home_x/home_y and work_x/work_y (metres, for internal use).
    """
    pl = places_labeled
    home = pl[pl.label == "home"].set_index("user_id")[["place_id", "x", "y"]]
    work = pl[pl.label == "work"].set_index("user_id")[["place_id", "x", "y"]]
    users = pd.Index(sorted(stays.user_id.unique()), name="user_id")
    prof = pd.DataFrame(index=users)
    prof["has_home"] = prof.index.isin(home.index)
    prof["has_work"] = prof.index.isin(work.index)
    prof["home_x"], prof["home_y"] = home.x, home.y
    prof["work_x"], prof["work_y"] = work.x, work.y
    prof["home_work_km"] = np.hypot(prof.home_x - prof.work_x, prof.home_y - prof.work_y) / 1000

    s = stays.merge(home.place_id.rename("home_place"), left_on="user_id",
                    right_index=True, how="left")
    at_home = s[s.place_id == s.home_place]
    wk = at_home.leave.dt.dayofweek < 5
    leave_h = _time_of_day_h(at_home.leave)
    morning = at_home[wk & leave_h.between(5, 12)]
    prof["leave_home_h"] = _time_of_day_h(morning.leave).groupby(morning.user_id).median()
    arr_h = _time_of_day_h(at_home.arrival)
    evening = at_home[(at_home.arrival.dt.dayofweek < 5) & arr_h.between(15, 24)]
    prof["arrive_home_h"] = _time_of_day_h(evening.arrival).groupby(evening.user_id).median()

    s = stays.merge(work.place_id.rename("work_place"), left_on="user_id",
                    right_index=True, how="left")
    s["day"] = s.arrival.dt.normalize()
    wkday = s[s.arrival.dt.dayofweek < 5]
    obs_days = wkday.groupby("user_id").day.nunique()
    work_days = wkday[wkday.place_id == wkday.work_place].groupby("user_id").day.nunique()
    prof["work_days_share"] = (work_days / obs_days).where(prof.has_work)

    prof["n_regular_places"] = (pl[pl.n_visits >= 5].groupby("user_id").size()
                                .reindex(users, fill_value=0))
    return prof


def days_needed_for_home(stays, profile, ks=(1, 2, 3, 5, 7, 14, 30), n_draws=20,
                         tol_m=200, seed=42, recorded_nights_only=False):
    """How many random days of data are needed to find a person's home?

    For each user with a home label (from all their data), repeatedly pick k random
    "days" (06:00 to 06:00) from the days they have stays, keep only the stays in those
    days, and guess home: snap the stays to a 200 m grid and take the cell with the most
    minutes between 22:00 and 06:00 (so evidence adds up over several nights); the guess
    is the mean position of the stays in that cell.
    The guess is correct if it lies within `tol_m` metres of the full-data home.
    If the chosen days contain no night-time stay at all, the guess counts as a failure.

    With `recorded_nights_only=True`, the k days are drawn only from days whose night
    (22:00-06:00) was actually recorded, i.e. it simulates a phone that is never switched
    off: "how many nights of location data does it take?"

    Returns one row per (user, k): share of draws that found the home.
    Only users with at least k (recorded) days are used for a given k.
    """
    rng = np.random.default_rng(seed)
    hours = expand_to_hours(stays.reset_index(drop=True))
    hours["night_min"] = np.where(hours.hour.isin(NIGHT_HOURS), hours.minutes, 0.0)
    sx = stays["x"].to_numpy()
    sy = stays["y"].to_numpy()
    cell = (np.floor(sx / 200).astype(np.int64) * 100_000 + np.floor(sy / 200).astype(np.int64))
    rows = []
    homes = profile[profile.has_home]
    for uid, h in hours[hours.user_id.isin(homes.index)].groupby("user_id"):
        if recorded_nights_only:
            h = h[h.night_of.isin(h.loc[h.night_min > 0, "night_of"])]
        days, day_code = np.unique(h.night_of.to_numpy(), return_inverse=True)
        stay_idx = h.stay_idx.to_numpy()
        night = h.night_min.to_numpy()
        hx, hy = homes.loc[uid, ["home_x", "home_y"]]
        for k in ks:
            if len(days) < k:
                continue
            hits = 0
            for _ in range(n_draws):
                chosen = rng.choice(len(days), size=k, replace=False)
                m = np.isin(day_code, chosen) & (night > 0)
                if not m.any():
                    continue
                si = stay_idx[m]
                per_cell = pd.Series(night[m]).groupby(cell[si]).sum()
                best = per_cell.idxmax()
                members = np.unique(si[cell[si] == best])
                gx, gy = sx[members].mean(), sy[members].mean()
                hits += np.hypot(gx - hx, gy - hy) <= tol_m
            rows.append(dict(user_id=uid, k_days=k, share_found=hits / n_draws))
    return pd.DataFrame(rows)


def sparse_ping_home(points, profile, intervals_h=(1, 4, 12), cell_m=200, seed=42):
    """Can home still be found if the phone reports its position only every few hours?

    Simulates a location-sharing app: from the dense GeoLife trace we keep ONE random GPS
    fix per user per time window (every 1, 4 or 12 hours). Without enough points for
    stay-point detection, we guess home in the simplest way: snap night-time (22:00-06:00)
    fixes to a `cell_m` grid and take the cell with the most fixes; the guess is the mean
    position of the fixes in that cell.

    Returns one row per (user, interval): number of night fixes kept and the distance (m)
    between the guess and the home found from the full data (NaN = no night fix at all).
    """
    homes = profile[profile.has_home][["home_x", "home_y"]]
    pts = points[points.user_id.isin(homes.index)][["user_id", "t_local", "x", "y"]]
    rng = np.random.default_rng(seed)
    pts = pts.assign(r=rng.random(len(pts)))
    rows = []
    for ih in intervals_h:
        win = pts.t_local.dt.floor(f"{ih}h")
        # one random fix per user per window: the one with the smallest random number
        keep = pts.groupby([pts.user_id, win])["r"].idxmin()
        p = pts.loc[keep.to_numpy()]
        p = p[p.t_local.dt.hour.isin(NIGHT_HOURS)]
        p = p.assign(cx=(p.x // cell_m).astype(int), cy=(p.y // cell_m).astype(int))
        cnt = p.groupby(["user_id", "cx", "cy"]).agg(n=("x", "size"), gx=("x", "mean"),
                                                     gy=("y", "mean")).reset_index()
        best = cnt.loc[cnt.groupby("user_id")["n"].idxmax()].set_index("user_id")
        res = homes.join(best[["gx", "gy"]], how="left")
        res["n_night_fixes"] = p.groupby("user_id").size().reindex(res.index, fill_value=0)
        res["error_m"] = np.hypot(res.gx - res.home_x, res.gy - res.home_y)
        res["interval_h"] = ih
        rows.append(res.reset_index()[["user_id", "interval_h", "n_night_fixes", "error_m"]])
    return pd.concat(rows, ignore_index=True)


def home_work_anonymity(profile, cell_sizes_m=(500, 1000, 2000, 5000)):
    """How many users share the same home area, and the same (home area, work area) pair?

    Snap home and work to a grid of the given size. The *anonymity set* of a user is the
    number of users (including themselves) in the same cell (home only) or the same pair
    of cells (home + work). Size 1 = unique: knowing just these two areas singles them out
    within this dataset.

    Returns one row per cell size: share of users unique by home only, and by home + work.
    """
    p = profile[profile.has_home & profile.has_work]
    rows = []
    for c in cell_sizes_m:
        hc = list(zip((p.home_x // c).astype(int), (p.home_y // c).astype(int)))
        wc = list(zip((p.work_x // c).astype(int), (p.work_y // c).astype(int)))
        h = pd.Series(hc, index=p.index)
        hw = pd.Series(list(zip(hc, wc)), index=p.index)
        set_h = h.map(h.value_counts())
        set_hw = hw.map(hw.value_counts())
        rows.append(dict(cell_m=c, n_users=len(p),
                         unique_by_home=(set_h == 1).mean(),
                         unique_by_home_and_work=(set_hw == 1).mean(),
                         median_set_home=set_h.median(),
                         median_set_home_work=set_hw.median()))
    return pd.DataFrame(rows)
