"""Activity space: how large is the area a person uses in daily life?

Three standard measures, all computed in metres (UTM 50N):

- **Radius of gyration** r_g (Gonzalez et al. 2008): the typical distance of a person's
  locations from their own centre of mass, sqrt(mean squared distance to the centroid).
- **Convex hull area**: area of the smallest convex polygon containing all locations.
  Sensitive to single far-away trips and grows with the number of observations.
- **Standard deviational ellipse** (SDE): an ellipse one standard deviation wide along the
  main and the cross direction of the locations. Shows both size and orientation
  (e.g. a north-south commute corridor).
"""

import numpy as np
import pandas as pd
from shapely.geometry import MultiPoint


def radius_of_gyration(x, y):
    """sqrt(mean squared distance from the centroid), in the units of x/y."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.sqrt(np.mean((x - x.mean()) ** 2 + (y - y.mean()) ** 2)))


def convex_hull_area(x, y):
    """Area of the convex hull of the points (0 if fewer than 3 distinct points)."""
    pts = np.unique(np.c_[x, y], axis=0)
    if len(pts) < 3:
        return 0.0
    return float(MultiPoint(pts).convex_hull.area)


def std_ellipse(x, y):
    """Standard deviational ellipse (one standard deviation).

    Returns dict with centre cx, cy, semi-axes a >= b (same units as x/y), angle_deg of the
    major axis (counter-clockwise from east) and area = pi * a * b.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return dict(cx=np.nan, cy=np.nan, a=np.nan, b=np.nan, angle_deg=np.nan, area=np.nan)
    cov = np.cov(np.c_[x, y].T)
    vals, vecs = np.linalg.eigh(cov)           # ascending eigenvalues
    a, b = np.sqrt(vals[1]), np.sqrt(vals[0])
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    return dict(cx=x.mean(), cy=y.mean(), a=a, b=b, angle_deg=angle, area=np.pi * a * b)


def user_activity_space(stays):
    """One row per user: r_g, convex-hull area and SDE of their stay points (all periods).

    Distances in km, areas in km^2.
    """
    rows = []
    for uid, s in stays.groupby("user_id"):
        e = std_ellipse(s.x, s.y)
        rows.append(dict(
            user_id=uid, n_stays=len(s),
            rg_km=radius_of_gyration(s.x, s.y) / 1000,
            hull_km2=convex_hull_area(s.x, s.y) / 1e6,
            sde_cx=e["cx"], sde_cy=e["cy"], sde_a_km=e["a"] / 1000, sde_b_km=e["b"] / 1000,
            sde_angle_deg=e["angle_deg"], sde_km2=e["area"] / 1e6))
    return pd.DataFrame(rows)


def daily_metrics(points, home_xy=None):
    """Per user-day measures from the raw GPS points (vectorized).

    Comparing weekdays and weekends needs *per-day* measures: whole-period hulls grow with
    the number of observations, and there are 2.5x more weekdays than weekend days.

    Parameters
    ----------
    points : DataFrame with user_id, date_local, x, y.
    home_xy : optional DataFrame indexed by user_id with columns home_x, home_y. If given,
        adds max_from_home_km = the furthest the person went from home that day.

    Returns one row per (user_id, date_local): n_points, rg_km, (max_from_home_km),
    weekend (bool).
    """
    g = points.groupby(["user_id", "date_local"])
    mx, my = g.x.transform("mean"), g.y.transform("mean")
    sq = (points.x - mx) ** 2 + (points.y - my) ** 2
    out = pd.DataFrame({"n_points": g.size(),
                        "rg_km": np.sqrt(sq.groupby([points.user_id, points.date_local]).mean()) / 1000})
    if home_xy is not None:
        h = home_xy.reindex(points.user_id.to_numpy())
        d = np.hypot(points.x.to_numpy() - h.home_x.to_numpy(),
                     points.y.to_numpy() - h.home_y.to_numpy())
        out["max_from_home_km"] = (pd.Series(d, index=points.index)
                                   .groupby([points.user_id, points.date_local]).max() / 1000)
    out = out.reset_index()
    out["weekend"] = out.date_local.dt.dayofweek >= 5
    return out
