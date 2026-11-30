"""Stay-point detection (Li et al. 2008, the GeoLife team's algorithm).

Idea: walk along a user's trajectory. Starting from an "anchor" point i, look ahead to the
first later point j that is more than `dist_m` away from the anchor. If the user spent at
least `time_min` minutes inside that radius (from point i to point j-1), the points
i..j-1 form one stay point, summarised by their mean position and arrival/leave times.
Then continue from j. Otherwise move the anchor forward by one point.

The loop is not vectorizable, so the core runs in numba (compiled to machine code),
which handles ~19M points in well under a minute.
"""

import numpy as np
import pandas as pd
from numba import njit
from pyproj import Transformer

from src.preprocess import METRIC_CRS


@njit(cache=True)
def _detect(x, y, t, starts, ends, dist_m, time_s, max_gap_s):
    """Core loop. x, y in metres; t in seconds; [starts[u], ends[u]) = rows of user u.

    Returns (first_idx, last_idx) arrays: each stay covers rows first_idx..last_idx.
    """
    max_out = len(x)
    first = np.empty(max_out, dtype=np.int64)
    last = np.empty(max_out, dtype=np.int64)
    d2 = dist_m * dist_m
    k = 0
    for u in range(len(starts)):
        i, end = starts[u], ends[u]
        while i < end:
            j = i + 1
            # advance j until it leaves the radius around anchor i, the logger has a
            # gap longer than max_gap_s, or the user's data ends
            while j < end:
                if t[j] - t[j - 1] > max_gap_s:
                    break
                dx = x[j] - x[i]
                dy = y[j] - y[i]
                if dx * dx + dy * dy > d2:
                    break
                j += 1
            # points i..j-1 are all within dist_m of the anchor
            if t[j - 1] - t[i] >= time_s:
                first[k] = i
                last[k] = j - 1
                k += 1
                i = j
            else:
                i += 1
    return first[:k], last[:k]


def detect_staypoints(df, dist_m=200.0, time_min=20.0, max_gap_h=12.0):
    """Detect stay points for every user.

    Parameters
    ----------
    df : DataFrame
        Clean points sorted by user_id, t_local, with columns user_id, t_local, x, y
        (x/y in metres, UTM 50N), as produced by `src.preprocess.clean`.
    dist_m : float
        Distance threshold in metres (Li et al. 2008 use 200 m).
    time_min : float
        Minimum time in minutes spent inside the radius (Li et al. 2008 use 20 min).
    max_gap_h : float
        A stay may not span a gap between consecutive GPS fixes longer than this many
        hours. Without it, a logger that is silent for months and resumes at the same
        spot creates a "stay" lasting months. 12 h still bridges a typical overnight
        switch-off at home (an addition to Li et al. 2008, which assumes dense data).

    Returns
    -------
    DataFrame with one row per stay: user_id, x, y, lat, lon (mean position),
    arrival, leave (Beijing local time), duration_min, n_points.

    Notes
    -----
    Arrival is the first and leave the last GPS fix inside the radius, so a stay's
    duration includes any logger gaps shorter than `max_gap_h` within it.
    """
    df = df.sort_values(["user_id", "t_local"], kind="stable").reset_index(drop=True)
    user = df["user_id"].to_numpy()
    x = df["x"].to_numpy(np.float64)
    y = df["y"].to_numpy(np.float64)
    t = df["t_local"].to_numpy("datetime64[s]").astype(np.int64)

    # row ranges for each user
    change = np.flatnonzero(np.diff(user)) + 1
    starts = np.concatenate([[0], change]).astype(np.int64)
    ends = np.concatenate([change, [len(user)]]).astype(np.int64)

    first, last = _detect(x, y, t, starts, ends, float(dist_m), float(time_min) * 60.0,
                          float(max_gap_h) * 3600.0)

    # mean x/y over each stay's rows, using cumulative sums (vectorized)
    cx = np.concatenate([[0.0], np.cumsum(x)])
    cy = np.concatenate([[0.0], np.cumsum(y)])
    n = last - first + 1
    sx = (cx[last + 1] - cx[first]) / n
    sy = (cy[last + 1] - cy[first]) / n

    t_local = df["t_local"].to_numpy()
    stays = pd.DataFrame({
        "user_id": user[first],
        "x": sx,
        "y": sy,
        "arrival": t_local[first],
        "leave": t_local[last],
        "n_points": n,
    })
    stays["duration_min"] = (stays["leave"] - stays["arrival"]).dt.total_seconds() / 60

    tf = Transformer.from_crs(METRIC_CRS, "EPSG:4326", always_xy=True)
    stays["lon"], stays["lat"] = tf.transform(stays["x"].to_numpy(), stays["y"].to_numpy())
    return stays[["user_id", "x", "y", "lat", "lon", "arrival", "leave",
                  "duration_min", "n_points"]]
