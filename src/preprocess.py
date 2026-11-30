"""Load and clean the course-preprocessed GeoLife CSV.

The course CSV (data/raw/Geolife/geolife.csv) has one row per GPS fix with columns
Latitude, Longitude, Altitude, Timestamp, Transportation Mode, User ID.
Timestamps are in GMT (confirmed by the GeoLife User Guide 1.3, section 4.1); we convert
them to Beijing local time (UTC+8).

Transportation mode: in the original release, 73 users labelled some trips with a mode
(walk, bus, car, ...) in separate labels.txt files (User Guide section 2.1). In the course
CSV the mode text is only "unknown" or empty, so the actual modes are not available. Empty
values occur only for users who appear to be among the labelling users, but flagged and
unflagged points move at the same speeds, so the flag does NOT reliably mark travel. We keep
it as `mode_blank` for reference only. Altitude -777 means "invalid" (Guide 4.1).
"""

import numpy as np
import pandas as pd
from pyproj import Transformer

# Beijing study-area bounding box (degrees)
BBOX = dict(lat_min=39.7, lat_max=40.2, lon_min=116.1, lon_max=116.7)
# GeoLife's official collection period; anything outside it is a GPS clock error
VALID_START = pd.Timestamp("2007-04-01")
VALID_END = pd.Timestamp("2012-08-31 23:59:59")
METRIC_CRS = "EPSG:32650"  # UTM zone 50N, units = metres

RAW_COLUMNS = {
    "Latitude": "lat",
    "Longitude": "lon",
    "Altitude": "alt_ft",
    "Timestamp": "t_utc",
    "Transportation Mode": "mode",
    "User ID": "user_id",
}


def load_raw(path, users=None, chunksize=3_000_000):
    """Read the raw CSV in chunks and keep only points inside the Beijing bbox.

    Parameters
    ----------
    path : str or Path
        Path to geolife.csv.
    users : list of int, optional
        If given, keep only these user IDs (quick "sample mode").
    chunksize : int
        Rows read per chunk, which keeps memory use manageable for the 25M-row file.

    Returns
    -------
    DataFrame with columns lat, lon, alt_ft, t_utc (string), user_id, mode_blank.
    """
    dtypes = {"Latitude": "float64", "Longitude": "float64",
              "Altitude": "float32", "Timestamp": "string", "Transportation Mode": "string",
              "User ID": "int16"}
    parts = []
    for ch in pd.read_csv(path, usecols=list(RAW_COLUMNS), dtype=dtypes,
                          chunksize=chunksize):
        ch = ch.rename(columns=RAW_COLUMNS)
        keep = (ch.lat.between(BBOX["lat_min"], BBOX["lat_max"])
                & ch.lon.between(BBOX["lon_min"], BBOX["lon_max"]))
        if users is not None:
            keep &= ch.user_id.isin(users)
        ch = ch[keep].copy()
        ch["mode_blank"] = ch.pop("mode").isna()
        ch["alt_ft"] = ch["alt_ft"].where(ch["alt_ft"] != -777)
        parts.append(ch)
    return pd.concat(parts, ignore_index=True)


def add_local_time(df):
    """Parse GMT timestamps and add Beijing local time (UTC+8, no daylight saving).

    Adds `t_local` (naive datetime in Beijing time) and `date_local`; drops `t_utc`.
    Points outside GeoLife's collection period (e.g. year-2000 clock errors) are removed.
    """
    t_utc = pd.to_datetime(df["t_utc"], format="%Y-%m-%d %H:%M:%S")
    ok = t_utc.between(VALID_START, VALID_END)
    df = df[ok].copy()
    df["t_local"] = t_utc[ok] + pd.Timedelta(hours=8)
    df["date_local"] = df["t_local"].dt.normalize()
    return df.drop(columns="t_utc")


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres between arrays of points (vectorized)."""
    r = 6_371_000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def speed_from_previous(df):
    """Speed (m/s) from each point's previous point of the same user.

    `df` must be sorted by user_id, t_local. The first point of each user gets NaN.
    """
    same_user = df["user_id"].eq(df["user_id"].shift())
    dist = haversine_m(df["lat"].shift(), df["lon"].shift(), df["lat"], df["lon"])
    dt = (df["t_local"] - df["t_local"].shift()).dt.total_seconds()
    speed = dist / dt
    return speed.where(same_user)


def remove_speed_outliers(df, max_speed=50.0, max_passes=3):
    """Drop GPS "jumps": points reached from the previous point faster than `max_speed` m/s.

    50 m/s = 180 km/h, faster than any ground travel in Beijing. One bad fix also makes
    the *next* point look fast (the jump back), so we repeat a few passes: after the spike
    is removed, the following point is compared to a good point and usually passes.
    """
    for _ in range(max_passes):
        speed = speed_from_previous(df)
        bad = speed > max_speed
        if not bad.any():
            break
        df = df[~bad].reset_index(drop=True)
    return df


def add_metric_xy(df):
    """Add x, y coordinates in metres (UTM 50N) for distance-based analysis."""
    tf = Transformer.from_crs("EPSG:4326", METRIC_CRS, always_xy=True)
    df["x"], df["y"] = tf.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
    return df


def clean(df, max_speed=50.0, min_days=20):
    """Full cleaning pipeline after `load_raw`. Returns (clean_df, log).

    Steps: local time -> drop duplicate (user, time) fixes -> sort ->
    remove speed outliers -> keep users with >= `min_days` distinct local days ->
    add metric x/y. `log` records how many rows/users survive each step.
    """
    log = [("inside Beijing bbox", len(df), df.user_id.nunique())]

    df = add_local_time(df)
    log.append(("valid timestamps (2007-04 to 2012-08)", len(df), df.user_id.nunique()))

    df = (df.drop_duplicates(["user_id", "t_local"])
            .sort_values(["user_id", "t_local"])
            .reset_index(drop=True))
    log.append(("duplicates removed", len(df), df.user_id.nunique()))

    df = remove_speed_outliers(df, max_speed=max_speed)
    log.append((f"speed outliers > {max_speed} m/s removed", len(df), df.user_id.nunique()))

    days = df.groupby("user_id")["date_local"].nunique()
    keep_users = days[days >= min_days].index
    df = df[df.user_id.isin(keep_users)].reset_index(drop=True)
    log.append((f"users with >= {min_days} distinct days", len(df), df.user_id.nunique()))

    df = add_metric_xy(df)
    log = pd.DataFrame(log, columns=["step", "points", "users"])
    return df, log
