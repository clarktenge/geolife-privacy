# CLAUDE.md: GEOG 186 Final Project (GeoLife Location Privacy)

## Who / what
- Solo undergraduate final project for **GEOG 186 (Movement Analytics), UCSB**, instructor Somayeh Dodge.
- Student works in **Python** in VS Code, with Jupyter notebooks plus helper modules in `src/`.
- Title: **"How Much Does Anonymous Location Data Reveal? Inferring Daily Routines and
  Re-identification Risk from GPS Trajectories"**
- Framing: **location privacy** for everyday app users. Defense/OPSEC is only a light secondary
  motivation: the 2018 fitness-app heatmap that exposed sensitive facilities is one example. Do NOT use
  military/intelligence jargon ("pattern-of-life", "OPSEC", "targeting") in figures, slides or
  paper text unless the student asks; the student is presenting to a general class audience.

## Research questions
1. How reliably can a person's significant places (home, work) and daily routine be inferred
   from their anonymized GPS trace alone?
2. How large and regular are individuals' activity spaces (weekday vs weekend)?
3. How few spatiotemporal points are needed to uniquely single out one person, and how much
   does spatial/temporal coarsening reduce that risk?

## Deadlines
- **Dec 2**: 4-slide, ~6-minute status presentation (work in progress is OK). Slides:
  1 Topic/study area, 2 Data (include a map), 3 Analysis workflow, 4 Expected outcomes.
  Minimum to have by then: data loaded and cleaned, stay points + DBSCAN running, one map.
- **Dec 12**: final individual paper and the group implementation (code, data links, figures).

## Grading requirements (must satisfy)
- At least one movement dataset processed.
- **At least 3 spatial/movement analyses** beyond filtering/querying/thematic mapping.
- Output: maps and/or graphs of patterns, movement parameters, correlations.
- Meaningful results that answer the questions.
- **Code must run without error, end to end.** Keep notebooks re-runnable top to bottom.
- Paper sections (undergrad, no Background section required):
  Intro (≤500 words: problem, so-what, solution), Case Study & Methodology (~800),
  Results & Discussion (~800, with figures/tables, plus a Google Drive link to all materials),
  Conclusion (≤100 words, incl. future work).

## Data
- **GeoLife GPS Trajectories v1.3** (Microsoft Research Asia): 182 users, Apr 2007 – Aug 2012,
  mostly Beijing. Most points sampled every 1–5 s or every 5–10 m.
- The student uses the **course-preprocessed CSV** from
  https://ucsb.box.com/s/8wwlkd47xm7t2ugtm5p2fim7kiglcef1, saved to `data/raw/`.
- **Schema (confirmed):** `data/raw/Geolife/geolife.csv`, 24,876,978 rows, columns
  Latitude, Longitude, Altitude (ft, -777 = invalid), Timestamp (`YYYY-MM-DD HH:MM:SS`, **GMT**,
  confirmed by the User Guide and the overnight lull), Transportation Mode, User ID (0–181).
  Convert to Beijing local time (**UTC+8**) for all time-of-day logic.
- **Transportation Mode is unusable:** only "unknown" or blank. Blanks occur for 65 users
  (who look like the 73 labelling users in the User Guide), but blank and non-blank points move
  at the same speeds, so blank does not mark travel. Kept as `mode_blank` for reference only.
  Real modes would need the original per-user `labels.txt`.
- User Guide: `data/raw/Geolife/User Guide-1.3.pdf`. MSR licence: non-commercial, **no
  redistribution of the data or derivative works**, so the paper's Google Drive link must
  hold code/figures only and point to the original source for the data.
- Optional: Beijing boundary polygon from GADM (gadm.org) for clipping/basemap.
- `data/` is git-ignored (file size + participant privacy). Never commit data.

## Analysis plan (parameters are starting points; tune and document any changes)
0. **Preprocess**: parse times → UTC+8; drop duplicates; remove speed outliers (e.g. > 50 m/s);
   clip to the Beijing bbox **39.7–40.2°N, 116.1–116.7°E**; keep users with **≥ 20 distinct days**.
   Project to a metric CRS for distances (e.g. **EPSG:32650**, UTM 50N).
1. **Segmentation: stay-point detection** (Li et al. 2008, GeoLife team): distance threshold
   **200 m**, time threshold **20 min**. Output one row per stay with user, centroid, arrival,
   leave and duration.
2. **Cluster analysis: DBSCAN** per user on stay-point centroids (metric coords; start
   eps ≈ 100–200 m, min_samples ≈ 3–5) → significant places.
3. **Classification**: label "home" as the most-visited cluster during **22:00–06:00**, and
   "work" as the most-visited cluster on **weekdays 09:00–17:00**; label the rest "other".
   No ground truth exists, so check **label stability across months** (does home stay the same?).
4. **Activity space**: per user, convex hull area, standard deviational ellipse and
   radius of gyration; compare weekday vs weekend.
5. **Temporal patterns**: visit counts by hour of day and by day of week.
6. **Uniqueness / re-identification** (reproduces de Montjoye et al. 2013, *Scientific Reports*,
   "Unique in the Crowd"): discretize traces to (grid cell, hour) visits on a **500 m × 1 h**
   grid; for each user, randomly draw **p = 1..6** of their visited cells. A user is unique if
   no other user's set contains all p points. Repeat ~100 draws per user per p; plot the
   **fraction of unique users vs p**.
7. **Scale sensitivity**: rerun step 6 with coarser grids (**1 km, 2 km**) and time bins
   (**2 h, 4 h**); plot one uniqueness curve per resolution.

## Figures to produce (save to `figures/`, PNG, ~300 dpi)
- Study-area map of GPS density (for slide 2).
- Stay points + DBSCAN clusters for 2–3 sample users, with home/work marked.
- Activity-space map (hulls/ellipses) and radius-of-gyration histogram.
- Hour-of-day / day-of-week charts.
- Uniqueness curves (fraction unique vs p) at several resolutions; the headline result.
- **Privacy rule for figures:** never show a specific identifiable user's exact home location
  at street level. Zoom out, blur/jitter, or show aggregates.

## Repo layout
```
data/raw/            # GeoLife CSV (git-ignored)
data/processed/      # parquet/CSV outputs (git-ignored)
notebooks/01_load_clean.ipynb
notebooks/02_staypoints_clusters.ipynb
notebooks/03_home_work_activity_space.ipynb
notebooks/04_uniqueness.ipynb
src/                 # staypoints.py, places.py, activity_space.py, uniqueness.py
figures/
requirements.txt
README.md
```

## Conventions
- Stack: pandas, geopandas, movingpandas, scikit-learn, numpy, matplotlib, folium.
  Add new packages to `requirements.txt`.
- Put reusable logic in `src/` as plain functions with docstrings; notebooks import from `src/`
  and stay readable as a narrative (markdown cells explaining each step, since the student
  writes the paper from them).
- Use relative paths from the repo root; save intermediate outputs to `data/processed/` as
  parquet so later notebooks don't recompute everything.
- The dataset is large: vectorize; avoid per-point Python loops where possible; allow a
  sample-of-users mode for quick iteration.
- Set random seeds (e.g. 42) for the uniqueness sampling so results are reproducible.
- Explain code simply: the student is an undergrad comfortable with Python but new to
  movement analytics.

## Current status
- Proposal abstract, data form and analysis-type list are submitted.
- Done: `01_load_clean.ipynb` (17.5M points, 92 users after cleaning; study-area map),
  `02_staypoints_clusters.ipynb` (17,354 stays; DBSCAN eps 150 m / min_samples 3 → 748 places,
  median 5 per user; top place = median 32% of a user's stays). `src/preprocess.py`,
  `src/staypoints.py`, `src/places.py`.
- Method change to document: stay points may not span a GPS gap > 12 h (`max_gap_h`), else
  a logger silent for months produced multi-year "stays".
- Done: `03_home_work_activity_space.ipynb` + `src/activity_space.py`, `src/inference.py`.
  Home found for 73/92 users, work 72/92; home wins a median 75% of months. Weekend daily r_g
  1.6 → 2.4 km (Wilcoxon p = 0.033), max distance from home 5.1 → 8.2 km (p < 0.001).
  Privacy experiments: 1 recorded night finds home within 200 m 57% (2 weeks: 84%); 1 random
  fix per 12 h still 56%; home + work at 500 m makes 83% of 60 users unique. Section 6 is the
  "can anonymous data be anonymous / what outside info is needed" discussion (no linkage done).
- Done: `04_uniqueness.ipynb` + `src/uniqueness.py` (16 resolutions: 0.5/1/2/5 km × 1/2/4/12 h;
  time modes absolute/week/day). Exact-date: p=1 → 84%, p=4 → 98% unique at 500 m × 1 h; still
  94% at 5 km × 12 h. Weekly-routine knowledge: p=4 → 95% at 500 m × 1 h but 21% at 5 km × 12 h.
  Crowd-size check (p=2): 99% with 10 users → 95.5% with 92.
- **Next step:** reproducibility pass (remove raw-coordinate printouts in notebook 01, fresh
  run 01→04, README, trim requirements, commit), then the paper (due Dec 12).

## Key references (student should read and cite)
- Zheng, Y., Xie, X., Ma, W.-Y. (2010). GeoLife: A collaborative social networking service among
  user, location and trajectory. *IEEE Data Engineering Bulletin*. (dataset)
- Li, Q., Zheng, Y., Xie, X., et al. (2008). Mining user similarity based on location history.
  *ACM SIGSPATIAL GIS*. (stay-point detection)
- de Montjoye, Y.-A., Hidalgo, C. A., Verleysen, M., Blondel, V. D. (2013). Unique in the Crowd:
  The privacy bounds of human mobility. *Scientific Reports* 3, 1376.
- Ester, M., et al. (1996). A density-based algorithm for discovering clusters (DBSCAN). *KDD*.
