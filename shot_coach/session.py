#!/usr/bin/env python3
"""Session aggregation + CSV/JSON output.

The numeric core hands us a `list[ShotMetrics]`; this module turns that into
the two artifacts a coach actually wants:

  * a flat **CSV** (one row per shot, schema = `types.CSV_COLUMNS`), and
  * a **JSON** bundle = rim model + a rich session `summary` + every shot row.

`aggregate()` builds that summary: make rate (overall and by zone), the miss-type
breakdown, per-metric distributions and consistency (spread) numbers, a
point-biserial correlation between *missing* and each mechanic, and a
make-vs-miss split of the key metrics. Everything it returns is plain
JSON-serializable Python (no numpy scalars) so it can be dumped directly.

All statistics are computed from `ShotMetrics.to_row()` so the numbers in the
summary match the numbers in the CSV exactly; rows already coerce NaN/inf to
None, and we additionally skip None when reducing, so missing data never
poisons a mean. An empty shot list yields zeros / empty dicts, never an error.

Conventions inherited from the package: image pixels, +x right, +y DOWN.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from typing import List, Optional

import numpy as np

from . import config as C, types as T, geom  # noqa: F401  (kept for house consistency)

try:  # SciPy is installed; the point-biserial path uses it when it can.
    from scipy import stats as _scipy_stats
except Exception:  # pragma: no cover - degrade to the numpy formula
    _scipy_stats = None


# Metrics summarized in the distribution / consistency / correlation sections.
# Keys are the flat row keys produced by ShotMetrics.to_row().
_DISTRIBUTION_KEYS = [
    "release_angle_deg",
    "time_to_release_s",
    "release_height_ratio",
    "entry_angle_deg",
    "lateral_lean_deg",
    "elbow_flare_deg",
]

# Features correlated against MISS (1 = miss, 0 = make).
_CORRELATION_KEYS = [
    "release_angle_deg",
    "lateral_lean_deg",
    "elbow_flare_deg",
    "time_to_release_s",
    "release_height_ratio",
]

# Key metrics reported in the makes-vs-misses split.
_SPLIT_KEYS = [
    "release_angle_deg",
    "time_to_release_s",
    "release_height_ratio",
    "entry_angle_deg",
    "lateral_lean_deg",
    "elbow_flare_deg",
    "cross_offset_rim",
    "release_speed_ft_s",
]


# ---------------------------------------------------------------------------
# Small numeric helpers (all None/NaN-safe)
# ---------------------------------------------------------------------------
def _is_num(v) -> bool:
    """True for a real, finite number (not None, not bool, not NaN/inf)."""
    if v is None or isinstance(v, bool):
        return False
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def _clean(values) -> List[float]:
    """Drop None / NaN / inf and return python floats."""
    return [float(v) for v in values if _is_num(v)]


def _describe(values) -> dict:
    """{mean, std, min, max, n} over the finite values (population std)."""
    xs = _clean(values)
    n = len(xs)
    if n == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    arr = np.asarray(xs, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),          # population std (ddof=0)
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": n,
    }


def _std_or_none(values) -> Optional[float]:
    xs = _clean(values)
    if not xs:
        return None
    return float(np.std(np.asarray(xs, dtype=np.float64)))


def _mean_or_none(values) -> Optional[float]:
    xs = _clean(values)
    if not xs:
        return None
    return float(np.mean(np.asarray(xs, dtype=np.float64)))


def _point_biserial(binary, feature) -> dict:
    """Correlation between a 0/1 group label and a continuous feature.

    `binary` and `feature` are paired sequences; pairs where the feature is
    missing are dropped first. Guards against n < 3 and zero variance in either
    series (returns r = 0.0 with the usable n). Uses scipy.stats.pointbiserialr
    when available, otherwise the equivalent Pearson correlation.
    """
    xs, ys = [], []
    for b, f in zip(binary, feature):
        if _is_num(f) and b is not None:
            xs.append(float(b))
            ys.append(float(f))
    n = len(xs)
    if n < 3:
        return {"r": 0.0, "n": n}
    bx = np.asarray(xs, dtype=np.float64)
    fy = np.asarray(ys, dtype=np.float64)
    if bx.std() < 1e-12 or fy.std() < 1e-12:   # constant array -> undefined r
        return {"r": 0.0, "n": n}
    if _scipy_stats is not None:
        try:
            r = float(_scipy_stats.pointbiserialr(bx, fy).correlation)
        except Exception:
            r = float(np.corrcoef(bx, fy)[0, 1])
    else:
        r = float(np.corrcoef(bx, fy)[0, 1])
    if not math.isfinite(r):
        return {"r": 0.0, "n": n}
    return {"r": r, "n": n}


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def aggregate(shots: "list[T.ShotMetrics]") -> dict:
    """Summarize a session into a JSON-serializable dict.

    Works off `ShotMetrics.to_row()` so the summary agrees with the CSV. Safe on
    an empty list (returns zeros and empty sub-dicts).
    """
    rows = [s.to_row() for s in shots]
    n_shots = len(rows)

    # ---- overall make rate ------------------------------------------------
    makes = [bool(r.get("make")) for r in rows]
    n_makes = int(sum(1 for m in makes if m))
    make_pct = (100.0 * n_makes / n_shots) if n_shots else 0.0
    # MISS label for correlations: 1 = miss, 0 = make.
    miss_flag = [0 if m else 1 for m in makes]

    # ---- by zone ----------------------------------------------------------
    by_zone: dict = {}
    for r, m in zip(rows, makes):
        z = r.get("zone") or "unknown"
        cell = by_zone.setdefault(z, {"n": 0, "makes": 0, "make_pct": 0.0})
        cell["n"] += 1
        if m:
            cell["makes"] += 1
    for cell in by_zone.values():
        cell["make_pct"] = 100.0 * cell["makes"] / cell["n"] if cell["n"] else 0.0

    # ---- by miss type -----------------------------------------------------
    by_miss_type: dict = {}
    for r in rows:
        mt = r.get("miss_type") or "unknown"
        by_miss_type[mt] = by_miss_type.get(mt, 0) + 1

    # ---- distributions ----------------------------------------------------
    distributions = {
        key: _describe([r.get(key) for r in rows]) for key in _DISTRIBUTION_KEYS
    }

    # ---- consistency (spread of the most coachable metrics) ---------------
    # Release-point scatter: std of the 2D release point, reduced to a single px
    # number = sqrt(var_x + var_y). Pull the (cx, cy) straight off the metrics.
    rel_cx = _clean([s.release.release_cx for s in shots])
    rel_cy = _clean([s.release.release_cy for s in shots])
    if len(rel_cx) >= 2 and len(rel_cy) >= 2:
        release_point_std_px = float(
            math.sqrt(np.var(rel_cx) + np.var(rel_cy))
        )
    else:
        release_point_std_px = None
    consistency = {
        "release_angle_std": _std_or_none([r.get("release_angle_deg") for r in rows]),
        "time_to_release_std": _std_or_none([r.get("time_to_release_s") for r in rows]),
        "release_point_std_px": release_point_std_px,
        "release_height_ratio_std": _std_or_none(
            [r.get("release_height_ratio") for r in rows]
        ),
    }

    # ---- correlations: miss vs each mechanic ------------------------------
    correlations = {
        key: _point_biserial(miss_flag, [r.get(key) for r in rows])
        for key in _CORRELATION_KEYS
    }

    # ---- makes vs misses split -------------------------------------------
    make_rows = [r for r, m in zip(rows, makes) if m]
    miss_rows = [r for r, m in zip(rows, makes) if not m]
    makes_vs_misses = {
        key: {
            "make": _mean_or_none([r.get(key) for r in make_rows]),
            "miss": _mean_or_none([r.get(key) for r in miss_rows]),
        }
        for key in _SPLIT_KEYS
    }

    return {
        "n_shots": n_shots,
        "n_makes": n_makes,
        "make_pct": make_pct,
        "by_zone": by_zone,
        "by_miss_type": by_miss_type,
        "distributions": distributions,
        "consistency": consistency,
        "correlations": correlations,
        "makes_vs_misses": makes_vs_misses,
    }


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------
def write_csv(path: str, shots: "list[T.ShotMetrics]") -> None:
    """Write one row per shot using the frozen `types.CSV_COLUMNS` schema."""
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=T.CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for shot in shots:
            writer.writerow(shot.to_row())


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------
def _jsonable(obj):
    """Recursively coerce numpy scalars/arrays + NaN/inf into plain JSON types.

    numpy ints/floats -> python int/float, numpy arrays/tuples -> lists,
    non-finite floats -> None. Leaves str/bool/None untouched.
    """
    # numpy scalar (np.float64, np.int64, np.bool_, ...)
    if isinstance(obj, np.generic):
        obj = obj.item()

    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    return obj


def _rim_to_dict(rim: "T.RimModel|None"):
    """RimModel -> plain dict (backboard tuple -> list), or None."""
    if rim is None:
        return None
    return _jsonable(dataclasses.asdict(rim))


def write_json(path: str, shots: "list[T.ShotMetrics]", summary: dict,
               rim: "T.RimModel|None") -> None:
    """Dump {rim, summary, shots} to `path` with indent=2.

    All numpy scalars are cast to native python and NaN/inf become null so the
    file is valid JSON and round-trips cleanly.
    """
    payload = {
        "rim": _rim_to_dict(rim),
        "summary": _jsonable(summary),
        "shots": [_jsonable(shot.to_row()) for shot in shots],
    }
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
