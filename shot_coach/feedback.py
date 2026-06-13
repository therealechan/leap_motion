#!/usr/bin/env python3
"""Coaching feedback — a data-driven rules engine plus an optional LLM pass.

The rules engine (`rules_feedback`) is the default and needs no network: it reads
the per-shot `ShotMetrics` rows and the session `summary` dict produced upstream,
ranks the strongest mechanical problems, and emits concrete issues (each citing
real numbers), a matching drill per issue, and a short coach's note.

`llm_feedback` is an optional layer over the Anthropic API. It is best-effort:
no `anthropic` package, no API key, or any error -> it returns None and the
caller falls back to the rules engine. `generate_feedback` ties the two together.

Return shape for all three (so the CLI / report layer can treat them uniformly):
    {
      "issues":  [{"title","detail","metric","severity"}],
      "drills":  [{"name","detail"}],
      "summary_text": str,
      "source":  "rules" | "llm",
    }

Coordinate / sign conventions follow the rest of the package (see config.py):
image pixels, +x right, +y DOWN; for body angles a + lateral lean leans toward
the shooting side. Geometry thresholds here are scale-invariant (degrees, ratios,
make-rate splits) so they hold regardless of camera distance.
"""

from __future__ import annotations

import json
import math
import os
from typing import List, Optional

from . import config as C, types as T


# ===========================================================================
# Thresholds (scale-invariant). Tuned against the synthetic oracle's planted
# mechanics; all are degrees / ratios / counts, never raw pixels.
# ===========================================================================
MIN_SHOTS = 3                 # below this we don't have signal worth coaching
LEAN_DEG = 4.0                # |mean lateral lean| on misses that's worth flagging
FLAT_ANGLE_DEG = 45.0         # mean release angle below this == flat arc
LOW_ENTRY_DEG = 40.0          # entry angle below this is too flat into the rim
IDEAL_ENTRY_LO, IDEAL_ENTRY_HI = 43.0, 50.0
ELBOW_FLARE_DEG = 8.0         # mean shooting-elbow flare worth flagging
LOW_RELEASE_RATIO = 1.0       # release height / standing height below this is low
ANGLE_STD_DEG = 6.0           # release-angle spread (inconsistent arc)
TTR_STD_S = 0.20             # time-to-release spread (inconsistent tempo)
GUIDE_SEP_STD = 0.10         # guide-hand separation spread / shoulder width
DIRECTIONAL_BIAS = 0.65       # fraction of misses to one side that flags a bias


# ===========================================================================
# Small numeric helpers (operate on already-parsed metric values, NaN-safe)
# ===========================================================================
def _finite(xs) -> List[float]:
    """Keep only real, finite floats from an iterable of maybe-None/NaN values."""
    out: List[float] = []
    for x in xs:
        if x is None:
            continue
        try:
            v = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            out.append(v)
    return out


def _mean(xs) -> Optional[float]:
    vals = _finite(xs)
    return sum(vals) / len(vals) if vals else None


def _std(xs) -> Optional[float]:
    vals = _finite(xs)
    if len(vals) < 2:
        return None
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def _pct(part: int, whole: int) -> float:
    return 100.0 * part / whole if whole else 0.0


def _round(v: Optional[float], n: int = 1) -> Optional[float]:
    if v is None or not math.isfinite(v):
        return None
    return round(v, n)


def _empty(message: str, source: str = "rules") -> dict:
    """A well-formed 'nothing to say' result."""
    return {"issues": [], "drills": [], "summary_text": message, "source": source}


# ===========================================================================
# Rules engine
# ===========================================================================
def rules_feedback(shots: "list[T.ShotMetrics]", summary: dict) -> dict:
    """Detect the 1-3 highest-priority mechanical issues and matching drills.

    Every issue cites concrete numbers pulled from the shot rows + summary. Issues
    are scored by signal strength (magnitude past threshold, make/miss separation,
    and any reported correlation with misses) and the strongest are kept.
    """
    shots = list(shots or [])
    summary = summary or {}
    n = len(shots)
    if n < MIN_SHOTS:
        return _empty(
            f"Only {n} shot{'s' if n != 1 else ''} captured -- not enough data "
            "for reliable feedback. Record at least a handful of attempts so the "
            "coach can spot patterns."
        )

    # ---- split makes / misses and pull flat metric columns -----------------
    rows = [s.to_row() for s in shots]
    makes = [r for r in rows if r.get("make")]
    misses = [r for r in rows if not r.get("make")]
    n_make, n_miss = len(makes), len(misses)
    make_pct = _pct(n_make, n)
    handed = (shots[0].handedness or "R").upper()  # shooting side for left/right wording

    def col(subset, key):
        return [r.get(key) for r in subset]

    # Summary sub-dicts are optional; default to {} so missing upstream data is fine.
    consistency = summary.get("consistency") or {}
    correlations = summary.get("correlations") or {}
    mvm = summary.get("makes_vs_misses") or {}

    def corr(key) -> float:
        """Signed correlation of a metric with MISSING (0 if absent).

        `summary.correlations[key]` is a {"r","n"} dict (see session.aggregate),
        but tolerate a bare scalar too."""
        raw = correlations.get(key)
        if isinstance(raw, dict):
            raw = raw.get("r")
        try:
            v = float(raw)
            return v if math.isfinite(v) else 0.0
        except (TypeError, ValueError):
            return 0.0

    candidates: List[dict] = []  # each: {score, issue, drill}

    # ---- 1. Systematic lean (strongest mechanical fault to flag) -----------
    lean_pool = misses if n_miss else rows
    lean_mean = _mean(col(lean_pool, "lateral_lean_deg"))
    if lean_mean is not None and abs(lean_mean) >= LEAN_DEG:
        # + lean = toward the shooting side; map to the floor direction.
        side = ("right" if lean_mean > 0 else "left") if handed == "R" \
            else ("left" if lean_mean > 0 else "right")
        leans = _finite(col(lean_pool, "lateral_lean_deg"))
        same_dir = sum(1 for v in leans if (v > 0) == (lean_mean > 0))
        share = _pct(same_dir, len(leans)) if leans else 0.0
        pool_word = "misses" if n_miss else "shots"
        score = abs(lean_mean) + 0.05 * share + 3.0 * abs(corr("lateral_lean_deg"))
        candidates.append({
            "score": score,
            "issue": {
                "title": f"Leaning {side} at release",
                "detail": (
                    f"Average lateral lean of {_round(lean_mean)} deg on {pool_word} "
                    f"({_round(share, 0)}% leaned {side}). A tilted base pushes the "
                    f"shot off line toward {side}."
                ),
                "metric": "lateral_lean_deg",
                "severity": _severity(abs(lean_mean), LEAN_DEG, 8.0),
            },
            "drill": {
                "name": "Straight up-and-down wall shooting",
                "detail": (
                    "Stand a step from a wall, feet square, and shoot form shots "
                    "rising straight up so your shoulders stay level -- add a 1-2 "
                    "step into a balanced, vertical finish."
                ),
            },
        })

    # ---- 2. Flat release arc ----------------------------------------------
    rel_mean = _mean(col(rows, "release_angle_deg"))
    if rel_mean is not None and rel_mean < FLAT_ANGLE_DEG:
        miss_mean = _mean(col(misses, "release_angle_deg"))
        make_mean = _mean(col(makes, "release_angle_deg"))
        split = ""
        if make_mean is not None and miss_mean is not None:
            split = (f" Makes averaged {_round(make_mean)} deg vs "
                     f"{_round(miss_mean)} deg on misses;")
        score = (FLAT_ANGLE_DEG - rel_mean) + 3.0 * abs(corr("release_angle_deg"))
        candidates.append({
            "score": score,
            "issue": {
                "title": "Flat shooting arc",
                "detail": (
                    f"Release angle averages {_round(rel_mean)} deg (a soft jumper "
                    f"is ~48-52 deg).{split} make rate is {_round(make_pct, 0)}%. "
                    "A flatter arc gives the ball a smaller window over the rim."
                ),
                "metric": "release_angle_deg",
                "severity": _severity(FLAT_ANGLE_DEG - rel_mean, 0.0, 8.0),
            },
            "drill": {
                "name": "Form shooting over a chair (arc up)",
                "detail": (
                    "From 5 ft, shoot over a chair or a coach's raised arm placed "
                    "a few feet in front so you must lift the arc; aim to drop the "
                    "ball through the front of the rim, not drive it flat."
                ),
            },
        })

    # ---- 3. Low / flat entry angle into the rim ---------------------------
    entry_mean = _mean(col(rows, "entry_angle_deg"))
    if entry_mean is not None and entry_mean < LOW_ENTRY_DEG:
        score = (IDEAL_ENTRY_LO - entry_mean) + 3.0 * abs(corr("entry_angle_deg"))
        candidates.append({
            "score": score,
            "issue": {
                "title": "Shallow entry angle",
                "detail": (
                    f"The ball enters the rim at about {_round(entry_mean)} deg; the "
                    f"ideal is ~{int(IDEAL_ENTRY_LO)}-{int(IDEAL_ENTRY_HI)} deg, which "
                    "opens up the rim. Shots are arriving too flat to use the whole hoop."
                ),
                "metric": "entry_angle_deg",
                "severity": _severity(IDEAL_ENTRY_LO - entry_mean, 0.0, 8.0),
            },
            "drill": {
                "name": "High-arc target shooting",
                "detail": (
                    "Picture a point ~3-4 ft above the front rim and shoot through "
                    "it; close-range one-hand form reps groove a steeper, softer "
                    "landing angle."
                ),
            },
        })

    # ---- 4. Elbow flare ----------------------------------------------------
    flare_mean = _mean(col(rows, "elbow_flare_deg"))
    if flare_mean is not None and flare_mean >= ELBOW_FLARE_DEG:
        score = (flare_mean - ELBOW_FLARE_DEG) + 0.5 * ELBOW_FLARE_DEG \
            + 3.0 * abs(corr("elbow_flare_deg"))
        candidates.append({
            "score": score,
            "issue": {
                "title": "Shooting elbow flares out",
                "detail": (
                    f"The shooting elbow sits about {_round(flare_mean)} deg off the "
                    "vertical shoulder-wrist line. Flare swings the ball across the "
                    "body and leaks shots sideways."
                ),
                "metric": "elbow_flare_deg",
                "severity": _severity(flare_mean - ELBOW_FLARE_DEG, 0.0, 8.0),
            },
            "drill": {
                "name": "Elbow-under-ball wall taps",
                "detail": (
                    "Face a wall a foot away, ball in shooting hand, and tap the "
                    "ball up the wall keeping the elbow tucked under it so the "
                    "forearm stays vertical -- 3 sets of 10."
                ),
            },
        })

    # ---- 5. Inconsistency (arc and/or tempo) ------------------------------
    angle_std = _first_num(consistency.get("release_angle_std"),
                           _std(col(rows, "release_angle_deg")))
    ttr_std = _first_num(consistency.get("time_to_release_std"),
                         _std(col(rows, "time_to_release_s")))
    incon_bits = []
    incon_score = 0.0
    if angle_std is not None and angle_std >= ANGLE_STD_DEG:
        incon_bits.append(f"release angle varies +/-{_round(angle_std)} deg")
        incon_score += (angle_std - ANGLE_STD_DEG) + 0.5 * ANGLE_STD_DEG
    if ttr_std is not None and ttr_std >= TTR_STD_S:
        incon_bits.append(f"time-to-release varies +/-{_round(ttr_std, 2)} s")
        incon_score += 10.0 * (ttr_std - TTR_STD_S) + 1.0
    if incon_bits:
        candidates.append({
            "score": incon_score,
            "issue": {
                "title": "Inconsistent release",
                "detail": (
                    "Your mechanics drift shot to shot -- "
                    + " and ".join(incon_bits)
                    + ". A repeatable motion is what turns good reps into makes."
                ),
                "metric": "release_angle_deg" if angle_std and
                          angle_std >= ANGLE_STD_DEG else "time_to_release_s",
                "severity": "medium",
            },
            "drill": {
                "name": "1-2-3 rhythm form shooting",
                "detail": (
                    "Count a fixed cadence -- catch (1), dip (2), release (3) -- on "
                    "every rep at close range so the gather and release time match "
                    "from shot to shot."
                ),
            },
        })

    # ---- 6. Low release height --------------------------------------------
    relh_mean = _mean(col(rows, "release_height_ratio"))
    if relh_mean is not None and relh_mean < LOW_RELEASE_RATIO:
        score = (LOW_RELEASE_RATIO - relh_mean) * 6.0
        candidates.append({
            "score": score,
            "issue": {
                "title": "Low release point",
                "detail": (
                    f"You release at about {_round(relh_mean, 2)}x your standing "
                    "height (a high release sits above your head). A low release is "
                    "easier to contest and tends to push the arc flat."
                ),
                "metric": "release_height_ratio",
                "severity": _severity(LOW_RELEASE_RATIO - relh_mean, 0.0, 0.25),
            },
            "drill": {
                "name": "High-set form shooting",
                "detail": (
                    "Reps holding the set point above the forehead and finishing "
                    "fully extended, up on the toes, so the ball leaves at the top "
                    "of your reach."
                ),
            },
        })

    # ---- 7. Guide-hand interference / directional miss bias ---------------
    guide_std = _std(col(rows, "guide_hand_sep"))
    left_miss = sum(1 for r in misses if r.get("miss_type") == "left")
    right_miss = sum(1 for r in misses if r.get("miss_type") == "right")
    side_miss = left_miss + right_miss
    bias_share = max(left_miss, right_miss) / side_miss if side_miss else 0.0
    guide_flag = guide_std is not None and guide_std >= GUIDE_SEP_STD
    bias_flag = side_miss >= 2 and bias_share >= DIRECTIONAL_BIAS
    if guide_flag or bias_flag:
        bias_side = "left" if left_miss >= right_miss else "right"
        bits = []
        score = 0.0
        if guide_flag:
            bits.append(f"guide-hand separation varies +/-{_round(guide_std, 2)} "
                        "(shoulder-widths)")
            score += 8.0 * (guide_std - GUIDE_SEP_STD) + 1.0
        if bias_flag:
            bits.append(f"{int(round(bias_share * 100))}% of your left/right misses "
                        f"go {bias_side}")
            score += 5.0 * bias_share
        candidates.append({
            "score": score,
            "issue": {
                "title": "Guide hand affecting the shot",
                "detail": (
                    "Off-hand interference is steering the ball -- "
                    + "; ".join(bits)
                    + ". A thumbing guide hand pushes shots sideways."
                ),
                "metric": "guide_hand_sep",
                "severity": "medium",
            },
            "drill": {
                "name": "One-hand release reps",
                "detail": (
                    "Shoot close-range form shots with the guide hand behind your "
                    "back, then add it back as a passive 'passenger' that comes off "
                    "the ball cleanly at release."
                ),
            },
        })

    # ---- rank and assemble -------------------------------------------------
    candidates.sort(key=lambda c: c["score"], reverse=True)
    top = candidates[:3]

    if not top:
        return _empty(
            f"Across {n} shots ({_round(make_pct, 0)}% makes) the mechanics look "
            "clean -- no systematic lean, arc, elbow, or consistency problem stood "
            "out. Keep grooving the same repeatable motion."
        )

    issues = [c["issue"] for c in top]
    # De-duplicate drills (two issues can map to the same fix) while keeping order.
    drills: List[dict] = []
    seen = set()
    for c in top:
        name = c["drill"]["name"]
        if name not in seen:
            seen.add(name)
            drills.append(c["drill"])
    drills = drills[:3]

    summary_text = _coach_note(n, make_pct, issues, drills)
    return {"issues": issues, "drills": drills,
            "summary_text": summary_text, "source": "rules"}


def _severity(value: float, lo: float, hi: float) -> str:
    """Map how far a metric is past its threshold onto low/medium/high.

    `value` is the (already non-negative) overshoot; `lo`..`hi` define the band
    that counts as "medium". Below lo -> low, above hi -> high.
    """
    if value <= lo:
        return "low"
    if value >= hi:
        return "high"
    return "medium"


def _first_num(*vals) -> Optional[float]:
    """First finite numeric value among the arguments (None if none)."""
    for v in vals:
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            return f
    return None


def _coach_note(n: int, make_pct: float, issues: List[dict],
                drills: List[dict]) -> str:
    """A concise 2-4 sentence note tying the suggestions back to the data."""
    titles = [i["title"].lower() for i in issues]
    if len(titles) == 1:
        problem = titles[0]
    elif len(titles) == 2:
        problem = f"{titles[0]} and {titles[1]}"
    else:
        problem = ", ".join(titles[:-1]) + f", and {titles[-1]}"

    lead = (f"Over {n} shots you made {_round(make_pct, 0)}%. The biggest things "
            f"holding you back: {problem}.")
    if drills:
        names = ", ".join(f'"{d["name"]}"' for d in drills)
        fix = (f" Spend your next session on {names} -- groove the fix at close "
               "range before stepping back out.")
    else:
        fix = ""
    return lead + fix


# ===========================================================================
# Optional LLM layer (Anthropic)
# ===========================================================================
def llm_feedback(shots: "list[T.ShotMetrics]", summary: dict,
                 model: str = C.DEFAULT_LLM_MODEL) -> "dict|None":
    """Best-effort coaching pass via the Anthropic API.

    Returns None (never raises) when `anthropic` is not installed, no
    ANTHROPIC_API_KEY is set, or anything goes wrong. On success it returns the
    standard feedback shape with source="llm"; the rules engine's issues/drills
    are carried as a backup if the model only returns prose.
    """
    try:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return None
        try:
            import anthropic  # lazy: heavy + optional dependency
        except ImportError:
            return None

        shots = list(shots or [])
        # Always compute the rules result -- it both seeds the prompt and serves
        # as the structured backup if the model replies with prose.
        backup = rules_feedback(shots, summary)

        rows = [s.to_row() for s in shots]
        # A handful of representative rows keeps the prompt compact: a few makes,
        # a few misses, plus the extremes by lean/arc so the model sees the spread.
        sample = _sample_rows(rows, k=8)
        payload = {
            "shot_count": len(rows),
            "make_count": sum(1 for r in rows if r.get("make")),
            "summary": _jsonable(summary),
            "sample_shots": sample,
            "rules_issues": backup.get("issues", []),
        }

        system = (
            "You are a concise, data-driven basketball shooting coach. Diagnose "
            "shooting mechanics from per-shot metrics and a session summary. Cite "
            "the actual numbers. Prefer 1-3 highest-impact issues, each with one "
            "concrete, named drill. Be specific and practical; no fluff."
        )
        ask = (
            "Here is one practice session's shot data (pixels, +y is DOWN; angles in "
            "degrees; lean + = toward shooting side; ratios normalized by body/shoulder "
            "size).\n\n"
            + json.dumps(payload, default=str)
            + "\n\nReturn ONLY a JSON object with this exact shape:\n"
            '{"issues":[{"title":str,"detail":str,"metric":str,'
            '"severity":"low"|"medium"|"high"}],'
            '"drills":[{"name":str,"detail":str}],"summary_text":str}\n'
            "Every issue detail must cite a concrete number from the data."
        )

        client = anthropic.Anthropic()
        response = client.messages.create(
            model=model,
            max_tokens=1500,
            system=system,
            messages=[{"role": "user", "content": ask}],
        )
        text = "".join(b.text for b in response.content
                       if getattr(b, "type", None) == "text").strip()
        if not text:
            return None

        return _parse_llm_text(text, backup)
    except Exception:
        # Any failure (network, auth, parse, SDK change) -> graceful fall-through.
        return None


def _parse_llm_text(text: str, backup: dict) -> dict:
    """Coerce the model's reply into the standard shape, with rules as backup."""
    obj = _extract_json(text)
    if isinstance(obj, dict) and (obj.get("issues") or obj.get("summary_text")):
        issues = _clean_issues(obj.get("issues"))
        drills = _clean_drills(obj.get("drills"))
        summary_text = obj.get("summary_text")
        if not isinstance(summary_text, str) or not summary_text.strip():
            summary_text = backup.get("summary_text", "")
        # If the model gave prose but no structured items, keep the rules backup.
        if not issues:
            issues = backup.get("issues", [])
        if not drills:
            drills = backup.get("drills", [])
        return {"issues": issues, "drills": drills,
                "summary_text": summary_text, "source": "llm"}

    # Not JSON -> treat the whole reply as the coach's note; keep rules structure.
    return {
        "issues": backup.get("issues", []),
        "drills": backup.get("drills", []),
        "summary_text": text,
        "source": "llm",
    }


def _extract_json(text: str):
    """Parse a JSON object from `text`, tolerating ```json fences / surrounding prose."""
    s = text.strip()
    if s.startswith("```"):
        # Strip a fenced block: ```json ... ``` or ``` ... ```
        s = s.split("```", 2)
        s = s[1] if len(s) >= 2 else text
        if s.lstrip().lower().startswith("json"):
            s = s.lstrip()[4:]
    s = s.strip()
    try:
        return json.loads(s)
    except (ValueError, TypeError):
        pass
    # Fall back to the outermost {...} span.
    lo, hi = s.find("{"), s.rfind("}")
    if 0 <= lo < hi:
        try:
            return json.loads(s[lo:hi + 1])
        except (ValueError, TypeError):
            return None
    return None


def _clean_issues(items) -> List[dict]:
    out: List[dict] = []
    if not isinstance(items, list):
        return out
    for it in items:
        if not isinstance(it, dict):
            continue
        sev = str(it.get("severity", "medium")).lower()
        if sev not in ("low", "medium", "high"):
            sev = "medium"
        out.append({
            "title": str(it.get("title", "")).strip(),
            "detail": str(it.get("detail", "")).strip(),
            "metric": str(it.get("metric", "")).strip(),
            "severity": sev,
        })
    return [i for i in out if i["title"] or i["detail"]][:3]


def _clean_drills(items) -> List[dict]:
    out: List[dict] = []
    if not isinstance(items, list):
        return out
    for it in items:
        if not isinstance(it, dict):
            continue
        out.append({
            "name": str(it.get("name", "")).strip(),
            "detail": str(it.get("detail", "")).strip(),
        })
    return [d for d in out if d["name"] or d["detail"]][:3]


def _sample_rows(rows: List[dict], k: int = 8) -> List[dict]:
    """Pick up to k representative rows: makes, misses, and lean/arc extremes."""
    if len(rows) <= k:
        return rows
    makes = [r for r in rows if r.get("make")]
    misses = [r for r in rows if not r.get("make")]

    def by(key, reverse):
        return sorted((r for r in rows if r.get(key) is not None),
                      key=lambda r: r.get(key), reverse=reverse)

    picks: List[dict] = []
    seen = set()

    def add(r):
        if r is None:
            return
        key = r.get("shot_id")
        if key in seen:
            return
        seen.add(key)
        picks.append(r)

    # A couple of makes and misses, then the extremes that drive the diagnosis.
    for r in makes[:2]:
        add(r)
    for r in misses[:2]:
        add(r)
    flat = by("release_angle_deg", reverse=False)
    leaners = by("lateral_lean_deg", reverse=True) + by("lateral_lean_deg", reverse=False)
    for r in flat[:1] + leaners[:2]:
        add(r)
    # Top up in order until we hit k.
    for r in rows:
        if len(picks) >= k:
            break
        add(r)
    return picks[:k]


def _jsonable(obj):
    """Make `summary` JSON-serializable (drop NaN/inf, coerce odd numerics)."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int,)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if obj is None or isinstance(obj, str):
        return obj
    # numpy scalars / anything else -> best-effort float, else str.
    try:
        f = float(obj)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return str(obj)


# ===========================================================================
# Combined entry point
# ===========================================================================
def generate_feedback(shots, summary, rim=None, use_llm: bool = False) -> dict:
    """Produce coaching feedback, optionally trying the LLM first.

    `rim` is accepted for signature compatibility with the rest of the pipeline
    (it isn't needed for feedback) and is ignored. When `use_llm` is True we try
    `llm_feedback` and return it if it succeeds; otherwise we always fall back to
    the deterministic `rules_feedback`.
    """
    if use_llm:
        llm = llm_feedback(shots, summary)
        if llm is not None:
            return llm
    return rules_feedback(shots, summary)
