"""Offline fallback for the what-if view, used when the Spark cluster cannot score.

A logistic regression fitted by dashboard/train_offline_model.py on the training
seasons of the scored chase table. Its coefficients and held-out metrics are in
dashboard/offline_model.json. It is a separate, smaller model than the Spark GBT
(no player form, no momentum), so its numbers differ from the cluster's; the
stored metrics say by how much.

If the model file is missing this module raises. It never substitutes a
hand-written formula.
"""
import json
import math
from functools import lru_cache
from pathlib import Path

MODEL_FILE = Path(__file__).parent / "offline_model.json"
MATCH_TYPES = ("T20", "IT20", "ODI", "ODM")
RRR_CAP = 36.0  # as in ml/train_win_probability.py


def _is_missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def features(score, wickets, balls_remaining, runs_required, required_run_rate,
             current_run_rate, match_type, gender, team_type):
    """Model inputs for one ball, with the fills used by the Spark pipeline's prepare().

    Used for training and for scoring, so the two cannot drift apart.
    """
    wickets_remaining = 10 - wickets
    crr = 0.0 if _is_missing(current_run_rate) else float(current_run_rate)
    rrr = RRR_CAP if _is_missing(required_run_rate) else min(float(required_run_rate), RRR_CAP)
    row = {
        "current_score": float(score),
        "wickets_down": float(wickets),
        "wickets_remaining": float(wickets_remaining),
        "balls_remaining": float(balls_remaining),
        "current_run_rate": crr,
        "runs_required": float(runs_required),
        "required_run_rate": rrr,
        "run_rate_diff": rrr - crr,
        "resources_left": float(balls_remaining * wickets_remaining),
        "runs_per_wicket_needed": (runs_required / wickets_remaining
                                   if wickets_remaining > 0 else float(runs_required)),
        "is_female": 1.0 if gender == "female" else 0.0,
        "is_international": 1.0 if team_type == "international" else 0.0,
    }
    for name in MATCH_TYPES:
        row[f"mt_{name}"] = 1.0 if match_type == name else 0.0
    return row


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"{MODEL_FILE} is missing - run: python dashboard/train_offline_model.py")
    return json.loads(MODEL_FILE.read_text(encoding="utf-8"))


def score_state_offline(score, wickets, balls_remaining, target, match_type="T20",
                        overs_cap=20, gender="male", team_type="international"):
    """Chase win probability for a hypothetical state, clipped to [0.005, 0.995].

    A reached target returns 0.995; otherwise all out or no balls left returns 0.005.
    Raises ValueError for a state that cannot exist.
    """
    if match_type not in MATCH_TYPES:
        raise ValueError(f"match_type must be one of {MATCH_TYPES}, got {match_type!r}")
    if gender not in ("male", "female"):
        raise ValueError(f"gender must be 'male' or 'female', got {gender!r}")
    if team_type not in ("international", "club"):
        raise ValueError(f"team_type must be 'international' or 'club', got {team_type!r}")
    if not 0 <= wickets <= 10:
        raise ValueError("wickets must be between 0 and 10")
    if not 0 <= balls_remaining <= overs_cap * 6:
        raise ValueError(f"balls_remaining must be between 0 and {overs_cap * 6}")
    if score < 0 or target < 1:
        raise ValueError("score cannot be negative and target must be at least 1")

    if score >= target:
        return 0.995
    if wickets >= 10 or balls_remaining == 0:
        return 0.005

    balls_bowled = overs_cap * 6 - balls_remaining
    runs_required = target - score
    row = features(
        score, wickets, balls_remaining, runs_required,
        runs_required * 6.0 / balls_remaining,
        score * 6.0 / balls_bowled if balls_bowled > 0 else 0.0,
        match_type, gender, team_type)

    model = load_model()
    z = model["intercept"] + sum(
        coef * (row[name] - mean) / scale
        for name, mean, scale, coef in zip(
            model["features"], model["mean"], model["scale"], model["coef"]))
    probability = 1.0 / (1.0 + math.exp(-max(min(z, 500.0), -500.0)))
    return min(max(probability, 0.005), 0.995)
