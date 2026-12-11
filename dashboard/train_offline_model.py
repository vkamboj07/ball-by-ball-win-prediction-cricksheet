#!/usr/bin/env python3
"""Fit the small model behind the what-if view's offline fallback.

    python dashboard/train_offline_model.py

Reads the scored-chase snapshot (dashboard/data_cache/win_probability_by_ball.tsv)
and takes each match's gender and team type from its raw Cricsheet JSON. Writes
dashboard/offline_model.json: plain coefficients, so scoring needs only the
standard library and the file can be committed and reviewed.

This is NOT the production Spark model. It is a logistic regression on the match
state, gender, competition level and format. It has no player-form or momentum
inputs (a hypothetical state has none). It uses the same chronological split as
ml/train_win_probability.py, and every figure stored next to the coefficients is
measured on the held-out seasons.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from offline_scorer import MATCH_TYPES, MODEL_FILE, features, score_state_offline

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / "dashboard" / "data_cache" / "win_probability_by_ball.tsv"
RAW_DIR = ROOT / "data" / "raw" / "all_json"
TEST_FROM_SEASON = "2021/22"  # same cutoff as the Spark split
LABEL = "label_batting_team_wins"


def match_context(match_ids):
    """(match_id -> gender, team_type) read from the raw match files."""
    rows = []
    for match_id in match_ids:
        with open(RAW_DIR / f"{match_id}.json", encoding="utf-8") as fh:
            info = json.load(fh)["info"]
        rows.append((match_id, info["gender"], info["team_type"]))
    return pd.DataFrame(rows, columns=["match_id", "gender", "team_type"])


def feature_frame(df):
    """One row of model inputs per ball, built by the same function the scorer uses."""
    columns = zip(df["current_score"], df["wickets_down"], df["balls_remaining"],
                  df["runs_required"], df["required_run_rate"], df["current_run_rate"],
                  df["match_type"], df["gender"], df["team_type"])
    return pd.DataFrame([features(*row) for row in columns])


def expected_calibration_error(y, p, bins=10):
    bucket = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(
        (bucket == b).mean() * abs(p[bucket == b].mean() - y[bucket == b].mean())
        for b in range(bins) if (bucket == b).any()))


def main():
    print(f"reading {SNAPSHOT.name} ...", flush=True)
    df = pd.read_csv(
        SNAPSHOT, sep="\t", dtype={"match_id": str, "season": str},
        usecols=["match_id", "season", "current_score", "wickets_down", "balls_remaining",
                 "runs_required", "required_run_rate", "current_run_rate", "match_type",
                 "win_probability", LABEL],
        na_values=["NULL"])
    ids = df["match_id"].unique()
    print(f"{len(df):,} balls from {len(ids):,} chases; reading match context ...", flush=True)
    df = df.merge(match_context(ids), on="match_id", how="left", validate="many_to_one")

    x = feature_frame(df)
    y = df[LABEL].to_numpy(dtype=float)
    is_test = (df["season"] >= TEST_FROM_SEASON).to_numpy()
    print(f"train rows {(~is_test).sum():,} | held-out rows {is_test.sum():,}", flush=True)

    scaler = StandardScaler().fit(x[~is_test])
    model = LogisticRegression(max_iter=2000).fit(scaler.transform(x[~is_test]), y[~is_test])
    p = np.clip(model.predict_proba(scaler.transform(x[is_test]))[:, 1], 0.005, 0.995)
    y_test = y[is_test]
    spark_p = df.loc[is_test, "win_probability"].to_numpy()
    gap = np.abs(p - spark_p)

    held_out = {
        "auc": roc_auc_score(y_test, p),
        "brier": brier_score_loss(y_test, p),
        "logloss": log_loss(y_test, p),
        "accuracy": float(((p >= 0.5) == y_test).mean()),
        "ece": expected_calibration_error(y_test, p),
    }
    agreement = {
        "pearson_r": float(np.corrcoef(p, spark_p)[0, 1]),
        "mean_abs_diff": float(gap.mean()),
        "p95_abs_diff": float(np.quantile(gap, 0.95)),
    }
    segments = {}
    test_rows = df.loc[is_test, ["gender", "team_type"]].reset_index(drop=True)
    for (gender, team_type), idx in test_rows.groupby(["gender", "team_type"]).groups.items():
        i = idx.to_numpy()
        segments[f"{gender} {team_type}"] = {
            "rows": int(len(i)),
            "predicted": float(p[i].mean()),
            "actual": float(y_test[i].mean()),
        }

    artifact = {
        "model": "logistic regression (scikit-learn), standardised inputs",
        "match_types": list(MATCH_TYPES),
        "test_from_season": TEST_FROM_SEASON,
        "train_rows": int((~is_test).sum()),
        "test_rows": int(is_test.sum()),
        "features": list(x.columns),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "held_out": held_out,
        "agreement_with_spark_gbt": agreement,
        "held_out_by_segment": segments,
    }
    MODEL_FILE.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({"held_out": held_out, "agreement_with_spark_gbt": agreement,
                      "held_out_by_segment": segments}, indent=2))
    print("\nbenchmark state: T20, 120/4, target 180, 36 balls left")
    for gender in ("male", "female"):
        print(f"  {gender} international: "
              f"{score_state_offline(120, 4, 36, 180, 'T20', gender=gender):.3f}")
    print(f"saved {MODEL_FILE}")


if __name__ == "__main__":
    main()
