"""
Purpose:
    Convert the TSV snapshots in dashboard/data_cache/ (exported from Hive by
    export_snapshots.sh, about 480 MB) into compact Parquet files in
    dashboard/data/ that are small enough to commit and to serve from a hosted
    dashboard with about 1 GB of RAM.

    - The two ball-by-ball tables are sorted by match_id and written in small
      row groups, so the dashboard reads one match at a time with a pushed-down
      filter instead of loading 2.5 million rows.
    - matches_with_curve.parquet lists the matches that have a chase curve, so
      the match picker never has to scan the ball-by-ball table.
    - Every other table is copied across as it is.

Usage:
    python dashboard/build_parquet_snapshots.py [--src dashboard/data_cache] [--dst dashboard/data]
"""

import argparse
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).parent
BALL_TABLES = ("win_probability_by_ball", "wpa_by_ball")
SMALL_TABLES = (
    "matches",
    "matchup_lookup",
    "bowler_economy_by_phase",
    "model_comparison",
    "feature_importance",
    "calibration_buckets",
    "batting_summary",
    "bowling_summary",
    "venue_toss_summary",
    "toss_summary",
    "phase_comparison",
)
# Probabilities and rates do not need float64; halving them halves the file.
FLOAT32_COLUMNS = {
    "win_probability", "required_run_rate", "current_run_rate",
    "prev_win_probability", "wpa",
}


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep="\t",
        dtype={"match_id": str, "season": str},
        na_values=["NULL", "\\N"],
        low_memory=False,
    )


def write(df: pd.DataFrame, path: Path, row_group_size: int = 1_000_000) -> None:
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(
        table,
        path,
        compression="zstd",
        compression_level=9,
        row_group_size=row_group_size,
        write_statistics=True,
    )
    print(f"  {path.name:38s} {len(df):>10,} rows  {path.stat().st_size / 1e6:7.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src", type=Path, default=HERE / "data_cache")
    parser.add_argument("--dst", type=Path, default=HERE / "data")
    args = parser.parse_args()
    args.dst.mkdir(parents=True, exist_ok=True)

    print(f"Reading TSV snapshots from {args.src}")
    for name in SMALL_TABLES:
        src = args.src / f"{name}.tsv"
        if not src.exists():
            print(f"  skip {name}: {src} not found")
            continue
        write(read_tsv(src), args.dst / f"{name}.parquet")

    curve_ids = None
    for name in BALL_TABLES:
        df = read_tsv(args.src / f"{name}.tsv")
        for col in FLOAT32_COLUMNS & set(df.columns):
            df[col] = df[col].astype("float32")
        df = df.sort_values(["match_id", "ball_seq"], kind="stable")
        # ~20k rows per group: about 70 chases, so one match reads one small group.
        write(df, args.dst / f"{name}.parquet", row_group_size=20_000)
        if name == "win_probability_by_ball":
            curve_ids = df[["match_id"]].drop_duplicates()
        del df

    matches = read_tsv(args.src / "matches.tsv")
    with_curve = curve_ids.merge(matches, on="match_id", how="left")
    write(with_curve, args.dst / "matches_with_curve.parquet")
    print("Done.")


if __name__ == "__main__":
    main()
