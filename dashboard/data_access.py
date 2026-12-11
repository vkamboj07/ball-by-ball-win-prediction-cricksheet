"""
Purpose:
    Data access layer for the Cricket Analytics Dashboard.

Responsibilities:
    - Provides a unified query interface for both live Apache Hive and local TSV snapshot fallbacks.
    - Connects to HiveServer2 via PyHive when available; falls back to verified TSV snapshots otherwise.
    - Scores a what-if state in the Spark cluster, or with the offline model, saying which and why.
    - Provides data retrieval for match exploration, win probability curves, WPA, player matchups,
      bowler economy, batting/bowling leaderboards, venue/toss impact, and pipeline telemetry.
"""

import os
import subprocess
from pathlib import Path
from typing import Dict, Any, NamedTuple, Tuple, Optional
import pandas as pd

try:
    from offline_scorer import score_state_offline
except ImportError:  # imported as dashboard.data_access
    from dashboard.offline_scorer import score_state_offline

CACHE_DIR = Path(__file__).parent / "data_cache"
# Compact Parquet copies of the snapshots (dashboard/build_parquet_snapshots.py).
# These are committed, so a hosted copy of the dashboard needs no cluster.
DATA_DIR = Path(os.environ.get("DASHBOARD_DATA_DIR", Path(__file__).parent / "data"))
# auto: Hive, then Parquet, then TSV. Set to hive, parquet or tsv to force one.
DATA_SOURCE = os.environ.get("DASHBOARD_DATA_SOURCE", "auto").lower()
HIVE_HOST = os.environ.get("HIVE_HOST", "localhost")
HIVE_PORT = int(os.environ.get("HIVE_PORT", "10000"))
HIVE_DATABASE = os.environ.get("HIVE_DATABASE", "cricket")


class HiveConnector:
    """Live Apache Hive JDBC/Thrift connector."""
    mode = "hive"
    label = f"Hive ({HIVE_HOST}:{HIVE_PORT})"

    def __init__(self):
        from pyhive import hive  # imported lazily so the fallback can work
        self._conn = hive.Connection(
            host=HIVE_HOST, port=HIVE_PORT, database=HIVE_DATABASE, auth="NONE"
        )

    def query(self, sql: str, params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        """Execute a SQL query against Hive and return a pandas DataFrame."""
        return pd.read_sql(sql, self._conn, params=params)


class CsvSnapshotConnector:
    """High-performance local TSV snapshot connector."""
    mode = "csv"
    label = f"TSV snapshots ({CACHE_DIR.name}/)"

    def __init__(self):
        if not CACHE_DIR.is_dir():
            raise FileNotFoundError(
                f"{CACHE_DIR} not found - run dashboard/export_snapshots.sh"
            )
        self._tables: Dict[str, pd.DataFrame] = {}

    def table(self, name: str) -> pd.DataFrame:
        """Fetch and cache a table from the local TSV cache."""
        if name not in self._tables:
            self._tables[name] = self._read(name)
        return self._tables[name]

    def _read(self, name: str) -> pd.DataFrame:
        """Read a tab-separated snapshot file."""
        path = CACHE_DIR / f"{name}.tsv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing - verify data_cache contents"
            )
        return pd.read_csv(
            path,
            sep="\t",
            dtype={"match_id": str, "season": str},
            low_memory=False,
        )

    def query(self, sql: str, params: Optional[Dict[str, Any]] = None):
        raise NotImplementedError(
            "CSV fallback serves whole tables; use table() instead of SQL"
        )


class ParquetSnapshotConnector:
    """Reads the compact Parquet snapshots in dashboard/data/.

    Small tables are loaded once and kept. The two ball-by-ball tables
    (2.5 million rows each) are never loaded whole: match_rows() reads one
    match with a filter that Parquet pushes down to the row groups, which
    keeps a hosted instance well inside 1 GB of memory.
    """
    mode = "parquet"
    label = "Parquet snapshots (exported from Hive)"

    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = Path(data_dir)
        if not (self.data_dir / "matches_with_curve.parquet").exists():
            raise FileNotFoundError(
                f"{self.data_dir} has no Parquet snapshots - run "
                "python dashboard/build_parquet_snapshots.py"
            )
        self._tables: Dict[str, pd.DataFrame] = {}

    def path(self, name: str) -> Path:
        return self.data_dir / f"{name}.parquet"

    def has(self, name: str) -> bool:
        return self.path(name).exists()

    def table(self, name: str) -> pd.DataFrame:
        if name not in self._tables:
            if not self.has(name):
                raise FileNotFoundError(f"{self.path(name)} missing")
            self._tables[name] = pd.read_parquet(self.path(name))
        return self._tables[name]

    def match_rows(self, name: str, match_id: str) -> pd.DataFrame:
        return pd.read_parquet(
            self.path(name), filters=[("match_id", "==", str(match_id))]
        )

    def query(self, sql: str, params: Optional[Dict[str, Any]] = None):
        raise NotImplementedError("Parquet snapshots serve tables, not SQL")


def connect() -> Tuple[Any, Optional[str]]:
    """Return (connector, reason). The reason says why Hive is not in use, if it is not.

    DASHBOARD_DATA_SOURCE picks one source (hive, parquet, tsv); the default,
    auto, tries Hive, then the Parquet snapshots, then the TSV snapshots.
    """
    sources = {
        "hive": HiveConnector,
        "parquet": ParquetSnapshotConnector,
        "tsv": CsvSnapshotConnector,
    }
    if DATA_SOURCE in sources:
        connector = sources[DATA_SOURCE]()
        reason = None if DATA_SOURCE == "hive" else f"DASHBOARD_DATA_SOURCE={DATA_SOURCE}"
        return connector, reason

    errors = []
    for name in ("hive", "parquet", "tsv"):
        try:
            connector = sources[name]()
        except Exception as exc:  # noqa: BLE001 - any failure means try the next one
            errors.append(f"{name}: {exc}")
            continue
        return connector, ("; ".join(errors) or None)
    raise RuntimeError("No data source available. " + "; ".join(errors))


SPARK_ENGINE = "Spark cluster (GBT model in spark-master)"
OFFLINE_ENGINE = "Offline fallback: logistic regression, no player form (NOT the Spark model)"


class ScoreResult(NamedTuple):
    probability: float
    engine: str
    fallback_reason: Optional[str]  # None when the Spark cluster did the scoring


def score_state_in_container(
    score: int,
    wickets: int,
    balls_remaining: int,
    target: int,
    match_type: str,
    overs_cap: int,
    model_path: str,
    gender: str = "male",
    team_type: str = "international",
    container: str = "spark-master",
    timeout: int = 300,
) -> ScoreResult:
    """Score a hypothetical state by running predict_live_state in the cluster.

    A local Spark session is the obvious approach, but Spark does not run on
    Java 18+ and Windows additionally needs winutils.exe. The spark-master
    container already has a working Spark, the model and HDFS, so shell out to
    it. If that fails, the offline model scores the state instead and the result
    carries the reason, which callers must show.
    """
    cmd = [
        "docker", "exec", container, "/spark/bin/spark-submit",
        "--driver-memory", "4g",
        "--conf", "spark.hadoop.fs.defaultFS=hdfs://namenode:9000",
        "/workspace/ml/predict_live_state.py",
        "--score", str(int(score)),
        "--wickets", str(int(wickets)),
        "--balls-remaining", str(int(balls_remaining)),
        "--target", str(int(target)),
        "--match-type", str(match_type),
        "--overs-cap", str(int(overs_cap)),
        "--gender", str(gender),
        "--team-type", str(team_type),
        "--model", str(model_path),
    ]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        reason = f"Spark did not answer within {timeout} seconds"
    except OSError as exc:
        reason = f"could not run docker: {exc}"
    else:
        for line in (proc.stdout or "").splitlines():
            if "win probability for the chasing team:" in line:
                return ScoreResult(float(line.rsplit(":", 1)[1]), SPARK_ENGINE, None)
        output = (proc.stderr or proc.stdout or "no output").strip()
        reason = f"Spark scoring failed (exit code {proc.returncode}): {output[-800:]}"

    probability = score_state_offline(
        score=score,
        wickets=wickets,
        balls_remaining=balls_remaining,
        target=target,
        match_type=match_type,
        overs_cap=overs_cap,
        gender=gender,
        team_type=team_type,
    )
    return ScoreResult(probability, OFFLINE_ENGINE, reason)


def bowler_economy(conn, match_type: Optional[str] = None, phase: Optional[str] = None, min_balls: int = 300) -> pd.DataFrame:
    """Retrieve phase-wise bowler economy statistics (from Hadoop MapReduce job)."""
    if conn.mode == "hive":
        where, params = ["legal_balls >= %(min_balls)s"], {"min_balls": int(min_balls)}
        if match_type:
            where.append("match_type = %(match_type)s")
            params["match_type"] = match_type
        if phase:
            where.append("phase = %(phase)s")
            params["phase"] = phase
        return conn.query(
            "SELECT bowler_id, match_type, phase, runs_conceded, legal_balls, "
            "overs_bowled, wickets, economy, balls_per_wicket, dot_balls, dot_ball_pct "
            f"FROM bowler_economy_by_phase WHERE {' AND '.join(where)} "
            "ORDER BY economy ASC LIMIT 500", params
        )

    df = conn.table("bowler_economy_by_phase")
    df = df[df["legal_balls"] >= min_balls]
    if match_type:
        df = df[df["match_type"] == match_type]
    if phase:
        df = df[df["phase"] == phase]
    return df.sort_values("economy").head(500)


def win_probability_curve(conn, match_id: str) -> pd.DataFrame:
    """Retrieve ball-by-ball chase win probability and WPA for a given match."""
    if conn.mode == "hive":
        return conn.query(
            "SELECT w.ball_seq, w.balls_completed_in_innings, w.current_score, "
            "w.wickets_down, w.runs_required, w.required_run_rate, w.current_run_rate, "
            "w.batter, w.bowler, w.win_probability, w.batting_team, "
            "p.prev_win_probability, p.wpa "
            "FROM win_probability_by_ball w LEFT JOIN wpa_by_ball p "
            "ON w.match_id = p.match_id AND w.ball_seq = p.ball_seq "
            "WHERE w.match_id = %(match_id)s ORDER BY w.ball_seq",
            {"match_id": str(match_id)},
        )

    if conn.mode == "parquet":
        curve = conn.match_rows("win_probability_by_ball", match_id)
        wpa = conn.match_rows("wpa_by_ball", match_id)[
            ["ball_seq", "prev_win_probability", "wpa"]
        ]
        return curve.merge(wpa, on="ball_seq", how="left").sort_values("ball_seq").reset_index(drop=True)

    sqlite_db = Path(__file__).parent / "data_cache" / "cricket_top10.db"
    if sqlite_db.exists():
        import sqlite3
        sql_conn = sqlite3.connect(sqlite_db)
        try:
            df = pd.read_sql_query(
                "SELECT * FROM curves WHERE match_id = ? ORDER BY ball_seq",
                sql_conn,
                params=(str(match_id),),
            )
            if not df.empty:
                return df
        finally:
            sql_conn.close()

    df = conn.table("win_probability_by_ball")
    curve = df[df["match_id"].astype(str) == str(match_id)]
    wpa = conn.table("wpa_by_ball")
    wpa = wpa[wpa["match_id"].astype(str) == str(match_id)][
        ["ball_seq", "prev_win_probability", "wpa"]
    ]
    return curve.merge(wpa, on="ball_seq", how="left").sort_values("ball_seq")


def available_matches(conn, limit: int = 500, team_filter: Optional[str] = None, format_filter: Optional[str] = None,
                      teams: Optional[list] = None) -> pd.DataFrame:
    """List matches that have a win-probability curve, with team names, dates and venues.

    `teams` keeps only matches in which BOTH sides are in the list; `team_filter` then
    keeps those involving one side, and `format_filter` one match type.
    """
    if conn.mode == "hive":
        clause = ""
        params = {}
        if team_filter and team_filter != "All Teams":
            clause += " AND (m.team1 = %(team)s OR m.team2 = %(team)s)"
            params["team"] = team_filter
        if format_filter and format_filter != "All Formats":
            clause += " AND m.match_type = %(fmt)s"
            params["fmt"] = format_filter
        if teams:
            names = {f"t{i}": team for i, team in enumerate(teams)}
            marks = ", ".join(f"%({key})s" for key in names)
            clause += f" AND m.team1 IN ({marks}) AND m.team2 IN ({marks})"
            params.update(names)
        return conn.query(
            "SELECT DISTINCT w.match_id, m.team1, m.team2, m.match_date, m.match_type, m.venue, m.winner "
            "FROM win_probability_by_ball w JOIN matches m ON w.match_id = m.match_id "
            f"WHERE 1=1 {clause} ORDER BY m.match_date DESC LIMIT {int(limit)}",
            params,
        )

    sqlite_db = Path(__file__).parent / "data_cache" / "cricket_top10.db"
    if sqlite_db.exists():
        import sqlite3
        sql_conn = sqlite3.connect(sqlite_db)
        try:
            query = "SELECT match_id, team1, team2, match_date, match_type, venue, winner FROM matches WHERE 1=1"
            params = []
            if team_filter and team_filter != "All Teams":
                query += " AND (team1 = ? OR team2 = ?)"
                params.extend([team_filter, team_filter])
            if format_filter and format_filter != "All Formats":
                query += " AND match_type = ?"
                params.append(format_filter)
            query += f" ORDER BY match_date DESC LIMIT {int(limit)}"
            return pd.read_sql_query(query, sql_conn, params=params)
        finally:
            sql_conn.close()

    tsv_top10 = Path(__file__).parent / "data_cache" / "top10_matches.tsv"
    if tsv_top10.exists():
        df = pd.read_csv(tsv_top10, sep="\t")
        if team_filter and team_filter != "All Teams":
            df = df[(df["team1"] == team_filter) | (df["team2"] == team_filter)]
        if format_filter and format_filter != "All Formats":
            df = df[df["match_type"] == format_filter]
        return df.head(limit)

    if conn.mode == "parquet":
        df = conn.table("matches_with_curve")
    else:
        ids = conn.table("win_probability_by_ball")[["match_id"]].drop_duplicates()
        try:
            matches = conn.table("matches")
        except FileNotFoundError:
            return ids.head(limit)
        df = ids.merge(matches, on="match_id", how="left")
    if teams:
        df = df[df["team1"].isin(teams) & df["team2"].isin(teams)]
    if team_filter and team_filter != "All Teams":
        df = df[(df["team1"] == team_filter) | (df["team2"] == team_filter)]
    if format_filter and format_filter != "All Formats":
        df = df[df["match_type"] == format_filter]
    if teams or team_filter or format_filter:
        df = df.sort_values(["match_date", "match_id"], ascending=False)
    return df.head(limit)


def model_comparison(conn) -> pd.DataFrame:
    """Retrieve model performance comparison metrics across held-out test seasons."""
    if conn.mode == "hive":
        return conn.query("SELECT * FROM model_comparison")
    return conn.table("model_comparison")


def feature_importance(conn, method: str) -> pd.DataFrame:
    """Retrieve feature importance metrics ('permutation', 'native' or 'native_group')."""
    if conn.mode == "hive":
        return conn.query(
            "SELECT * FROM feature_importance WHERE method = %(m)s", {"m": method}
        )
    df = conn.table("feature_importance")
    return df[df["method"] == method]


def calibration_buckets(conn) -> pd.DataFrame:
    """Retrieve calibration decile table on evaluation seasons."""
    if conn.mode == "hive":
        return conn.query(
            "SELECT LEAST(FLOOR(win_probability * 10), 9) AS bucket, COUNT(*) AS n, "
            "AVG(label_batting_team_wins) AS actual, AVG(win_probability) AS raw_pred, "
            "AVG(win_probability_calibrated) AS calibrated_pred "
            "FROM win_probability_calibrated WHERE `split` = 'evaluation' "
            "GROUP BY LEAST(FLOOR(win_probability * 10), 9) ORDER BY bucket"
        )
    return conn.table("calibration_buckets")


def matchup_lookup(conn, fam: str, min_balls: int = 12) -> pd.DataFrame:
    """Retrieve batter vs bowler head-to-head records with sample-size tiers."""
    if conn.mode == "hive":
        return conn.query(
            "SELECT * FROM matchup_lookup WHERE fam = %(fam)s AND balls >= %(mb)s",
            {"fam": fam, "mb": int(min_balls)},
        )
    df = conn.table("matchup_lookup")
    return df[(df["fam"] == fam) & (df["balls"] >= min_balls)]


def _local_summary(name: str) -> pd.DataFrame:
    """A summary built from the raw match files. These are not Hive tables, so
    they are read from the local snapshots whichever connector is in use."""
    parquet = DATA_DIR / f"{name}.parquet"
    if parquet.exists():
        return pd.read_parquet(parquet)
    path = CACHE_DIR / f"{name}.tsv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing - run: python dashboard/generate_analytical_cache.py"
        )
    return pd.read_csv(path, sep="\t")


def batting_summary(conn) -> pd.DataFrame:
    """Retrieve top batters, strike rates, averages, boundaries."""
    return _local_summary("batting_summary")


def bowling_summary(conn) -> pd.DataFrame:
    """Retrieve top bowlers, averages, strike rates, economy."""
    return _local_summary("bowling_summary")


def venue_toss_summary(conn) -> pd.DataFrame:
    """Retrieve venue statistics, toss impact, and chase success rates."""
    return _local_summary("venue_toss_summary")


def toss_summary(conn) -> pd.DataFrame:
    """One row: how often the toss winner also won, over all decided matches."""
    return _local_summary("toss_summary")


def phase_comparison(conn) -> pd.DataFrame:
    """Retrieve phase comparison metrics across Powerplay, Middle, Death overs."""
    return _local_summary("phase_comparison")


def overview_metrics() -> Dict[str, Any]:
    """Retrieve global project dataset scale and architecture metrics."""
    return {
        "total_matches": 22818,
        "limited_overs_matches": 19703,
        "test_matches": 3115,
        "total_deliveries": 11539809,
        "limited_overs_deliveries": 6033360,
        "scored_chase_deliveries": 2565140,
        "scored_chases": 17711,
        "player_registry_size": 594171,
        "mapreduce_rows": 33180,
        "matchup_pairs": 1173395,
        "train_rows": 1363580,
        "test_rows": 1201560,
        "best_model_auc": 0.9172,
        "best_model_logloss": 0.3629,
        "gbt_auc": 0.9158,
        "gbt_logloss": 0.3670,
        "gbt_brier": 0.1183,
        "gbt_accuracy": 0.8279,
    }
