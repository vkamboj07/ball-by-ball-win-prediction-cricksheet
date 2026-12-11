"""Tests for the hosted dashboard: the committed Parquet snapshots and every view.

    python -m unittest tests.test_dashboard_snapshots -v

Unlike tests/test_cricket_pipeline.py these need nothing outside Git, so they
run in CI. They do not need Docker, Hive or Spark.
"""
import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD = PROJECT_ROOT / "dashboard"
DATA = DASHBOARD / "data"
sys.path.insert(0, str(DASHBOARD))

os.environ.setdefault("DASHBOARD_DATA_SOURCE", "parquet")

import pandas as pd  # noqa: E402
import data_access as da  # noqa: E402

# Rows per snapshot, as measured on the pipeline run of 2026-11-28 and
# checked against Hive at export time.
EXPECTED_ROWS = {
    "matches": 19703,
    "win_probability_by_ball": 2565140,
    "wpa_by_ball": 2547429,
    "bowler_economy_by_phase": 33180,
    "matchup_lookup": 292866,
    "model_comparison": 3,
    "calibration_buckets": 10,
    "feature_importance": 107,
    "matches_with_curve": 17711,
}
GITHUB_FILE_LIMIT = 100 * 1024 * 1024
TOP_10 = ["India", "Australia", "England", "Pakistan", "South Africa",
          "New Zealand", "West Indies", "Sri Lanka", "Bangladesh", "Afghanistan"]


class ParquetSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = da.ParquetSnapshotConnector(DATA)

    def test_row_counts_match_the_pipeline(self):
        import pyarrow.parquet as pq
        for name, rows in EXPECTED_ROWS.items():
            with self.subTest(table=name):
                self.assertEqual(pq.ParquetFile(DATA / f"{name}.parquet").metadata.num_rows, rows)

    def test_every_file_fits_on_github(self):
        for path in DATA.glob("*.parquet"):
            with self.subTest(file=path.name):
                self.assertLess(path.stat().st_size, GITHUB_FILE_LIMIT)

    def test_match_id_stays_a_string(self):
        # wi_201706 must not collide with 201706 (a project design invariant).
        self.assertTrue(pd.api.types.is_string_dtype(self.conn.table("matches_with_curve")["match_id"]))

    def test_one_match_curve(self):
        matches = da.available_matches(self.conn, limit=5, teams=TOP_10)
        self.assertEqual(len(matches), 5)
        self.assertTrue(set(matches["team1"]).issubset(TOP_10))
        curve = da.win_probability_curve(self.conn, matches["match_id"].iloc[0])
        self.assertGreater(len(curve), 0)
        self.assertEqual(curve["match_id"].nunique(), 1)
        self.assertTrue(curve["ball_seq"].is_monotonic_increasing)
        self.assertTrue(curve["win_probability"].between(0, 1).all())
        # Only the first ball of a chase has no WPA.
        self.assertEqual(int(curve["wpa"].isna().sum()), 1)

    def test_wpa_telescopes(self):
        # Per-chase WPA sums to last minus first probability.
        mid = da.available_matches(self.conn, limit=1, teams=TOP_10)["match_id"].iloc[0]
        curve = da.win_probability_curve(self.conn, mid)
        p = curve["win_probability"].astype(float)
        self.assertAlmostEqual(curve["wpa"].sum(), p.iloc[-1] - p.iloc[0], places=4)

    def test_unknown_match_is_empty(self):
        self.assertTrue(da.win_probability_curve(self.conn, "no-such-match").empty)

    def test_filters(self):
        india = da.available_matches(self.conn, limit=50, team_filter="India", teams=TOP_10)
        self.assertTrue(((india["team1"] == "India") | (india["team2"] == "India")).all())
        odi = da.available_matches(self.conn, limit=50, format_filter="ODI", teams=TOP_10)
        self.assertTrue((odi["match_type"] == "ODI").all())

    def test_small_tables(self):
        self.assertEqual(len(da.model_comparison(self.conn)), 3)
        self.assertEqual(len(da.calibration_buckets(self.conn)), 10)
        self.assertGreater(len(da.feature_importance(self.conn, "permutation")), 0)
        self.assertTrue((da.matchup_lookup(self.conn, "T20")["balls"] >= 12).all())

    def test_connect_honours_the_data_source(self):
        conn, reason = da.connect()
        self.assertEqual(conn.mode, "parquet")
        self.assertIsNotNone(reason)


class DashboardViewTests(unittest.TestCase):
    """Render every module of the dashboard and fail on any exception.

    st.error is not checked: the duel view uses it on purpose for a red verdict box.
    """

    VIEWS = (
        "1. 🏏 Live Match Centre & Chase Dynamics",
        "2. ⚔️ Player Arena & 1-on-1 Duel",
        "3. 🎮 What-If Match & Over Simulator",
        "4. ⚡ Big Data Engine & Pipeline",
        "5. 📊 Model Performance & Evaluation",
    )

    def test_every_view_renders(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(DASHBOARD / "app.py"), default_timeout=120).run()
        self.assertFalse(app.exception, app.exception)
        for view in self.VIEWS:
            with self.subTest(view=view):
                app.sidebar.radio[0].set_value(view).run()
                self.assertFalse(app.exception, [e.message for e in app.exception])


if __name__ == "__main__":
    unittest.main()
