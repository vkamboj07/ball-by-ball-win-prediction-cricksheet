"""Tests for the cricket analytics pipeline and dashboard.

    python -m unittest tests.test_cricket_pipeline -v

The raw match files and dashboard/data_cache/ are not in Git. Tests that need
them are SKIPPED, with the reason, when they are absent; a skip is not a pass.
Nothing here needs the Docker cluster, and nothing here runs Spark.
"""
import csv
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAPREDUCE = PROJECT_ROOT / "mapreduce"
DASHBOARD = PROJECT_ROOT / "dashboard"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "all_json"
CACHE = DASHBOARD / "data_cache"
sys.path.insert(0, str(MAPREDUCE))
sys.path.insert(0, str(DASHBOARD))

import data_access as da  # noqa: E402
import generate_analytical_cache as summaries  # noqa: E402
import offline_scorer  # noqa: E402
import phase_utils  # noqa: E402

# Data rows in each exported snapshot, as measured on the pipeline run of 2026-11-28.
SNAPSHOT_ROWS = {
    "matches": 19703, "win_probability_by_ball": 2565140, "wpa_by_ball": 2547429,
    "bowler_economy_by_phase": 33180, "matchup_lookup": 292866, "model_comparison": 3,
    "calibration_buckets": 10, "feature_importance": 107,
}
PIPELINE_SNAPSHOTS = tuple(SNAPSHOT_ROWS)
LOCAL_SUMMARIES = ("batting_summary", "bowling_summary", "venue_toss_summary",
                   "toss_summary", "phase_comparison")


def missing(names):
    return [n for n in names if not (CACHE / f"{n}.tsv").exists()]


def run_stage(script, text):
    """Run a Hadoop Streaming script the way Hadoop does: text in, text out."""
    done = subprocess.run([sys.executable, str(MAPREDUCE / script)], input=text,
                          capture_output=True, text=True, cwd=MAPREDUCE, check=True)
    return done.stdout


def input_line(bowler_id="b1", over=0, runs=0, wides=0, noballs=0, byes=0, legbyes=0,
               wickets="", match_type="T20"):
    values = {
        "match_id": "m1", "match_type": match_type, "overs_cap": 20, "innings_num": 1,
        "over": over, "bowler": "A Bowler", "bowler_id": bowler_id, "runs_total": runs,
        "extra_wides": wides, "extra_noballs": noballs, "extra_byes": byes,
        "extra_legbyes": legbyes,
        # Spark writes an empty string as two quote marks in the TSV feed.
        "wicket_kinds": wickets or '""',
    }
    return "\t".join(str(values[c]) for c in phase_utils.COLUMNS) + "\n"


class TestMapReduce(unittest.TestCase):
    def test_phase_boundaries(self):
        for over, phase in ((0, "powerplay"), (5, "powerplay"), (6, "middle"),
                            (14, "middle"), (15, "death")):
            self.assertEqual(phase_utils.get_phase(over, "T20"), phase)
        for over, phase in ((9, "powerplay"), (10, "middle"), (39, "middle"), (40, "death")):
            self.assertEqual(phase_utils.get_phase(over, "ODI"), phase)

    def test_mapper_charging_rules(self):
        cases = [  # input, expected (runs conceded, legal ball, wicket, dot)
            (input_line(), (0, 1, 0, 1)),
            (input_line(runs=1, wides=1), (1, 0, 0, 0)),
            (input_line(runs=1, noballs=1), (1, 0, 0, 0)),
            (input_line(runs=4, byes=4), (0, 1, 0, 1)),
            (input_line(runs=2, legbyes=2), (0, 1, 0, 1)),
            (input_line(wickets="bowled"), (0, 1, 1, 1)),
            (input_line(wickets="caught and bowled"), (0, 1, 1, 1)),
            (input_line(wickets="run out"), (0, 1, 0, 1)),
            (input_line(wickets="retired hurt"), (0, 1, 0, 1)),
            (input_line(wickets="retired out,stumped"), (0, 1, 1, 1)),
            (input_line(runs=4), (4, 1, 0, 0)),
        ]
        out = run_stage("mapper.py", "".join(line for line, _ in cases)).splitlines()
        self.assertEqual(len(out), len(cases))
        for emitted, (_, expected) in zip(out, cases):
            fields = emitted.split("\t")
            self.assertEqual(fields[:3], ["b1", "T20", "powerplay"])
            self.assertEqual(tuple(map(int, fields[3:])), expected)

    def test_mapper_and_reducer_together(self):
        # 24 legal balls: 12 dots (2 of them wickets) and 12 twos, plus one wide.
        lines = [input_line(wickets="lbw" if i < 2 else "") for i in range(12)]
        lines += [input_line(runs=2) for _ in range(12)]
        lines += [input_line(runs=1, wides=1)]
        lines += [input_line(bowler_id="b2", over=16, runs=6)]
        mapped = sorted(run_stage("mapper.py", "".join(lines)).splitlines(keepends=True))
        rows = [r.split("\t") for r in run_stage("reducer.py", "".join(mapped)).splitlines()]
        self.assertEqual(len(rows), 2)
        # id, format, phase, runs, balls, overs, wickets, economy, balls/wicket, dots, dot %
        self.assertEqual(rows[0], ["b1", "T20", "powerplay", "25", "24", "4.000", "2",
                                   "6.2500", "12.00", "12", "50.00"])
        self.assertEqual(rows[1], ["b2", "T20", "death", "6", "1", "0.167", "0",
                                   "36.0000", "", "0", "0.00"])


class TestSummaryRules(unittest.TestCase):
    """The batting and bowling rules, on a hand-made match."""

    @classmethod
    def setUpClass(cls):
        def ball(batter="A", non_striker="B", batter_runs=0, extras=None, wickets=None,
                 non_boundary=False):
            runs = {"batter": batter_runs, "total": batter_runs + sum((extras or {}).values())}
            if non_boundary:
                runs["non_boundary"] = True
            d = {"batter": batter, "non_striker": non_striker, "bowler": "C", "runs": runs}
            if extras:
                d["extras"] = extras
            if wickets:
                d["wickets"] = wickets
            return d

        doc = {
            "info": {
                "match_type": "T20", "venue": "Ground", "city": "Town",
                "registry": {"people": {"A": "ida", "B": "idb", "C": "idc"}},
                "outcome": {"winner": "Y"}, "toss": {"winner": "Y", "decision": "field"},
            },
            "innings": [
                {"team": "X", "overs": [{"over": 0, "deliveries": [
                    ball(batter_runs=4),
                    ball(batter_runs=4, non_boundary=True),
                    ball(extras={"byes": 4}),
                    ball(extras={"legbyes": 1}),
                    ball(extras={"wides": 1}),
                    ball(batter_runs=6, extras={"noballs": 1}),
                    ball(wickets=[{"kind": "run out", "player_out": "B"}]),
                    ball(wickets=[{"kind": "bowled", "player_out": "A"}]),
                ]}]},
                {"team": "Y", "overs": []},
                {"team": "X", "super_over": True, "overs": [{"over": 0, "deliveries": [
                    ball(batter_runs=6)]}]},
            ],
        }
        collected = summaries.Summaries()
        collected.add_match("m1", doc)
        cls.collected = collected

    def test_bowler_is_not_charged_byes_or_credited_run_outs(self):
        t = self.collected.bowling["idc"]
        self.assertEqual(t["runs_conceded"], 4 + 4 + 1 + 7)
        self.assertEqual(t["legal_balls"], 6)
        self.assertEqual(t["dots"], 4)  # bye, leg bye, run out, bowled
        self.assertEqual(t["wickets"], 1)

    def test_batter_figures_and_dismissals(self):
        a, b = self.collected.batting["ida"], self.collected.batting["idb"]
        self.assertEqual((a["runs"], a["balls"]), (14, 7))  # a no-ball is faced, a wide is not
        self.assertEqual((a["fours"], a["sixes"]), (1, 1))
        self.assertEqual(a["dots"], 2)
        self.assertEqual(a["dismissals"], 1)
        self.assertEqual(b["dismissals"], 1)  # the non-striker's run out is theirs

    def test_super_over_counts_only_toward_the_mapreduce_comparison(self):
        self.assertEqual(self.collected.batting["ida"]["sixes"], 1)
        self.assertEqual(self.collected.mapreduce[("idc", "T20", "powerplay")]["runs_conceded"], 22)

    def test_toss_and_chase(self):
        self.assertEqual(self.collected.toss["toss_winner_won"], 1)
        ground = self.collected.venue[("Ground, Town", "T20")]
        self.assertEqual((ground["chases"], ground["chases_won"]), (1, 1))


class TestOfflineScorer(unittest.TestCase):
    def test_model_file_is_present_and_measured_on_the_spark_split(self):
        model = offline_scorer.load_model()
        self.assertEqual((model["train_rows"], model["test_rows"]), (1363580, 1201560))
        self.assertLess(model["held_out"]["logloss"], 0.40)
        self.assertGreater(model["held_out"]["auc"], 0.90)
        self.assertGreater(model["agreement_with_spark_gbt"]["pearson_r"], 0.95)

    def test_benchmark_state_is_near_the_spark_figures(self):
        # Spark GBT for this state: 0.388 men's, 0.291 women's international.
        # The offline model gives 0.333 and 0.175. The women's gap (0.116) is within its
        # measured disagreement with Spark (95th percentile 0.177), hence the wider margin.
        men = offline_scorer.score_state_offline(120, 4, 36, 180, "T20")
        women = offline_scorer.score_state_offline(120, 4, 36, 180, "T20", gender="female")
        self.assertAlmostEqual(men, 0.388, delta=0.08)
        self.assertAlmostEqual(women, 0.291, delta=0.13)
        self.assertLess(women, men)

    def test_moves_in_the_right_direction(self):
        score = offline_scorer.score_state_offline
        for target in range(120, 221, 20):
            for balls in (12, 48, 96):
                for wickets in (0, 4, 8):
                    now = score(target // 2, wickets, balls, target)
                    self.assertGreaterEqual(score(target // 2 + 6, wickets, balls, target), now)
                    self.assertLessEqual(score(target // 2, wickets + 1, balls, target), now)
                    self.assertGreaterEqual(score(target // 2, wickets, balls + 6, target), now)

    def test_start_of_chase_depends_on_the_target(self):
        low, par, high = (offline_scorer.score_state_offline(0, 0, 120, t) for t in (110, 170, 300))
        self.assertGreater(low, 0.7)
        self.assertTrue(0.1 < par < 0.5, par)
        self.assertLess(high, 0.05)

    def test_finished_and_impossible_states(self):
        score = offline_scorer.score_state_offline
        self.assertEqual(score(180, 3, 5, 180), 0.995)
        self.assertEqual(score(100, 10, 30, 180), 0.005)
        self.assertEqual(score(100, 3, 0, 180), 0.005)
        for bad in (dict(balls_remaining=121), dict(wickets=11), dict(match_type="Test")):
            state = dict(score=10, wickets=1, balls_remaining=60, target=150)
            state.update(bad)
            with self.assertRaises(ValueError):
                score(**state)

    def test_missing_model_raises_instead_of_guessing(self):
        offline_scorer.load_model.cache_clear()
        try:
            with mock.patch.object(offline_scorer, "MODEL_FILE", Path("no_such_model.json")):
                with self.assertRaises(FileNotFoundError):
                    offline_scorer.score_state_offline(120, 4, 36, 180)
        finally:
            offline_scorer.load_model.cache_clear()


class TestScoringFallback(unittest.TestCase):
    STATE = dict(score=120, wickets=4, balls_remaining=36, target=180, match_type="T20",
                 overs_cap=20, model_path="unused")

    def run_with(self, **behaviour):
        with mock.patch.object(da.subprocess, "run", **behaviour) as run:
            return da.score_state_in_container(**self.STATE), run

    def test_spark_answer_is_used(self):
        done = subprocess.CompletedProcess([], 0, "win probability for the chasing team: 0.346\n", "")
        result, run = self.run_with(return_value=done)
        self.assertEqual(result, (0.346, da.SPARK_ENGINE, None))
        self.assertEqual(run.call_args.kwargs["timeout"], 300)

    def test_fallback_always_carries_a_reason(self):
        failures = [
            ({"side_effect": FileNotFoundError("docker")}, "could not run docker"),
            ({"side_effect": subprocess.TimeoutExpired("docker", 300)}, "within 300 seconds"),
            ({"return_value": subprocess.CompletedProcess([], 1, "", "No such container")},
             "No such container"),
        ]
        for behaviour, expected in failures:
            result, _ = self.run_with(**behaviour)
            self.assertEqual(result.engine, da.OFFLINE_ENGINE)
            self.assertIn(expected, result.fallback_reason)
            self.assertTrue(math.isfinite(result.probability))


class TestSourceGuards(unittest.TestCase):
    def test_player_form_window_excludes_the_current_match(self):
        # A text check of the Spark source, not a run of it.
        code = (PROJECT_ROOT / "features" / "player_form_features.py").read_text(encoding="utf-8")
        self.assertIn("rowsBetween(-FORM_WINDOW, -1)", code)


@unittest.skipUnless(RAW_DIR.is_dir(), "raw Cricsheet files not downloaded (data/raw/all_json)")
class TestRawData(unittest.TestCase):
    def test_files_parse(self):
        files = sorted(RAW_DIR.glob("*.json"))
        self.assertGreaterEqual(len(files), 22000)
        for path in files[::2000]:
            with open(path, encoding="utf-8") as fh:
                doc = json.load(fh)
            self.assertLessEqual({"match_type", "teams"}, doc["info"].keys())
            self.assertIn("innings", doc)


class TestCachedData(unittest.TestCase):
    def require(self, names):
        absent = missing(names)
        if absent:
            self.skipTest(f"not in data_cache: {', '.join(absent)}")

    def test_pipeline_snapshots_have_the_expected_rows(self):
        self.require(PIPELINE_SNAPSHOTS)
        for name, expected in SNAPSHOT_ROWS.items():
            with open(CACHE / f"{name}.tsv", "rb") as fh:
                lines = sum(1 for _ in fh)
            self.assertEqual(lines - 1, expected, f"{name} (the first line is the header)")

    def test_mapreduce_totals(self):
        self.require(("bowler_economy_by_phase",))
        with open(CACHE / "bowler_economy_by_phase.tsv", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        totals = {c: sum(int(r[c]) for r in rows)
                  for c in ("runs_conceded", "legal_balls", "wickets", "dot_balls")}
        # wickets: the bowler's only. Counting every dismissal would give far more.
        self.assertEqual(totals, {"runs_conceded": 6159705, "legal_balls": 5817437,
                                  "wickets": 235013, "dot_balls": 2766436})

    def test_summaries_cover_every_match(self):
        self.require(LOCAL_SUMMARIES)
        toss = da.toss_summary(None).iloc[0]
        self.assertEqual(toss["matches"], 19703)
        bowling = da.bowling_summary(None)
        self.assertTrue((bowling["wickets"] <= bowling["legal_balls"]).all())
        self.assertFalse(da.batting_summary(None)["batter"].duplicated().any())

    def test_match_filters_apply_without_the_top10_files(self):
        self.require(("matches", "win_probability_by_ball"))
        teams = ["India", "Australia", "England"]
        found = da.available_matches(da.CsvSnapshotConnector(), limit=50, team_filter="India",
                                     format_filter="ODI", teams=teams)
        self.assertGreater(len(found), 0)
        self.assertTrue(((found["team1"] == "India") | (found["team2"] == "India")).all())
        self.assertTrue((found["match_type"] == "ODI").all())
        self.assertTrue((found["team1"].isin(teams) & found["team2"].isin(teams)).all())

    def test_wpa_telescopes(self):
        self.require(("matches", "win_probability_by_ball", "wpa_by_ball"))
        conn = da.CsvSnapshotConnector()
        match_id = str(da.available_matches(conn, limit=5).iloc[0]["match_id"])
        curve = da.win_probability_curve(conn, match_id)
        self.assertGreater(curve["wpa"].notna().sum(), 0)
        self.assertAlmostEqual(
            curve["wpa"].sum(),
            curve["win_probability"].iloc[-1] - curve["win_probability"].iloc[0], places=6)


class TestDashboard(unittest.TestCase):
    # The app also shows these match verdicts in error boxes; anything else there is a fault.
    VERDICTS = ("Tactical Verdict", "Situation Diagnosis", "Duel Verdict")

    def setUp(self):
        absent = missing(PIPELINE_SNAPSHOTS)
        if absent:
            self.skipTest(f"not in data_cache: {', '.join(absent)}")
        from streamlit.testing.v1 import AppTest

        self.app = AppTest.from_file(str(DASHBOARD / "app.py"), default_timeout=180).run()

    def check(self, where):
        self.assertEqual([e.value for e in self.app.exception], [], f"exception in {where}")
        faults = [e.value for e in self.app.error if not e.value.startswith(self.VERDICTS)]
        self.assertEqual(faults, [], f"error shown in {where}")

    def open_module(self, number):
        modules = self.app.sidebar.radio[0].options
        self.app.sidebar.radio[0].set_value(modules[number - 1]).run()
        self.check(modules[number - 1])

    def test_every_module_renders_and_the_simulations_run(self):
        modules = self.app.sidebar.radio[0].options
        self.assertEqual(len(modules), 5)
        for number, module in enumerate(modules, start=1):
            self.open_module(number)
            for index in range(len(self.app.main.button)):
                self.app.main.button[index].click().run()
                self.check(f"{module} / button {index}")

    def test_what_if_shows_the_model_figure_and_labels_it(self):
        self.open_module(3)
        self.assertTrue(any("offline model" in w.value for w in self.app.warning))
        # The headline is the model alone; the hand-set player factors are shown apart from it.
        expected = offline_scorer.score_state_offline(130, 3, 30, 175, "T20", overs_cap=20)
        headline = self.app.metric[0]
        self.assertEqual(headline.label, "Batting (offline model)")
        self.assertEqual(headline.value, f"{expected * 100:.1f}%")
        self.assertTrue(any("not a model output" in c.value for c in self.app.caption))

    def test_what_if_over_simulation_near_the_end_of_an_innings(self):
        self.open_module(3)
        self.app.main.slider[1].set_value(18.9).run()
        self.app.main.button[0].click().run()
        self.check("over simulation from 18.9 overs")


if __name__ == "__main__":
    unittest.main()
