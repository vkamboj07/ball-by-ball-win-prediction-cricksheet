#!/usr/bin/env python3
"""Build the summaries behind the batting, bowling, phase and venue/toss views.

    python dashboard/generate_analytical_cache.py

Reads EVERY limited-overs match (ODI, ODM, T20, IT20) from data/raw/all_json --
no sampling -- and writes to dashboard/data_cache/:

    batting_summary.tsv      bowling_summary.tsv     phase_comparison.tsv
    venue_toss_summary.tsv   toss_summary.tsv

Rules (the same as the pipeline's, see the README):
  legal ball      not a wide and not a no-ball
  bowler's runs   total runs minus byes and legbyes
  bowler's dot    a legal ball with no runs charged to the bowler
  bowler's wicket bowled, caught, lbw, stumped, caught and bowled, hit wicket
  ball faced      any delivery that is not a wide
  batter's dot    a ball faced with no runs at all
  dismissal       counted against the player who is out (which may be the
                  non-striker); retired hurt / retired not out do not count
  four / six      4 or 6 off the bat, unless marked as not a boundary
  super overs     excluded
  grounds         venue AND city, with T20 (T20, IT20) and 50-over (ODI, ODM)
                  matches kept apart; players are told apart by Cricsheet id

If the MapReduce output is present, the bowling tallies (runs, legal balls,
wickets and dots) are reconciled against it for every match, super overs
included as in that job, and the script exits non-zero on any difference.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "mapreduce"))
from phase_utils import T20_TYPES, get_phase  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "all_json"
DATA_CACHE = Path(__file__).resolve().parent / "data_cache"

LIMITED_OVERS = ("ODI", "ODM", "T20", "IT20")
BOWLER_WICKETS = ("bowled", "caught", "lbw", "stumped", "caught and bowled", "hit wicket")
NOT_OUT = ("retired hurt", "retired not out")
MIN_BALLS = 60  # smallest record kept in the player tables


def ratio(top, bottom, scale=1.0):
    """top / bottom * scale, or None (blank in the file) when there is nothing to divide by."""
    return top * scale / bottom if bottom else None


def venue_label(venue, city):
    if not city or city.lower() in venue.lower():
        return venue
    return f"{venue}, {city}"


class Summaries:
    def __init__(self):
        self.matches = 0
        self.batting = defaultdict(Counter)
        self.bowling = defaultdict(Counter)
        self.phase = defaultdict(Counter)
        self.venue = defaultdict(Counter)
        self.toss = Counter()
        self.names = defaultdict(Counter)       # player id -> names seen
        self.mapreduce = defaultdict(Counter)   # (bowler id, format, phase), super overs included

    def add_match(self, match_id, doc):
        info = doc["info"]
        match_type = info["match_type"]
        ids = info["registry"]["people"]
        self.matches += 1
        batted, bowled = set(), set()
        first_innings_runs = chasing_team = None

        for number, innings in enumerate(doc.get("innings", []), start=1):
            super_over = bool(innings.get("super_over")) or number > 2
            if number == 2 and not super_over:
                chasing_team = innings["team"]
            innings_runs = 0
            for over in innings.get("overs", []):
                phase = get_phase(over["over"], match_type)
                for ball in over["deliveries"]:
                    runs = ball["runs"]
                    extras = ball.get("extras", {})
                    wickets = ball.get("wickets", [])
                    wide = extras.get("wides", 0) > 0
                    legal = not wide and not extras.get("noballs", 0)
                    conceded = runs["total"] - extras.get("byes", 0) - extras.get("legbyes", 0)
                    dot = legal and conceded == 0
                    bowler = ids.get(ball["bowler"])
                    credited = sum(w["kind"] in BOWLER_WICKETS for w in wickets)

                    if bowler:
                        tally = self.mapreduce[(bowler, match_type, phase)]
                        tally.update(runs_conceded=conceded, legal_balls=int(legal),
                                     wickets=credited, dot_balls=int(dot))
                    if super_over:
                        continue

                    innings_runs += runs["total"]
                    boundary = None if runs.get("non_boundary") else runs["batter"]
                    four, six = int(boundary == 4), int(boundary == 6)

                    self.phase[(match_type, phase)].update(
                        legal_balls=int(legal), balls_faced=int(not wide), runs=runs["total"],
                        wickets=sum(w["kind"] not in NOT_OUT for w in wickets),
                        dots=int(dot), fours=four, sixes=six)

                    if bowler:
                        self.names[bowler][ball["bowler"]] += 1
                        bowled.add(bowler)
                        self.bowling[bowler].update(
                            runs_conceded=conceded, legal_balls=int(legal), dots=int(dot),
                            wickets=credited)

                    for name in (ball["batter"], ball["non_striker"]):
                        if name in ids:
                            self.names[ids[name]][name] += 1
                            batted.add(ids[name])
                    batter = ids.get(ball["batter"])
                    if batter and not wide:
                        self.batting[batter].update(
                            balls=1, runs=runs["batter"], fours=four, sixes=six,
                            dots=int(runs["total"] == 0))
                    elif batter:
                        self.batting[batter].update(runs=runs["batter"])
                    for wicket in wickets:
                        out = ids.get(wicket.get("player_out"))
                        if out and wicket["kind"] not in NOT_OUT:
                            self.batting[out]["dismissals"] += 1
            if number == 1:
                first_innings_runs = innings_runs

        for player in batted:
            self.batting[player]["matches"] += 1
        for player in bowled:
            self.bowling[player]["matches"] += 1
        self._add_result(info, first_innings_runs, chasing_team)

    def _add_result(self, info, first_innings_runs, chasing_team):
        outcome = info.get("outcome", {})
        winner = outcome.get("winner")  # absent for ties, no results and eliminator wins
        toss = info.get("toss", {})
        family = "T20" if info["match_type"] in T20_TYPES else "50-over"
        label = venue_label(info.get("venue", "Unknown"), info.get("city"))
        ground = self.venue[(label, family)]
        ground["matches"] += 1
        if toss.get("decision"):
            ground["tosses"] += 1
            ground["chose_field"] += int(toss["decision"] == "field")
        if winner:
            if first_innings_runs is not None:
                ground.update(scored=1, first_innings_runs=first_innings_runs)
            if chasing_team:
                ground.update(chases=1, chases_won=int(winner == chasing_team))
            if toss.get("winner"):
                won = int(winner == toss["winner"])
                ground.update(decided=1, toss_winner_won=won)
                self.toss.update(decided=1, toss_winner_won=won)

    # ------------------------------------------------------------------ tables
    def player_labels(self):
        """Display name per id; ids that share a name get a short id suffix."""
        usual = {pid: sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                 for pid, c in self.names.items()}
        shared = Counter(usual.values())
        return {pid: name if shared[name] == 1 else f"{name} [{pid[:4]}]"
                for pid, name in usual.items()}

    def tables(self):
        labels = self.player_labels()
        batting = [{
            "batter": labels[pid], "batter_id": pid, "matches": t["matches"], "runs": t["runs"],
            "balls": t["balls"], "fours": t["fours"], "sixes": t["sixes"],
            "dismissals": t["dismissals"], "dots": t["dots"],
            "strike_rate": ratio(t["runs"], t["balls"], 100),
            "average": ratio(t["runs"], t["dismissals"]),
            "boundary_pct": ratio(t["fours"] + t["sixes"], t["balls"], 100),
            "dot_pct": ratio(t["dots"], t["balls"], 100),
        } for pid, t in self.batting.items() if t["balls"] >= MIN_BALLS]

        bowling = [{
            "bowler": labels[pid], "bowler_id": pid, "matches": t["matches"],
            "runs_conceded": t["runs_conceded"], "legal_balls": t["legal_balls"],
            "wickets": t["wickets"], "dots": t["dots"], "overs": t["legal_balls"] / 6.0,
            "economy": ratio(t["runs_conceded"], t["legal_balls"], 6),
            "strike_rate": ratio(t["legal_balls"], t["wickets"]),
            "average": ratio(t["runs_conceded"], t["wickets"]),
            "dot_ball_pct": ratio(t["dots"], t["legal_balls"], 100),
        } for pid, t in self.bowling.items() if t["legal_balls"] >= MIN_BALLS]

        phase = [{
            "match_type": match_type, "phase": name, **{k: t[k] for k in (
                "legal_balls", "balls_faced", "runs", "wickets", "dots", "fours", "sixes")},
            "run_rate": ratio(t["runs"], t["legal_balls"], 6),
            "dot_pct": ratio(t["dots"], t["legal_balls"], 100),
            "boundary_pct": ratio(t["fours"] + t["sixes"], t["balls_faced"], 100),
            "balls_per_wicket": ratio(t["legal_balls"], t["wickets"]),
        } for (match_type, name), t in sorted(self.phase.items())]

        venues = [{
            "venue": label, "format": family, "matches": t["matches"], "decided": t["decided"],
            "avg_inn1_score": ratio(t["first_innings_runs"], t["scored"]),
            "chase_win_pct": ratio(t["chases_won"], t["chases"], 100),
            "toss_win_match_win_pct": ratio(t["toss_winner_won"], t["decided"], 100),
            "toss_field_pct": ratio(t["chose_field"], t["tosses"], 100),
        } for (label, family), t in self.venue.items() if t["matches"] >= 5]

        toss = [{
            "matches": self.matches, "decided": self.toss["decided"],
            "toss_winner_won": self.toss["toss_winner_won"],
            "toss_winner_win_pct": ratio(self.toss["toss_winner_won"], self.toss["decided"], 100),
        }]

        return {
            "batting_summary": pd.DataFrame(batting).sort_values(["runs", "batter_id"],
                                                                 ascending=[False, True]),
            "bowling_summary": pd.DataFrame(bowling).sort_values(["wickets", "bowler_id"],
                                                                 ascending=[False, True]),
            "phase_comparison": pd.DataFrame(phase),
            "venue_toss_summary": pd.DataFrame(venues).sort_values(["matches", "venue"],
                                                                   ascending=[False, True]),
            "toss_summary": pd.DataFrame(toss),
        }

    def reconcile(self, path):
        """Compare bowling tallies with the MapReduce output. Returns (rows, mismatches)."""
        columns = ("runs_conceded", "legal_balls", "wickets", "dot_balls")
        with open(path, encoding="utf-8", newline="") as fh:
            theirs = {(r["bowler_id"], r["match_type"], r["phase"]):
                      tuple(int(r[c]) for c in columns)
                      for r in csv.DictReader(fh, delimiter="\t")}
        ours = {key: tuple(t[c] for c in columns) for key, t in self.mapreduce.items()}
        bad = [k for k in theirs.keys() | ours.keys() if theirs.get(k) != ours.get(k)]
        return len(theirs), bad


def main():
    files = sorted(RAW_DIR.glob("*.json"))
    if not files:
        sys.exit(f"no match files in {RAW_DIR} - download the Cricsheet JSON first (see README.md)")

    summaries = Summaries()
    for count, path in enumerate(files, start=1):
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
        if doc["info"].get("match_type") in LIMITED_OVERS:
            summaries.add_match(path.stem, doc)
        if count % 4000 == 0:
            print(f"  read {count:,} of {len(files):,} files", flush=True)
    print(f"{summaries.matches:,} limited-overs matches from {len(files):,} files", flush=True)

    DATA_CACHE.mkdir(exist_ok=True)
    for name, table in summaries.tables().items():
        table.round(2).to_csv(DATA_CACHE / f"{name}.tsv", sep="\t", index=False)
        print(f"  {name}.tsv: {len(table):,} rows")

    reference = DATA_CACHE / "bowler_economy_by_phase.tsv"
    if not reference.exists():
        print("MapReduce output not found - bowling tallies were NOT reconciled")
        return
    rows, bad = summaries.reconcile(reference)
    print(f"reconciliation with MapReduce ({rows:,} bowler/format/phase rows, "
          f"runs, legal balls, wickets and dots): {len(bad):,} mismatches")
    if bad:
        sys.exit(f"first mismatching keys: {sorted(bad)[:5]}")


if __name__ == "__main__":
    main()
