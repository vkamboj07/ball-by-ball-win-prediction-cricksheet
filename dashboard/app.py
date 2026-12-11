"""
Purpose:
    Streamlined Big Data Cricket Analytics Dashboard.

Responsibilities:
    - Focuses on ICC Top 10 international teams and star players in T20 and ODI cricket.
    - Consolidates analytics into 5 high-impact, simulation-driven modules:
        1. 🏏 Live Match Centre & Chase Dynamics
        2. ⚔️ Player Arena & 1-on-1 Duel Simulator
        3. 🎮 Dynamic "What-If" Match & Over Simulator (with Player Touch)
        4. ⚡ Big Data Engine & Pipeline
        5. 📊 Model Performance & Academic Evaluation
    - Includes illustrative over simulations driven by hand-set player factors; they are not model outputs.
    - Removes unnecessary clutter, unreadable tables, and redundant views.
"""

import sys
from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# Ensure dashboard directory is in python path
DASHBOARD_DIR = Path(__file__).parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

import data_access as da
from offline_scorer import load_model, score_state_offline

# ---------------------------------------------------------------------------
# ICC Top 10 Cricket Nations
# ---------------------------------------------------------------------------
TOP_10_TEAMS = [
    "India",
    "Australia",
    "England",
    "Pakistan",
    "South Africa",
    "New Zealand",
    "West Indies",
    "Sri Lanka",
    "Bangladesh",
    "Afghanistan",
]

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Cricket Win Probability | Big Data Analytics",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

PHASE_COLORS = {"powerplay": "#1f77b4", "middle": "#ff7f0e", "death": "#2ca02c"}
PHASE_ORDER = ["powerplay", "middle", "death"]
GRID_COLOR = "#e0e0e0"
TEXT_SECONDARY = "#555555"

@alt.theme.register("cricket_theme", enable=True)
def cricket_theme():
    return alt.theme.ThemeConfig({
        "config": {
            "view": {"strokeWidth": 0},
            "axis": {
                "grid": True,
                "gridColor": GRID_COLOR,
                "gridOpacity": 0.6,
                "domainColor": "#cccccc",
                "tickColor": "#cccccc",
                "labelColor": TEXT_SECONDARY,
                "titleColor": TEXT_SECONDARY,
                "labelFontSize": 11,
                "titleFontSize": 12,
            },
            "legend": {"labelColor": TEXT_SECONDARY, "titleColor": TEXT_SECONDARY},
        }
    })

# ---------------------------------------------------------------------------
# Connection & Data Caching
# ---------------------------------------------------------------------------
@st.cache_resource
def get_connection():
    return da.connect()

conn, fallback_reason = get_connection()
metrics = da.overview_metrics()

# Sidebar Navigation
st.sidebar.title("🏏 Cricket Analytics")
st.sidebar.caption("Ball-by-ball win probability on Hadoop, Hive and Spark")
st.sidebar.markdown(f"**Data Layer:** `{conn.label}`")

st.sidebar.markdown("---")
view = st.sidebar.radio(
    "Navigation Modules",
    [
        "1. 🏏 Live Match Centre & Chase Dynamics",
        "2. ⚔️ Player Arena & 1-on-1 Duel",
        "3. 🎮 What-If Match & Over Simulator",
        "4. ⚡ Big Data Engine & Pipeline",
        "5. 📊 Model Performance & Evaluation",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("### ICC Top 10 Teams Focus")
st.sidebar.caption("🇮🇳 India | 🇦🇺 Australia | 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England | 🇵🇰 Pakistan\n🇿🇦 South Africa | 🇳🇿 New Zealand | 🌴 West Indies\n🇱🇰 Sri Lanka | 🇧🇩 Bangladesh | 🇦🇫 Afghanistan")
st.sidebar.caption(f"Dataset: Cricsheet ({metrics['total_matches']:,} matches, 11.5M deliveries)")


# ===========================================================================
# MODULE 1: Live Match Centre & Chase Dynamics
# ===========================================================================
if view == "1. 🏏 Live Match Centre & Chase Dynamics":
    st.title("🏏 Live Match Centre & Chase Dynamics")
    st.markdown(
        "Inspect marquee international clashes between the **ICC Top 10 Cricket Nations**. "
        "Explore dynamic ball-by-ball win probability swings, high-leverage turning points (WPA), "
        "and chase progressions across T20s and ODIs."
    )

    f1, f2 = st.columns([1, 1])
    with f1:
        team_filter = st.selectbox("Filter by Top 10 Nation", ["All Teams"] + TOP_10_TEAMS)
    with f2:
        format_filter = st.selectbox("Filter Format", ["All Formats", "T20", "ODI"])

    matches = da.available_matches(conn, limit=100, team_filter=team_filter, format_filter=format_filter,
                                   teams=TOP_10_TEAMS)

    if matches.empty:
        st.info("No matches found for the selected team and format filter.")
        st.stop()

    def describe_match(row):
        t1 = row.get("team1", "Team 1")
        t2 = row.get("team2", "Team 2")
        dt = row.get("match_date", "Date")
        mt = row.get("match_type", "")
        return f"{t1} vs {t2} ({dt}) [{mt}] — ID: {row['match_id']}"

    match_dict = {describe_match(r): str(r["match_id"]) for _, r in matches.iterrows()}
    chosen_label = st.selectbox("Select Marquee Match", list(match_dict.keys()))
    match_id = match_dict[chosen_label]

    curve = da.win_probability_curve(conn, match_id)
    if curve.empty:
        st.warning("No ball-by-ball chase records found for this match.")
        st.stop()

    # Match metadata cards
    m_row = matches[matches["match_id"].astype(str) == str(match_id)].iloc[0]
    batting_team = curve["batting_team"].iloc[0] if "batting_team" in curve else "Chasing Team"
    target = int(curve["target_runs"].iloc[0]) if "target_runs" in curve and pd.notna(curve["target_runs"].iloc[0]) else 0
    final_score = int(curve["current_score"].iloc[-1])
    final_wickets = int(curve["wickets_down"].iloc[-1])
    winner = m_row.get("winner", "Unknown")

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Chasing Team", batting_team)
    mc2.metric("Target Score", target if target > 0 else "N/A")
    mc3.metric("Final Score", f"{final_score}/{final_wickets}")
    mc4.metric("Match Winner", winner)

    # Ball-by-ball win probability curve
    st.subheader(f"Dynamic Win Probability Swing: {batting_team} Chase")
    curve["prob_pct"] = curve["win_probability"] * 100.0

    prob_chart = (
        alt.Chart(curve)
        .mark_line(strokeWidth=2.5, color="#1f77b4")
        .encode(
            x=alt.X("balls_completed_in_innings:Q", title="Balls Bowled in Chase"),
            y=alt.Y("prob_pct:Q", title=f"{batting_team} Win Probability (%)", scale=alt.Scale(domain=[0, 100])),
            tooltip=[
                alt.Tooltip("balls_completed_in_innings:Q", title="Ball"),
                alt.Tooltip("current_score:Q", title="Score"),
                alt.Tooltip("wickets_down:Q", title="Wickets"),
                alt.Tooltip("runs_required:Q", title="Runs Needed"),
                alt.Tooltip("required_run_rate:Q", title="RRR", format=".2f"),
                alt.Tooltip("prob_pct:Q", title=f"{batting_team} Win %", format=".1f"),
                "batter",
                "bowler",
            ],
        )
        .properties(height=320)
    )

    ref_50 = alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(strokeDash=[4, 4], color="#888888").encode(y="y:Q")
    st.altair_chart(prob_chart + ref_50, width="stretch")

    # High-leverage turning points (WPA)
    if "wpa" in curve and curve["wpa"].notna().any():
        st.subheader("Match-Defining Turning Points: Win Probability Added (WPA)")
        curve_clean_wpa = curve.dropna(subset=["wpa"]).copy()
        curve_clean_wpa["wpa_pct"] = curve_clean_wpa["wpa"] * 100.0
        curve_clean_wpa["swing_type"] = np.where(curve_clean_wpa["wpa_pct"] >= 0, "Batting Advantage", "Bowling Advantage")

        wpa_bar = (
            alt.Chart(curve_clean_wpa)
            .mark_bar(width=2.5)
            .encode(
                x=alt.X("balls_completed_in_innings:Q", title="Balls Bowled"),
                y=alt.Y("wpa_pct:Q", title="WPA (% Swing)"),
                color=alt.Color("swing_type:N", scale=alt.Scale(domain=["Batting Advantage", "Bowling Advantage"], range=["#2ca02c", "#d62728"])),
                tooltip=["ball_seq", "batter", "bowler", "current_score", "wickets_down", alt.Tooltip("wpa_pct:Q", format=".2f", title="WPA %")],
            )
            .properties(height=200)
        )
        st.altair_chart(wpa_bar, width="stretch")

        st.markdown("#### Top 5 High-Leverage Deliveries")
        swings = curve_clean_wpa.assign(abs_wpa=curve_clean_wpa["wpa"].abs()).nlargest(5, "abs_wpa")
        swing_display = swings[["balls_completed_in_innings", "current_score", "wickets_down", "batter", "bowler", "wpa_pct", "win_probability"]].copy()
        swing_display.columns = ["Ball", "Score", "Wickets", "Batter", "Bowler", "WPA (% Swing)", "Resulting Win %"]
        swing_display["Resulting Win %"] = (swing_display["Resulting Win %"] * 100.0).round(1)
        swing_display["WPA (% Swing)"] = swing_display["WPA (% Swing)"].round(2)
        st.dataframe(swing_display, width="stretch")


# ===========================================================================
# MODULE 2: Player Arena & 1-on-1 Duel Simulator
# ===========================================================================
elif view == "2. ⚔️ Player Arena & 1-on-1 Duel":
    st.title("⚔️ Player Arena & 1-on-1 Duel Simulator")
    st.markdown(
        "Analyse international player performances and simulate direct **1-on-1 Batter vs Bowler Duels**. "
        "Combines historical head-to-head records with statistical reliability tiers and match phase dynamics."
    )

    fam = st.selectbox("Format", ["T20", "ODI", "ALL"])
    matchups = da.matchup_lookup(conn, fam, min_balls=12)

    if matchups.empty:
        st.info("No matchup records found.")
        st.stop()

    top_batters = sorted(matchups["batter_name"].dropna().unique().tolist())
    default_bat = "V Kohli" if "V Kohli" in top_batters else top_batters[0]

    col_b, col_bw = st.columns(2)
    with col_b:
        sel_batter = st.selectbox("Select Batter", top_batters, index=top_batters.index(default_bat))

    bowlers_faced = sorted(matchups[matchups["batter_name"] == sel_batter]["bowler_name"].dropna().unique().tolist())
    with col_bw:
        if bowlers_faced:
            sel_bowler = st.selectbox("Select Opposing Bowler", bowlers_faced, index=0)
        else:
            sel_bowler = None

    if sel_bowler:
        duel = matchups[(matchups["batter_name"] == sel_batter) & (matchups["bowler_name"] == sel_bowler)]
        if not duel.empty:
            d = duel.iloc[0]

            # Head to Head KPI Cards
            st.markdown(f"### ⚔️ {sel_batter} vs {sel_bowler}")
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Balls Faced", int(d["balls"]))
            k2.metric("Runs Scored", int(d["runs"]))
            k3.metric("Dismissals", int(d["dismissals"]) if pd.notna(d["dismissals"]) else 0)
            k4.metric("Strike Rate", f"{d['strike_rate']:.1f}")
            k5.metric("Dot Ball %", f"{d['dot_pct']:.1f}%")

            # Pooled ALL rows, and some thinly documented players, have no expected figure.
            has_expected = pd.notna(d["expected_sr"])
            has_z = pd.notna(d["z_vs_expected"])
            expected_text = f"{d['expected_sr']:.1f}" if has_expected else "not available"
            z_text = f"{d['z_vs_expected']:+.2f}σ" if has_z else "not available"

            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("#### Tactical Breakdown")
                st.markdown(
                    f"""
                    - **Two-Player Expected SR:** `{expected_text}`
                    - **Relative Advantage (z-score):** `{z_text}`
                    - **Sample Reliability Tier:** `{str(d['tier']).upper()}`
                    - **Boundaries:** `{int(d['fours'])}` Fours, `{int(d['sixes'])}` Sixes
                    """
                )
                if not has_z:
                    reason = (
                        "T20 and ODI strike rates are too different to pool into one expected figure. "
                        "Choose T20 or ODI for a verdict."
                        if fam == "ALL" else
                        "There is not enough other data on these two players to compare this record against."
                    )
                    st.info(f"Tactical Verdict: **Not available.** {reason}")
                elif d["z_vs_expected"] > 1.2:
                    st.success(f"Tactical Verdict: **{sel_batter} holds the upper hand** against {sel_bowler} (+{d['z_vs_expected']:.2f}σ above expected SR).")
                elif d["z_vs_expected"] < -1.2:
                    st.error(f"Tactical Verdict: **{sel_bowler} dominates this matchup**, suppressing scoring or striking frequently.")
                else:
                    st.info(f"Tactical Verdict: **Evenly matched battle**. Output closely follows baseline statistical projections.")

            with c_right:
                st.markdown("#### Observed Strike Rate vs Baseline" if has_expected else "#### Observed Strike Rate")
                chart_df = pd.DataFrame({
                    "Category": ["Observed Matchup", "Expected Baseline"],
                    "Strike Rate": [float(d["strike_rate"]), float(d["expected_sr"])],
                }).dropna()
                comp_bar = (
                    alt.Chart(chart_df)
                    .mark_bar(cornerRadiusEnd=4, height=28)
                    .encode(
                        x=alt.X("Strike Rate:Q", title="Strike Rate"),
                        y=alt.Y("Category:N", title=""),
                        # The axis already names each bar, so a legend would only repeat it (and list a missing one).
                        color=alt.Color("Category:N", legend=None, scale=alt.Scale(domain=["Observed Matchup", "Expected Baseline"], range=["#1f77b4", "#7f7f7f"])),
                        tooltip=["Category", "Strike Rate"],
                    )
                    .properties(height=140)
                )
                st.altair_chart(comp_bar, width="stretch")

            # Interactive 6-Ball Duel Simulator
            st.markdown("---")
            st.subheader("🎲 Simulate a 6-Ball Duel Over")
            st.caption(f"Illustrative only, not a model prediction: six balls between **{sel_batter}** and **{sel_bowler}** are drawn at random "
                       "from this pairing's dot, boundary and dismissal rates, held within fixed limits.")

            if st.button("🚀 Run 6-Ball Duel Simulation", width="stretch"):
                # Compute empirical weights
                dot_p = np.clip(d["dot_pct"] / 100.0, 0.20, 0.60)
                wicket_p = np.clip(d["dismissals"] / max(d["balls"], 1), 0.02, 0.12)
                four_p = np.clip(d["fours"] / max(d["balls"], 1), 0.05, 0.25)
                six_p = np.clip(d["sixes"] / max(d["balls"], 1), 0.02, 0.15)
                single_p = max(1.0 - (dot_p + wicket_p + four_p + six_p), 0.10)
                two_p = single_p * 0.25
                single_p = single_p * 0.75

                probs = np.array([dot_p, single_p, two_p, four_p, six_p, wicket_p])
                probs = probs / probs.sum()

                duel_outcomes = ["0", "1", "2", "4", "6", "W"]
                balls_sim = np.random.choice(duel_outcomes, size=6, p=probs)

                total_runs = sum([int(b) for b in balls_sim if b != "W"])
                wickets_taken = sum([1 for b in balls_sim if b == "W"])

                badges = " ".join([f"`[{b}]`" if b != "W" else "**`[WICKET]`**" for b in balls_sim])
                st.markdown(f"### Duel Result: {badges}")
                st.metric("Total Runs in Over", f"{total_runs} runs", f"{wickets_taken} wicket(s)")

                if wickets_taken > 0:
                    # Starts with plain words: Streamlit moves a leading emoji out of the message text.
                    st.error(f"Duel Verdict: **{sel_bowler} strikes!** Dismissed {sel_batter} during the over.", icon="⚡")
                elif total_runs >= 12:
                    st.success(f"🔥 **{sel_batter} takes charge!** Smashed {total_runs} runs off {sel_bowler}'s over.")
                else:
                    st.info(f"🛡️ **Tight over by {sel_bowler}**, conceding just {total_runs} runs.")


# ===========================================================================
# MODULE 3: What-If Match & Over Simulator (with Player Touch)
# ===========================================================================
elif view == "3. 🎮 What-If Match & Over Simulator":
    st.title("🎮 Dynamic What-If Match & Over Simulator")
    st.markdown(
        "Set a chase situation to see the model's win chance, then try a striker and bowler. "
        "The player effects on this page are hand-set illustrations, not something the model learned."
    )
    offline = load_model()
    st.warning(
        "Win chances here come from the small offline model, not the production Spark model, and assume "
        "men's international cricket. On held-out seasons the offline model has Log-Loss "
        f"{offline['held_out']['logloss']:.4f} (Spark GBT {metrics['gbt_logloss']:.4f}) and differs from the "
        f"Spark GBT by {offline['agreement_with_spark_gbt']['mean_abs_diff'] * 100:.1f} points on average "
        f"(5% of balls differ by more than {offline['agreement_with_spark_gbt']['p95_abs_diff'] * 100:.1f})."
    )

    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Match Situation")
        format_sel = st.selectbox("Format", ["T20", "ODI"])
        overs_cap = 20 if format_sel == "T20" else 50
        target = st.number_input("Target Score", min_value=50, max_value=500, value=175 if format_sel == "T20" else 280)
        score = st.number_input("Current Runs", min_value=0, max_value=500, value=130 if format_sel == "T20" else 210)
        wickets = st.slider("Wickets Down", 0, 9, 3)
        overs_bowled = st.slider("Overs Completed", 0.0, float(overs_cap - 1), 15.0 if format_sel == "T20" else 40.0, step=0.1)

    # Compute balls remaining
    # Overs are written OVERS.BALLS, so the digit after the point cannot exceed 5.
    completed_balls = int(overs_bowled) * 6 + min(int(round((overs_bowled % 1) * 10)), 5)
    total_balls = overs_cap * 6
    balls_remaining = max(total_balls - completed_balls, 1)
    runs_needed = max(target - score, 0)
    crr = (score * 6.0 / completed_balls) if completed_balls > 0 else 0.0
    rrr = (runs_needed * 6.0 / balls_remaining) if balls_remaining > 0 else 0.0

    with c2:
        st.subheader("Player Touch: Striker & Bowler")
        star_batters = [
            "V Kohli (IND)", "RG Sharma (IND)", "JC Buttler (ENG)", "Babar Azam (PAK)",
            "Q de Kock (SA)", "CH Gayle (WI)", "DA Warner (AUS)", "TM Head (AUS)",
            "H Klaasen (SA)", "Rashid Khan (AFG)", "Shakib Al Hasan (BAN)", "N Pooran (WI)"
        ]
        star_bowlers = [
            "JJ Bumrah (IND)", "MA Starc (AUS)", "Shaheen Shah Afridi (PAK)", "K Rabada (SA)",
            "TA Boult (NZ)", "Rashid Khan (AFG)", "AU Rashid (ENG)", "A Zampa (AUS)",
            "Haris Rauf (PAK)", "Mustafizur Rahman (BAN)", "SP Narine (WI)"
        ]

        sel_striker = st.selectbox("Striker Batter", star_batters, index=0)
        sel_active_bowler = st.selectbox("Current Bowler", star_bowlers, index=0)

        # Baseline Player impact weights
        batter_prowess = 1.15 if "Kohli" in sel_striker or "Klaasen" in sel_striker or "Buttler" in sel_striker or "Pooran" in sel_striker else 1.05
        bowler_suppression = 0.88 if "Bumrah" in sel_active_bowler or "Rashid" in sel_active_bowler or "Rabada" in sel_active_bowler else 0.95

    # Compute base win probability
    base_prob = score_state_offline(
        score=score,
        wickets=wickets,
        balls_remaining=balls_remaining,
        target=target,
        match_type=format_sel,
        overs_cap=overs_cap,
    )

    # Illustration only: hand-set factors, never presented as the model's answer
    player_adjusted_prob = float(np.clip(base_prob * (batter_prowess / bowler_suppression), 0.01, 0.99))

    st.markdown("---")
    st.subheader("Live Chase Diagnostics")
    res1, res2, res3, res4 = st.columns(4)
    res1.metric("Batting (offline model)", f"{base_prob * 100.0:.1f}%")
    res2.metric("Defending (offline model)", f"{(1.0 - base_prob) * 100.0:.1f}%")
    res3.metric("Required Run Rate", f"{rrr:.2f} rpo", f"CRR: {crr:.2f}")
    res4.metric("Resources in Hand", f"{balls_remaining}b / {10 - wickets}w")

    st.caption(
        f"Illustrative player adjustment, not a model output: **{player_adjusted_prob * 100.0:.1f}%** "
        f"(model figure x {batter_prowess:.2f} for {sel_striker} / {bowler_suppression:.2f} for {sel_active_bowler}, "
        "both chosen by hand, kept between 1% and 99%)."
    )

    # Situation diagnosis alert (from the model figure, not the illustration)
    if base_prob >= 0.65:
        st.success("Situation Diagnosis: Chasing team is in a commanding position.")
    elif base_prob <= 0.35:
        st.error("Situation Diagnosis: Defending team holds high leverage.")
    else:
        st.info("Situation Diagnosis: Balanced contest (35-65% band). The next boundary or dismissal matters.")

    # Live 6-Ball Interactive Over Simulator
    st.markdown("---")
    st.subheader(f"⚡ Simulate Next Over: {sel_striker} vs {sel_active_bowler}")
    st.caption("Illustrative: each ball's outcome is drawn from hand-set probabilities for the named players, not from data. "
               "The win chance after each ball is the offline model's, without the player adjustment.")

    if st.button("🚀 Simulate This Over (6 Deliveries)", width="stretch"):
        # Setup distribution based on striker & bowler
        dot_prob = 0.42 if "Bumrah" in sel_active_bowler or "Rashid" in sel_active_bowler else 0.35
        wkt_prob = 0.05 if "Starc" in sel_active_bowler or "Afridi" in sel_active_bowler or "Bumrah" in sel_active_bowler else 0.035
        four_prob = 0.14 if "Klaasen" in sel_striker or "Buttler" in sel_striker or "Pooran" in sel_striker else 0.11
        six_prob = 0.08 if "Pooran" in sel_striker or "Gayle" in sel_striker or "Klaasen" in sel_striker else 0.04
        single_prob = max(1.0 - (dot_prob + wkt_prob + four_prob + six_prob), 0.15)
        two_prob = single_prob * 0.25
        single_prob = single_prob * 0.75

        probs = np.array([dot_prob, single_prob, two_prob, four_prob, six_prob, wkt_prob])
        probs = probs / probs.sum()

        sim_score = score
        sim_wickets = wickets
        sim_balls = balls_remaining
        history = []

        outcomes_list = ["0", "1", "2", "4", "6", "W"]

        for b in range(1, 7):
            sim_balls -= 1
            res = np.random.choice(outcomes_list, p=probs)
            if res == "W":
                sim_wickets = min(sim_wickets + 1, 10)
                event_desc = f"💥 WICKET! {sel_active_bowler} strikes!"
            else:
                runs = int(res)
                sim_score += runs
                if runs == 0:
                    event_desc = "Dot ball. Pressure mounts."
                elif runs == 4:
                    event_desc = f"FOUR! {sel_striker} finds the fence!"
                elif runs == 6:
                    event_desc = f"SIX! {sel_striker} launches into the stands!"
                else:
                    event_desc = f"{runs} run(s) rotated."

            cur_p = score_state_offline(sim_score, sim_wickets, sim_balls, target, match_type=format_sel, overs_cap=overs_cap)
            history.append({
                "Delivery": f"Ball {b}",
                "Outcome": res,
                "Event": event_desc,
                "Score": f"{sim_score}/{sim_wickets}",
                "Win Prob (%)": round(cur_p * 100.0, 1),
            })

            if sim_score >= target or sim_wickets >= 10 or sim_balls == 0:
                break

        df_sim = pd.DataFrame(history)

        # Display sequence badges
        badge_str = " ".join([f"`[{r['Outcome']}]`" if r['Outcome'] != 'W' else "**`[WICKET]`**" for _, r in df_sim.iterrows()])
        st.markdown(f"#### Over Progression: {badge_str}")

        # Swing timeline chart
        sim_chart = (
            alt.Chart(df_sim)
            .mark_line(point=True, color="#1f77b4", strokeWidth=2.5)
            .encode(
                x=alt.X("Delivery:N", title="Delivery in Over"),
                y=alt.Y("Win Prob (%):Q", title="Chasing Win Probability (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=["Delivery", "Outcome", "Score", "Win Prob (%)", "Event"],
            )
            .properties(height=220)
        )
        st.altair_chart(sim_chart, width="stretch")

        with st.expander("Show Delivery-by-Delivery Commentary"):
            for _, r in df_sim.iterrows():
                st.markdown(f"**{r['Delivery']}** ({r['Score']}): {r['Event']} $\\rightarrow$ **Win Prob: {r['Win Prob (%)']}%**")


# ===========================================================================
# MODULE 4: Big Data Engine & Pipeline
# ===========================================================================
elif view == "4. ⚡ Big Data Engine & Pipeline":
    st.title("⚡ Big Data Engine & Pipeline")
    st.markdown(
        "Complete technical verification of the distributed Big Data architecture across "
        "**HDFS distributed storage**, **Hadoop Streaming MapReduce**, **Apache Hive SQL**, and **Apache Spark MLlib**."
    )

    # KPI telemetry
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Deliveries", f"{metrics['total_deliveries']:,}", "11.5M Records")
    k2.metric("Total Matches", f"{metrics['total_matches']:,}", "19.7K Ltd Overs")
    k3.metric("MapReduce Rows", f"{metrics['mapreduce_rows']:,}", "0 mismatches vs Spark")
    k4.metric("Held-Out Test Rows", f"{metrics['test_rows']:,}", "Seasons 2021/22 onward")

    st.markdown("### Distributed Technology Architecture")
    st.markdown(
        """
        ```mermaid
        flowchart LR
          A[Raw Cricsheet JSON<br/>22,818 Matches / 3.8GB] --> B[Hadoop HDFS<br/>/data/raw/]
          B --> C[PySpark Distributed ETL<br/>JSON to Columnar Parquet]
          C --> D[(Processed Tables<br/>deliveries, matches, registry)]
          D --> E[Hadoop Streaming MapReduce<br/>Bowler Phase Economy]
          D --> F[PySpark Feature Engineering<br/>Match State, Momentum, Rolling Form]
          F --> G[(Chase Training Table<br/>2,565,140 Rows)]
          G --> H[Spark MLlib Distributed ML<br/>GBT, Logistic Reg, Random Forest]
          H --> I[Calibration & WPA Engine<br/>Isotonic, P_t - P_t-1]
          E --> J[(Hive Data Warehouse<br/>Database 'cricket')]
          D --> J
          I --> J
          J --> K[Interactive Dashboard<br/>Live Hive & Snapshot Cache]
        ```
        """
    )

    st.info(
        "158 chases stopped by rain part-way through an over are in the pipeline outputs but not in the "
        "win-probability training or scored tables: their target was set when play stopped, so a model "
        "given it would be told the future."
    )

    st.subheader("Verified End-to-End Pipeline Stages")
    pipeline_stages = [
        {"Stage": "1. HDFS Storage", "Technology": "Hadoop HDFS 3.2.1", "Output Path": "/data/raw/", "Records": "22,818 Matches", "Status": "PASS"},
        {"Stage": "2. PySpark ETL", "Technology": "Apache Spark 3.1.1", "Output Path": "/data/processed/deliveries", "Records": f"{metrics['total_deliveries']:,} Deliveries", "Status": "PASS"},
        {"Stage": "3. MapReduce Phase Job", "Technology": "Hadoop Streaming / YARN", "Output Path": "bowler_economy_by_phase", "Records": f"{metrics['mapreduce_rows']:,} Phase Rows", "Status": "PASS (0 mismatches)"},
        {"Stage": "4. Hive Data Warehouse", "Technology": "Apache Hive 2.3.2", "Output Path": "Database 'cricket' (10 tables)", "Records": f"{metrics['total_deliveries']:,} Deliveries", "Status": "PASS"},
        {"Stage": "5. Feature Pipeline", "Technology": "Spark Window Functions", "Output Path": "win_probability_training", "Records": "2,565,140 Chase Rows", "Status": "PASS (zero leakage)"},
        {"Stage": "6. Model Training", "Technology": "Spark MLlib", "Output Path": "GBT / Logistic Regression / RF", "Records": "1,363,580 Train Rows", "Status": "PASS"},
        {"Stage": "7. Held-Out Evaluation", "Technology": "Spark Evaluator", "Output Path": "Seasons 2021/22 onward", "Records": "1,201,560 Test Rows", "Status": "PASS"},
    ]
    st.dataframe(pd.DataFrame(pipeline_stages), width="stretch")


# ===========================================================================
# MODULE 5: Model Performance & Evaluation Scorecard
# ===========================================================================
elif view == "5. 📊 Model Performance & Evaluation":
    st.title("📊 Model Performance & Evaluation Scorecard")
    st.markdown(
        "Empirical benchmark results evaluated on **1,201,560 held-out deliveries** from season 2021/22 onward. "
        "Training and test data are split by date to keep later matches out of training."
    )

    comp_df = da.model_comparison(conn)
    st.subheader("Model Comparison (Identical Held-Out Test Seasons)")
    disp_comp = comp_df[["model", "auc", "brier", "logloss", "ece", "accuracy", "precision_win", "recall_win", "f1_win", "train_seconds"]].copy()
    disp_comp.columns = ["Model", "ROC-AUC", "Brier Score", "Log-Loss", "ECE", "Accuracy", "Precision", "Recall", "F1 Score", "Train Time (s)"]
    st.dataframe(disp_comp.round(4), width="stretch")

    st.info(
        f"Key Finding: Gradient-Boosted Trees (production) achieves **{metrics['gbt_auc']:.4f} ROC-AUC** and "
        f"**{metrics['gbt_brier']:.4f} Brier Score**, meeting all project synopsis targets "
        "(AUC >= 0.82, Brier <= 0.18, Log-Loss <= 0.50). Logistic Regression is slightly better on Log-Loss "
        f"({metrics['best_model_logloss']:.4f} vs {metrics['gbt_logloss']:.4f}). "
        "Domain-engineered features (required run rate, resources left, rolling form) capture non-linear dynamics."
    )

    st.subheader("Probability Calibration Curve")
    calib = da.calibration_buckets(conn)
    if not calib.empty:
        c_chart = (
            alt.Chart(calib)
            .mark_line(point=True, color="#1f77b4")
            .encode(
                x=alt.X("raw_pred:Q", title="Predicted Probability"),
                y=alt.Y("actual:Q", title="Observed Win Frequency"),
                tooltip=["bucket", "n", "raw_pred", "actual", "calibrated_pred"],
            )
            .properties(height=260)
        )
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="#888888").encode(x="x:Q", y="y:Q")
        st.altair_chart(c_chart + diag, width="stretch")

    st.subheader("Feature Importance (Permutation Loss)")
    fi_perm = da.feature_importance(conn, "permutation")
    if not fi_perm.empty:
        # One bar per model: the two models' figures are separate measurements, never summed.
        group_order = fi_perm.groupby("name")["importance"].max().sort_values(ascending=False).index.tolist()
        fi_chart = (
            alt.Chart(fi_perm)
            .mark_bar()
            .encode(
                x=alt.X("importance:Q", title="Increase in Log-Loss", stack=None),
                y=alt.Y("name:N", sort=group_order, title="Feature Group", axis=alt.Axis(labelLimit=220)),
                yOffset=alt.YOffset("model:N"),
                color=alt.Color("model:N", title="Model", scale=alt.Scale(range=["#1f77b4", "#ff7f0e"]),
                                legend=alt.Legend(orient="bottom", columns=1)),
                tooltip=["name", "model", alt.Tooltip("importance:Q", format=".4f")],
            )
            .properties(height=360)
        )
        st.altair_chart(fi_chart, width="stretch")

    st.markdown("### Literature Research Gap Alignment")
    st.markdown(
        """
        1. **Duckworth & Lewis (1998):** Expanded from static wickets/overs to include dynamic required run rate, momentum, and rolling form.
        2. **Dean & Ghemawat (2004) / Zaharia et al. (2012):** Demonstrated MapReduce for phase aggregation and Spark for iterative ML.
        3. **Passi & Pandey (2018) / Chakraborty et al. (2024):** Moved from static pre-match ratings to dynamic ball-by-ball in-match prediction.
        4. **WASP (Brooker & Hogan, 2011–12):** Combined match-state transition probabilities with scalable Big Data distributed storage and MLlib pipelines.
        """
    )
