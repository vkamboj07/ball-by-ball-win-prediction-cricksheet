"""
Purpose:
    FastAPI REST Backend for the Big Data Cricket Analytics System.

Responsibilities:
    - Exposes RESTful API endpoints for match data, win probabilities, WPA swings,
      MapReduce bowler phase economy, head-to-head matchups, and model evaluations.
    - Provides real-time inference endpoint (/api/predict) for What-If chase scenarios.
    - Bridges the frontend application with the Big Data storage and ML inference layers.
    - Features auto-generated interactive OpenAPI documentation at /docs (Swagger UI).
"""

import sys
from pathlib import Path
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure project and dashboard directories are in sys.path
BACKEND_DIR = Path(__file__).parent
PROJECT_ROOT = BACKEND_DIR.parent
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"

for p in (str(PROJECT_ROOT), str(DASHBOARD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import data_access as da

app = FastAPI(
    title="Big Data Cricket Analytics API",
    description="REST API service for Cricsheet ball-by-ball Big Data analytics, MapReduce phase metrics, and Spark MLlib win probability.",
    version="1.0.0",
)

# Enable CORS for frontend integrations
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize data connection
conn, conn_err = da.connect()


class WhatIfRequest(BaseModel):
    score: int = Field(..., ge=0, description="Current runs scored by the chasing team")
    wickets: int = Field(..., ge=0, le=10, description="Wickets down (0 to 10)")
    balls_remaining: int = Field(..., ge=1, description="Legal balls remaining in the chase")
    target: int = Field(..., ge=1, description="Target score to win the match")
    match_type: str = Field("T20", description="Format: T20, IT20, ODI, ODM")
    overs_cap: int = Field(20, description="Scheduled maximum overs for the format")
    gender: str = Field("male", description="Competition gender: male or female")
    team_type: str = Field("international", description="Competition tier: international or club")


class WhatIfResponse(BaseModel):
    batting_win_probability: float
    bowling_win_probability: float
    required_run_rate: float
    current_run_rate: float
    runs_needed: int
    execution_engine: str
    fallback_reason: Optional[str] = None
    situation_diagnosis: str


@app.get("/", tags=["Health"])
def root() -> Dict[str, Any]:
    """Root health check and backend metadata."""
    return {
        "status": "online",
        "system": "Big Data Cricket Analytics Backend API",
        "data_layer": conn.label,
        "dataset_records": "11,539,809 deliveries across 22,818 matches",
        "documentation": "/docs",
    }


@app.get("/api/overview", tags=["Analytics"])
def get_overview() -> Dict[str, Any]:
    """Retrieve global dataset statistics and Big Data pipeline telemetry."""
    return da.overview_metrics()


@app.get("/api/matches", tags=["Matches"])
def list_matches(limit: int = Query(50, ge=1, le=500)) -> List[Dict[str, Any]]:
    """Retrieve list of available matches with metadata."""
    df = da.available_matches(conn, limit=limit)
    return df.to_dict(orient="records")


@app.get("/api/matches/{match_id}/curve", tags=["Matches"])
def get_match_curve(match_id: str) -> Dict[str, Any]:
    """Retrieve ball-by-ball chase win probability and WPA turning points for a match."""
    curve = da.win_probability_curve(conn, match_id)
    if curve.empty:
        raise HTTPException(status_code=404, detail=f"Match {match_id} not found or has no chase data.")
    
    # Extract top 5 turning points
    swings = []
    if "wpa" in curve and curve["wpa"].notna().any():
        top_swings = curve.dropna(subset=["wpa"]).assign(abs_wpa=curve["wpa"].abs()).nlargest(5, "abs_wpa")
        swings = top_swings[["ball_seq", "balls_completed_in_innings", "current_score", "wickets_down", "batter", "bowler", "wpa"]].to_dict(orient="records")

    return {
        "match_id": match_id,
        "total_balls": len(curve),
        "deliveries": curve.to_dict(orient="records"),
        "top_5_swings": swings,
    }


@app.get("/api/bowlers/economy", tags=["MapReduce Analytics"])
def get_bowler_economy(
    match_type: Optional[str] = Query(None, description="T20, IT20, ODI, ODM"),
    phase: Optional[str] = Query(None, description="powerplay, middle, death"),
    min_balls: int = Query(300, ge=60, description="Minimum legal balls bowled"),
) -> List[Dict[str, Any]]:
    """Retrieve phase-wise bowler economy and dot-ball metrics calculated via Hadoop MapReduce."""
    df = da.bowler_economy(conn, match_type=match_type, phase=phase, min_balls=min_balls)
    return df.head(100).to_dict(orient="records")


@app.get("/api/matchups", tags=["Player Analytics"])
def get_matchups(
    fam: str = Query("ALL", description="Format family: ALL, T20, ODI"),
    min_balls: int = Query(24, ge=12, description="Minimum balls faced"),
    search: Optional[str] = Query(None, description="Filter by player name"),
) -> List[Dict[str, Any]]:
    """Retrieve batter vs bowler head-to-head records with statistical reliability tiers."""
    df = da.matchup_lookup(conn, fam=fam, min_balls=min_balls)
    if search:
        df = df[
            df["batter_name"].astype(str).str.contains(search, case=False)
            | df["bowler_name"].astype(str).str.contains(search, case=False)
        ]
    return df.head(100).to_dict(orient="records")


@app.get("/api/models/comparison", tags=["Machine Learning"])
def get_model_comparison() -> List[Dict[str, Any]]:
    """Retrieve 3-model benchmark comparison metrics across 1.2M held-out deliveries."""
    df = da.model_comparison(conn)
    return df.to_dict(orient="records")


@app.post("/api/predict", tags=["Machine Learning"], response_model=WhatIfResponse)
def predict_live_state(req: WhatIfRequest) -> WhatIfResponse:
    """Predict chase win probability for any hypothetical match state."""
    try:
        result = da.score_state_in_container(
            score=req.score,
            wickets=req.wickets,
            balls_remaining=req.balls_remaining,
            target=req.target,
            match_type=req.match_type,
            overs_cap=req.overs_cap,
            model_path="hdfs:///data/models/win_probability_gbt",
            gender=req.gender,
            team_type=req.team_type,
        )
    except ValueError as exc:  # the offline model rejects impossible states
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    prob = result.probability

    balls_bowled = max(req.overs_cap * 6 - req.balls_remaining, 1)
    runs_needed = max(req.target - req.score, 0)
    crr = req.score * 6.0 / balls_bowled
    rrr = (runs_needed * 6.0 / req.balls_remaining) if req.balls_remaining > 0 else 0.0

    if prob >= 0.70:
        diagnosis = f"Chasing team in commanding position: {runs_needed} needed from {req.balls_remaining} balls with {10 - req.wickets} wickets left."
    elif prob <= 0.30:
        diagnosis = f"Defending team holds high leverage: high required rate ({rrr:.2f} rpo) and wickets pressure the chase."
    else:
        diagnosis = "Open contest (chance between 30% and 70%): next boundary or wicket will drastically shift leverage."

    return WhatIfResponse(
        batting_win_probability=round(prob, 4),
        bowling_win_probability=round(1.0 - prob, 4),
        required_run_rate=round(rrr, 2),
        current_run_rate=round(crr, 2),
        runs_needed=runs_needed,
        execution_engine=result.engine,
        fallback_reason=result.fallback_reason,
        situation_diagnosis=diagnosis,
    )
